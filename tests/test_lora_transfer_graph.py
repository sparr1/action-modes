"""Check LoRA parameter partitions, paired RNG and episode-local graph storage."""

from copy import deepcopy
import os
from types import SimpleNamespace

import pytest
import torch

from RL.tdmpc2_core.common.lora import dense_lora_rl_critic
from RL.tdmpc2_core.frozen_graph import MeanActionGraph
from RL.tdmpc2_core.lora_transfer_graph import (
    MODES, LoRATransferGraphController, _LoRATransferWorker, _coefficients,
)
from RL.tdmpc2_core.whole_inner_graph import validate_training_graph
from tests.test_inner_entropy_graph import assert_tree_close, inner_snapshot, outer_snapshot
from tests.test_lora_critic_execution import _worker


@pytest.mark.parametrize("rho", [-1, 1.1, float("nan"), float("inf"), True, "0.5", None])
def test_bad_coefficient(rho):
    with pytest.raises(ValueError, match="rho"):
        _coefficients("full", rho)


def test_invalid_mode_or_target_path():
    with pytest.raises(ValueError, match="mode"):
        _coefficients("actor", .5)
    worker = _worker("packed")
    # The merged path assumes B=0 when initializing the dense target.
    worker.cfg.inner_critic_execution = "lora_merged"
    with pytest.raises(ValueError, match="packed"):
        _LoRATransferWorker(worker.agent, "full", .5)
    worker.cfg.inner_critic_execution = "packed"
    worker.cfg.inner_critic_target_initialization = "outer_target"
    with pytest.raises(ValueError, match="online"):
        _LoRATransferWorker(worker.agent, "full", .5)


def _solve(controller, root):
    return controller.act(root, eval_mode=True, collect_diagnostics=False)[0].detach().clone()


def _cpu_controller(reference, mode, rho, *, adapter_lr=None):
    worker = _LoRATransferWorker(reference.agent, mode, rho, adapter_lr=adapter_lr)
    worker.rng = reference.rng  # The graph RNG uses the forked PyTorch stream.

    class EagerRunner:
        engine = worker

        def __call__(self, root):
            return worker.act(root, eval_mode=True, collect_diagnostics=False)

    controller = object.__new__(LoRATransferGraphController)
    controller.runner = EagerRunner()
    controller.engine = SimpleNamespace(action_index=0)
    controller.begin_episode()
    return controller


@pytest.mark.parametrize("lr", [0, -1, True, "0.003", float("inf"), float("nan")])
def test_invalid_adapter_lr(lr):
    with pytest.raises(ValueError, match="adapter_lr"):
        _LoRATransferWorker(_worker("packed").agent, "fresh", 0., adapter_lr=lr)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available(),
    reason="Requires scheduled CUDA GPU."))])
def test_adapter_lr_changes_only_factor_updates_on_first_critic_step(device):
    reference = _worker("packed", device=device)
    cfg = reference.cfg
    cfg.inner_critic_lr = 3e-4
    cfg.inner_rounds = cfg.inner_critic_updates_per_round = 1
    root = torch.randn(1, cfg.latent_dim, device=device)
    model = SimpleNamespace(agent=reference.agent, cfg=cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(cfg.obs_shape["state"])

    def run(lr):
        if device == "cuda":
            controller = LoRATransferGraphController(model, obs, 155, "fresh", adapter_lr=lr)
        else:
            controller = _cpu_controller(reference, "fresh", 0., adapter_lr=lr)
        try:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(155)
                action = _solve(controller, root)
            pool = controller.runner.engine._action_pool
            groups = pool.critic_optim.param_groups
            rates = {id(p): g["lr"] for g in groups for p in g["params"]}
            for name, param in pool.critic.named_parameters():
                if param.requires_grad:
                    factor = name.endswith((".lora_A", ".lora_B"))
                    assert rates[id(param)] == (lr if factor and lr is not None else 3e-4)
                else:
                    assert id(param) not in rates
            assert all(g["lr"] == cfg.inner_actor_lr for g in pool.actor_optim.param_groups)
            return action, deepcopy(pool.critic.state_dict())
        finally:
            if device == "cuda":
                controller.close()

    baseline = run(None)
    assert_tree_close(run(3e-4), baseline)
    _, faster = run(3e-3)
    # B starts at zero, so the first AdamW step scales directly with its LR.
    for key, value in baseline[1].items():
        if key.endswith(".lora_B"):
            assert value.count_nonzero()
            torch.testing.assert_close(faster[key], 10 * value, atol=1e-8, rtol=1e-5)
        elif not key.endswith(".lora_A"):
            assert torch.equal(faster[key], value)


def _check_snapshot(controller, previous, adapter, auxiliary):
    initial_actor, raw, _, final = controller.raw_snapshot()
    worker = controller.runner.engine
    assert controller.applied_rhos == (adapter, auxiliary)
    assert_tree_close(initial_actor.state_dict(), worker._actor_base.state_dict())
    assert not initial_actor.training and not raw.training
    donor = {} if previous is None else previous
    for name, param in raw.named_parameters():
        assert param.data_ptr() != final.get_parameter(name).data_ptr()
        if name.endswith("lora_A"):
            if adapter:
                assert_tree_close(param, donor[name])
            else:
                assert param.count_nonzero() and (not donor or not torch.equal(param, donor[name]))
        elif name.endswith("lora_B"):
            expected = adapter * donor[name] if adapter else torch.zeros_like(param)
            assert_tree_close(param, expected)
        else:
            prior = worker._critic_base.get_parameter(name.replace(".base.", "."))
            expected = prior
            if name.endswith(".base.weight"):
                assert not final.get_parameter(name).requires_grad
            elif auxiliary:
                expected = torch.lerp(donor[name], prior, 1 - auxiliary)
            assert_tree_close(param, expected)

    _, initial_q, _, final_q = controller.snapshot()
    for dense, adapted in ((initial_q, raw), (final_q, final)):
        assert_tree_close(dense.state_dict(), dense_lora_rl_critic(adapted).state_dict())
    return deepcopy(final.state_dict())


@pytest.mark.parametrize("mode,rho,coefficients", [
    ("fresh", .5, (0., 0.)), ("adapters", .5, (.5, 0.)),
    ("auxiliary", .5, (0., .5)), ("full", .5, (.5, .5)),
    ("full", 0., (0., 0.)), ("full", 1., (1., 1.)),
])
def test_two_decisions_and_episode_boundary(mode, rho, coefficients):
    reference = _worker("packed")
    controller = _cpu_controller(reference, mode, rho)
    worker = controller.runner.engine
    root = torch.randn(1, worker.cfg.latent_dim)
    outer = outer_snapshot(worker.agent)
    # Discard warmup donors and RNG on both paths before paired evaluation.
    _solve(controller, root)
    _solve(reference, root)
    previous = None
    for step in range(4):
        if step in (0, 3):
            controller.begin_episode()
            with pytest.raises(RuntimeError, match="No completed"):
                controller.snapshot()
        expected_coefs = coefficients if step in (1, 2) else (0., 0.)
        before = torch.get_rng_state()
        expected = _solve(reference, root)
        after = torch.get_rng_state()
        torch.set_rng_state(before)
        actual = _solve(controller, root)
        previous = _check_snapshot(controller, previous, *expected_coefs)
        assert_tree_close(torch.get_rng_state(), after)
        if not any(expected_coefs):
            assert_tree_close(actual, expected)
            assert_tree_close(inner_snapshot(worker), inner_snapshot(reference))
    assert_tree_close(outer_snapshot(worker.agent), outer)


@pytest.mark.parametrize("mode", MODES)
def test_target_reset_and_empty_optimizer_replay(mode):
    worker = _cpu_controller(_worker("packed"), mode, .5).runner.engine
    _solve(worker, torch.randn(1, worker.cfg.latent_dim))
    worker._prepare_workspace(t0=False)
    state = worker.state
    merged = dense_lora_rl_critic(state.critic)
    assert_tree_close(state.critic_target.state_dict(), merged.state_dict())
    assert state.replay.size == 0
    assert_tree_close(worker.alpha, worker._initial_inner_alpha())
    for optimizer in (state.actor_optim, state.critic_optim):
        assert optimizer.state
        for slots in optimizer.state.values():
            assert not any(tensor.count_nonzero() for tensor in slots.values())


@pytest.mark.skipif(not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available(),
                    reason="Requires scheduled CUDA GPU.")
def test_cuda_captured_fresh_control_and_transfer():
    torch.set_float32_matmul_precision("high")
    control = _worker("packed", device="cuda", compiled=False)
    agent = control.agent
    with pytest.raises(ValueError, match="compile"):
        validate_training_graph(control, frozen_mean_evaluation=True)
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    root = torch.randn(1, agent.cfg.latent_dim, device="cuda")
    outer = outer_snapshot(agent)
    reference = MeanActionGraph(control, root, seed=155, warmup=4)
    controls = [(reference(root)[0].detach().clone(), reference.rng_state.clone()) for _ in range(3)]
    controller = LoRATransferGraphController(model, obs, 155, "full")
    previous = None
    try:
        outside = torch.cuda.get_rng_state()
        for step, (action, rng) in enumerate(controls):
            if step == 2:
                controller.begin_episode()
            actual = _solve(controller, root)
            coefficients = (.5, .5) if step == 1 else (0., 0.)
            previous = _check_snapshot(controller, previous, *coefficients)
            assert_tree_close(controller.runner.rng_state, rng)
            if step != 1:
                assert_tree_close(actual, action)
        controller.reset_episode(155)
        assert_tree_close(_solve(controller, root), controls[0][0])
        assert_tree_close(outer_snapshot(agent), outer)
        assert_tree_close(torch.cuda.get_rng_state(), outside)
    finally:
        controller.close()
    assert agent.inner_engine.act == controller.original_act
