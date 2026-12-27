"""Fresh critic-only LoRA through each staged SAC execution path."""
from copy import deepcopy
import os

import pytest
import torch

from RL.tdmpc2_core.ambi_agent import AMBITDMPC2Agent
from RL.tdmpc2_core.common import ensemble_vmap
from RL.tdmpc2_core.common.lora import LoRARLLinear
from RL.tdmpc2_core.frozen_graph import MeanActionGraph
from RL.tdmpc2_core.inner_improvement import InnerImprovementEngine
from RL.tdmpc2_core.whole_inner_graph import (
    WholeInnerGraph, _GraphRNG, disable_phase_timers, validate_graph_workload,
)
from tests.test_ambi_root_local_sac import _build_cfg
from tests.test_inner_critic_execution import MODES, _params
from tests.test_inner_entropy_graph import assert_tree_close, inner_snapshot, outer_snapshot
from tests.test_lora_rl_vmap import strict_aot


REUSE_MODES = ("lora_ema", "lora_cached", "lora_merged")


def _worker(mode, *, device="cpu", compiled=False, placement="input_hidden", scale=1., actor_steps=1):
    cfg = _build_cfg(**_params(
        inner_critic_execution=mode, inner_critic_adaptation="lora_rl",
        inner_critic_lora_rank=4, inner_critic_lora_layers=placement, inner_critic_lora_scale=scale,
        inner_actor_updates_per_round=actor_steps,
        inner_critic_target_tau=.05, inner_critic_target_update_interval=1,
        inner_rounds=2, inner_rollouts_per_round=8, inner_batch_size=16,
        inner_replay_capacity=32, inner_root_entropy_samples=0,
        sac_actor_loss_scale_mode="tdmpc2_percentile_range", inner_actor_loss_scale_update="per_update",
        q_num_bins=101, q_vmin=-10, q_vmax=10, compile=compiled, compile_strict=compiled,
    ))
    cfg.device, cfg.action_dim = device, 3
    # Reproduce the historical frozen worker's online-only LoRA preflight
    # as the CPU oracle. Accelerated CPU paths also run without CUDA graphs.
    cfg.inner_cuda_graph = device == "cuda" or mode == "standard"
    agent = AMBITDMPC2Agent(cfg)
    agent.model.eval()
    with torch.no_grad():
        for head in agent.model._Qs:
            head[-1].weight.normal_(std=.04)
        agent.model._pi[-1].weight.normal_(std=.02)
    worker = InnerImprovementEngine(agent)
    worker._whole_graph_worker = True
    worker.rng = _GraphRNG()
    disable_phase_timers(worker)
    return worker


def _check_pool(worker):
    pool = worker._action_pool
    dense = None if worker.cfg.inner_critic_execution == "standard" else "dense"
    assert worker._critic_base._vmap_preflight == pool.critic_target._vmap_preflight == dense
    assert pool.critic._vmap_preflight == "lora"
    assert isinstance(pool.critic_optim, torch.optim.AdamW)
    assert [group["weight_decay"] for group in pool.critic_optim.param_groups] == [2e-4, 0.]
    assert not any(isinstance(m, LoRARLLinear) for m in pool.critic_target.modules())
    assert all(not p.requires_grad and p.grad is None for p in pool.critic_target.parameters())
    assert any(isinstance(m, torch.nn.Dropout) and m.training and m.p == .01
               for m in pool.critic.modules())
    assert all(not m.training for m in pool.critic_target.modules())
    hidden_only = worker.cfg.inner_critic_lora_layers == "hidden"
    for head, base in zip(pool.critic, worker._critic_base):
        if hidden_only:
            assert head[0].weight.requires_grad and head[0].weight.grad is not None
        for i in ((1,) if hidden_only else (0, 1)):
            layer = head[i]
            assert isinstance(layer, LoRARLLinear) and layer.rank == 4
            assert not layer.base.weight.requires_grad and layer.base.weight.grad is None
            assert torch.equal(layer.base.weight, base[i].weight)
            assert layer.lora_B.count_nonzero() and layer.lora_A.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in pool.critic_params)


def _decisions(mode, mean, *, placement="input_hidden", actor_steps=1, scale=1., compiled=False):
    torch.default_generator.manual_seed(381)
    worker = _worker(mode, placement=placement, actor_steps=actor_steps, scale=scale, compiled=compiled)
    root = torch.randn(1, worker.cfg.latent_dim)
    initial = []
    prepare = worker._prepare_workspace
    update_targets = worker._maybe_update_targets
    steps = []
    last_critic_grad = None

    def check_reset(*, t0):
        prepare(t0=t0)
        state = worker.state
        assert_tree_close(state.critic_target.state_dict(), worker._critic_base.state_dict())
        factors = [m for m in state.critic.modules() if isinstance(m, LoRARLLinear)]
        assert len(factors) == (10 if placement == "hidden" else 20)
        assert not any(m.lora_B.count_nonzero() for m in factors)
        initial.append(torch.cat([m.lora_A.detach().flatten() for m in factors]))

    def record_step(*, critic_updated, actor_updated):
        # Compare every post-step EMA and gradient, including the four
        # consecutive policy steps that share each round's online critic.
        nonlocal last_critic_grad
        update_targets(critic_updated=critic_updated, actor_updated=actor_updated)
        state = worker.state
        critic_grad = torch.cat([p.grad.flatten() for p in state.critic_params])
        if critic_updated:
            last_critic_grad = critic_grad
            target = torch.cat([p.detach().flatten() for p in state.critic_target.parameters()])
            steps.append((critic_grad, target))
        elif actor_updated:
            # Actor backprop reaches actions without adding critic gradients.
            assert torch.equal(critic_grad, last_critic_grad)
            steps.append(torch.cat([p.grad.flatten() for p in state.actor_params]))

    worker._prepare_workspace = check_reset
    worker._maybe_update_targets = record_step
    outputs = []
    for decision in range(2):
        steps.clear()
        if decision:
            with torch.no_grad():
                for head in worker._critic_base:
                    head[0].weight.neg_()
                    head[1].weight.neg_()
                    head[-1].bias.add_(torch.linspace(-.4, .4, 101))
            worker.agent.outer_version += 1
        before = outer_snapshot(worker.agent)
        action, metrics, _ = worker.act(root, eval_mode=mean, collect_diagnostics=False)
        assert_tree_close(outer_snapshot(worker.agent), before)
        _check_pool(worker)
        assert metrics["inner_critic_optimizer_steps"] == metrics["inner_target_updates"] == 4
        assert metrics["inner_actor_optimizer_steps"] == 2 * actor_steps
        assert metrics["inner_compile_fallback"] == 0
        assert len(steps) == 4 + 2 * actor_steps
        outputs.append((action.clone(), inner_snapshot(worker), list(steps),
                        {k: float(v) for k, v in metrics.items() if not k.endswith("seconds")}))
    assert not torch.equal(*initial)
    return outputs, initial, torch.get_rng_state()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("mean", [True, False], ids=["mean", "sample"])
def test_lora_two_decisions_match_online_batched_reference(mode, mean):
    with torch.random.fork_rng(devices=[]):
        expected, factors, rng = _decisions("standard", mean)
        observed, actual_factors, actual_rng = _decisions(mode, mean)
    assert torch.equal(actual_rng, rng)
    assert_tree_close(actual_factors, factors)
    assert_tree_close(observed, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("mode", REUSE_MODES)
@pytest.mark.parametrize("mean", [True, False], ids=["mean", "sample"])
@pytest.mark.parametrize("placement", ["input_hidden", "hidden"])
def test_lora_weight_reuse_matches_packed_after_prior_refresh(mode, mean, placement):
    settings = dict(placement=placement, actor_steps=4, scale=.7)
    with torch.random.fork_rng(devices=[]):
        expected, factors, rng = _decisions("packed", mean, **settings)
        observed, actual_factors, actual_rng = _decisions(mode, mean, **settings)
    assert torch.equal(actual_rng, rng)
    assert_tree_close(actual_factors, factors)
    assert_tree_close(observed, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("mode", ["lora_cached", "lora_merged"])
def test_strict_aot_refreshes_lora_weights_across_rounds_and_decisions(mode, strict_aot):
    # A successful compile can still leave a module dictionary reading its
    # first tensors. Keep each compiled worker alive across changed priors.
    settings = dict(mean=True, actor_steps=4, scale=.7, compiled=True)
    with torch.random.fork_rng(devices=[]):
        expected, factors, rng = _decisions("packed", **settings)
        torch._dynamo.reset()
        strict_aot.clear()
        observed, actual_factors, actual_rng = _decisions(mode, **settings)
    assert ("_sac_critic_kernel", 3) in strict_aot
    assert ("_scaled_sac_actor_kernel", 1) in strict_aot
    assert torch.equal(actual_rng, rng)
    assert_tree_close(actual_factors, factors)
    assert_tree_close(observed, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("mode", MODES + REUSE_MODES)
def test_lora_compiles_online_target_and_prior(mode, strict_aot):
    worker = _worker(mode, compiled=True)
    action, metrics, _ = worker.act(torch.randn(1, worker.cfg.latent_dim), collect_diagnostics=False)
    assert torch.isfinite(action).all() and not metrics["inner_compile_fallback"]
    _check_pool(worker)
    assert ("_sac_critic_kernel", 4 if mode == "selective" else 3) in strict_aot
    assert ("_scaled_sac_actor_kernel", 1) in strict_aot


@pytest.mark.parametrize("mode", REUSE_MODES)
def test_lora_reuse_at_the_forward_boundary(mode, monkeypatch):
    """Check actual vmap arguments so falling back to re-stacking cannot pass parity alone."""
    worker = _worker(mode, actor_steps=4)
    forward = ensemble_vmap._tensor_mlp_vmap
    critic_calls, actor_calls, target_calls = [], [], []

    def inspect(params, inputs, spec, head_inputs):
        state = worker.state
        if state.critic_target is not None and params is state.critic_target._packed_weights:
            target_calls.append(params)
        elif torch.is_grad_enabled():
            # The optimizer needs live factors. Policy gradients only need
            # input derivatives, with the same dropout mode as the online Q.
            if inputs.requires_grad:
                actor_calls.append(params)
                assert all(not p.requires_grad for p in params.values())
                assert spec[0][3][-1]  # training dropout
                if mode == "lora_merged":
                    assert params is state.critic._merged_weights
                    assert all(layer[-1] is None for layer in spec)
            else:
                critic_calls.append(params)
                assert params["0.lora_A"].requires_grad and params["1.lora_B"].requires_grad
            if "0.lora_A" in params:
                for i in (0, 1):
                    frozen = params[f"{i}.base.weight"]
                    prior = worker._packed_prior[0][f"{i}.weight"]
                    assert (frozen is prior) == (mode != "lora_ema")
        return forward(params, inputs, spec, head_inputs)

    monkeypatch.setattr(ensemble_vmap, "_tensor_mlp_vmap", inspect)
    worker.act(torch.randn(1, worker.cfg.latent_dim), collect_diagnostics=False)
    assert len(critic_calls) == len(target_calls) == 4
    assert len(actor_calls) == 8
    target = worker._action_pool.critic_target
    for i, head in enumerate(target):
        for name, param in head.named_parameters():
            assert param.data_ptr() == target._packed_weights[name][i].data_ptr()
    if mode == "lora_merged":
        assert actor_calls[0] is not actor_calls[4]
        for i in (0, 4):
            assert all(params is actor_calls[i] for params in actor_calls[i:i + 4])
    else:
        assert all("0.lora_A" in params for params in actor_calls)


def test_historical_lora_graph_remains_evaluation_only():
    worker = _worker("standard")
    validate_graph_workload(worker, frozen_mean_evaluation=True)
    with pytest.raises(ValueError):
        validate_graph_workload(worker)


@pytest.mark.skipif(not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available(),
                    reason="Requires scheduled CUDA GPU.")
@pytest.mark.parametrize("mode,graph", [
    ("packed", WholeInnerGraph), ("selective", MeanActionGraph), ("lora_merged", WholeInnerGraph),
])
def test_cuda_captured_lora_reset_and_prior_refresh(mode, graph):
    settings = dict(device="cuda", compiled=True, actor_steps=4 if mode == "lora_merged" else 1)
    worker = _worker(mode, **settings)
    control = _worker(mode, **settings)
    root = torch.randn(1, worker.cfg.latent_dim, device="cuda")
    saved = deepcopy(worker.agent.checkpoint_state())
    with torch.no_grad():
        for head in worker._critic_base:
            head[0].weight.neg_()
            head[1].weight.neg_()
            head[-1].bias.add_(torch.linspace(-.5, .5, 101, device="cuda"))
    changed = deepcopy(worker.agent.checkpoint_state())
    worker.agent.load(saved)
    control.agent.load(saved)
    captured = graph(worker, root, seed=51, warmup=4)
    eager = graph(control, root, seed=51, warmup=4, capture=False)
    values = []
    for checkpoint in (saved, changed, saved):
        for runner in (captured, eager):
            runner.engine.agent.load(checkpoint)
            runner.reset_rng()
        before = outer_snapshot(worker.agent)
        outside = torch.cuda.get_rng_state()
        actual = captured(root)
        expected = eager(root)
        assert torch.equal(torch.cuda.get_rng_state(), outside)
        assert torch.equal(captured.rng_state, eager.rng_state)
        assert_tree_close(actual, expected, rtol=5e-5, atol=5e-7)
        assert_tree_close(inner_snapshot(worker), inner_snapshot(control), rtol=5e-5, atol=5e-7)
        assert_tree_close(outer_snapshot(worker.agent), before)
        _check_pool(worker)
        values.append(float(actual[1]["inner_q_target_mean"]))
    assert abs(values[0] - values[1]) > 1e-3
    assert values[0] == pytest.approx(values[2], abs=1e-6)
