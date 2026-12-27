"""Exercise full Q10 SAC decisions with a changing outer prior."""

from copy import deepcopy
import os

import pytest
import torch

from RL.tdmpc2_core.ambi_agent import AMBITDMPC2Agent
from RL.tdmpc2_core.frozen_graph import MeanActionGraph
from RL.tdmpc2_core.inner_improvement import InnerImprovementEngine
from RL.tdmpc2_core.whole_inner_graph import _GraphRNG, disable_phase_timers
from tests.test_ambi_root_local_sac import _build_cfg, _tiny_params
from tests.test_inner_entropy_graph import assert_tree_close, inner_snapshot, outer_snapshot
from tests.test_lora_rl_vmap import strict_aot


def _worker(execution, *, device="cpu", compiled=False):
    params = _tiny_params(
        wandb_mode="disabled", inner_critic_execution=execution, critic_ensemble_backend="vmap",
        compile=compiled, compile_strict=compiled,
        q_representation="distributional", num_q=10, q_pair_size=10, q_num_bins=101,
        q_vmin=-10, q_vmax=10, num_bins=101, dropout=.01, inner_critic_dropout_enabled=True,
        outer_q_actor_reduction="mean_all", outer_q_target_reduction="min_all",
        inner_q_actor_reduction="mean_all", inner_q_target_reduction="min_all",
        mppi_terminal_q_reduction="min_all", inner_finite_horizon=True,
        outer_critic_target="reward_only", inner_sac_critic_target="reward_only",
        outer_actor_entropy_mode="squashed", inner_actor_entropy_mode="squashed",
        log_std_mapping="tdmpc2_tanh", inner_log_std_mapping="tdmpc2_tanh",
        log_std_min=-10., log_std_max=2., inner_log_std_min=-10., inner_log_std_max=2.,
        sac_actor_loss_scale_mode="tdmpc2_percentile_range", inner_actor_loss_scale_update="per_update",
        inner_temperature_mode="inherit_outer", ent_coef=.0021, inner_critic_target_tau=.01,
        inner_actor_lr=.0003, inner_critic_lr=.0003, inner_actor_adam_eps=1e-5,
        train_unroll_horizon=3, outer_planning_horizon=3, inner_rollout_horizon=3,
        inner_rounds=2, inner_rollouts_per_round=8,
        inner_batch_size=16, inner_replay_capacity=48, inner_critic_updates_per_round=3,
        inner_actor_updates_per_round=2, inner_solve_interval=1, aux_return_mode="off",
        inner_root_entropy_samples=0, critic_geometry_diagnostics=False,
    )
    params.pop("inner_updates_per_round")
    cfg = _build_cfg(**params)
    cfg.action_dim = 3
    cfg.device = device
    cfg.inner_cuda_graph = device == "cuda"
    agent = AMBITDMPC2Agent(cfg)
    agent.model.eval()
    worker = InnerImprovementEngine(agent)
    worker._whole_graph_worker = True
    # Exercise the capture worker's shared random stream, including dropout.
    # CPU callers isolate the generator without requiring CUDA capture.
    worker.rng = _GraphRNG()
    disable_phase_timers(worker)
    return worker


def _check_critic_modes(worker):
    pool = worker._action_pool
    execution = worker.cfg.inner_critic_execution
    for module, active in ((pool.critic, True), (pool.critic_target, False),
                           (worker._critic_base, False), (worker.model._target_Qs, False)):
        assert module.training is active
        drops = [m for m in module.modules() if isinstance(m, torch.nn.Dropout)]
        assert drops and all(m.training is active and m.p == .01 for m in drops)
        assert module._vmap_preflight == (None if execution == "standard" else "dense")
    if execution in ("packed", "selective"):
        packed, _ = worker._packed_prior
        assert all(not tensor.requires_grad for tensor in packed.values())
        for name, tensor in packed.items():
            expected = torch.stack([head.get_parameter(name).detach() for head in worker._critic_base])
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    else:
        assert worker._packed_prior is None


def _run(execution, eval_mode):
    torch.default_generator.manual_seed(51)
    worker = _worker(execution)
    agent = worker.agent
    root = torch.randn(1, worker.cfg.latent_dim)
    policy_step = worker._sac_policy_step

    def checked_policy_step(*args, **kwargs):
        # Detached Q must still differentiate the sampled action without
        # accumulating policy gradients into the online critic.
        params = worker.state.critic_params
        before = [(p.grad, p.grad._version) for p in params]
        result = policy_step(*args, **kwargs)
        for p, (grad, version) in zip(params, before):
            assert p.grad is grad and grad._version == version
        return result

    worker._sac_policy_step = checked_policy_step
    critic = worker._compile_regions["critic"]
    kernel = critic.eager
    draws, targets = [], []

    def checked_critic(*args, **kwargs):
        # Both full noise tensors must be drawn before selecting horizon rows.
        draws.append((args[6], args[8], args[9]))
        outputs = kernel(*args, **kwargs)
        targets.append(outputs[2].detach())
        return outputs

    critic.eager = checked_critic
    results = []
    for decision in range(2):
        # Give each head a distinct, nonzero value signal. The second solve
        # reuses the action pool but must read the updated outer weights.
        with torch.no_grad():
            for head in agent.model._Qs:
                head[-1].weight.normal_(std=.04)
            agent.model._pi[-1].weight.normal_(std=.015)
            agent.actor_loss_scale.fill_(3. + decision)
        agent.outer_version += 1
        before = outer_snapshot(agent)
        draws.clear()
        targets.clear()
        action, metrics, lengths = worker.act(root, eval_mode=eval_mode, collect_diagnostics=False)
        assert torch.isfinite(action).all()
        assert metrics["inner_critic_optimizer_steps"] == metrics["inner_target_updates"] == 6
        assert metrics["inner_actor_optimizer_steps"] == 4
        assert metrics["inner_temperature_optimizer_steps"] == metrics["inner_compile_fallback"] == 0
        assert metrics["inner_actor_loss_scale_initial"] == 3. + decision
        assert_tree_close(outer_snapshot(agent), before)
        assert all(p.grad is None for p in agent.model.parameters())
        pool = worker._action_pool
        assert all(not p.requires_grad and p.grad is None for p in pool.critic_target.parameters())
        _check_critic_modes(worker)
        gradients = [p.grad.clone() for p in (*pool.actor_params, *pool.critic_params)]
        assert all(torch.isfinite(grad).all() for grad in gradients)
        assert len(draws) == 6 and any(0 < end.sum() < end.numel() for _, end, _ in draws)
        for current, _, prior in draws:
            assert current.shape == prior.shape == (16, 3) and not torch.equal(current, prior)
        results.append({
            "rng": (torch.get_rng_state(), list(draws)),
            "action": action, "lengths": lengths, "state": inner_snapshot(worker),
            "gradients": gradients, "targets": torch.stack(targets),
            "metrics": {k: float(v) for k, v in metrics.items() if not k.endswith("seconds")},
        })
    return results


@pytest.mark.parametrize("eval_mode", [True, False], ids=["mean", "sample"])
@pytest.mark.parametrize("execution", ["batched", "packed", "selective"])
def test_q10_execution_modes_preserve_two_complete_decisions(execution, eval_mode):
    with torch.random.fork_rng(devices=[]):
        reference = _run("standard", eval_mode)
        actual = _run(execution, eval_mode)
    for observed, expected in zip(actual, reference):
        assert_tree_close(observed.pop("rng"), expected.pop("rng"))
        # The selective path changes GEMM row counts at horizon boundaries.
        tol = dict(rtol=2e-5, atol=2e-6) if execution == "selective" else {}
        assert_tree_close(observed, expected, **tol)


@pytest.mark.parametrize("execution", ["batched", "packed", "selective"])
def test_strict_aot_q10_solve_keeps_all_heads_batched(execution, strict_aot):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(51)
        worker = _worker(execution, compiled=True)
        root = torch.randn(1, worker.cfg.latent_dim)
        means = []
        for bias in (0., .4):
            with torch.no_grad():
                for head in worker._critic_base:
                    head[-1].bias.copy_(torch.linspace(-bias, bias, 101))
            action, metrics, _ = worker.act(root, eval_mode=True, collect_diagnostics=False)
            assert torch.isfinite(action).all() and metrics["inner_compile_fallback"] == 0
            _check_critic_modes(worker)
            means.append(float(metrics["inner_q_target_mean"]))
        assert abs(means[0] - means[1]) > 1e-3
    # In addition to the usual three Q passes, selective execution batches
    # the three policy blocks together and evaluates a Q overflow block.
    assert ("_sac_critic_kernel", 5 if execution == "selective" else 3) in strict_aot
    assert ("_scaled_sac_actor_kernel", 1) in strict_aot


@pytest.mark.skipif(not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available(),
                    reason="Requires scheduled CUDA GPU.")
@pytest.mark.parametrize("execution", ["packed", "selective"])
def test_cuda_captured_graph_refreshes_prior_after_checkpoint_load(execution):
    worker = _worker(execution, device="cuda", compiled=True)
    control = _worker(execution, device="cuda", compiled=True)
    root = torch.randn(1, worker.cfg.latent_dim, device="cuda")
    saved = deepcopy(worker.agent.checkpoint_state())
    with torch.no_grad():
        for head in worker._critic_base:
            head[-1].weight.normal_(std=.04)
            head[-1].bias.add_(torch.linspace(-.4, .4, 101, device=root.device))
    changed = deepcopy(worker.agent.checkpoint_state())
    worker.agent.load(saved)
    control.agent.load(saved)
    replay = MeanActionGraph(worker, root, seed=51, warmup=4)
    uncaptured = MeanActionGraph(control, root, seed=51, warmup=4, capture=False)
    means = []
    for checkpoint in (saved, changed, saved):
        # Keep the same private worker and graph allocations across loads.
        for runner in (replay, uncaptured):
            runner.engine.agent.load(checkpoint)
            runner.reset_rng()
        before = outer_snapshot(worker.agent)
        outside = torch.cuda.get_rng_state()
        actual = replay(root)
        expected = uncaptured(root)
        assert torch.equal(outside, torch.cuda.get_rng_state())
        assert torch.equal(replay.rng_state, uncaptured.rng_state)
        assert_tree_close(actual, expected, rtol=5e-5, atol=5e-7)
        assert_tree_close(inner_snapshot(worker), inner_snapshot(control), rtol=5e-5, atol=5e-7)
        assert_tree_close(outer_snapshot(worker.agent), before)
        _check_critic_modes(worker)
        means.append(float(actual[1]["inner_q_target_mean"]))
    assert means[0] == pytest.approx(means[2], abs=1e-6)
    assert abs(means[0] - means[1]) > 1e-3
