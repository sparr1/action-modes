"""Fresh critic-only LoRA through each staged SAC execution path."""
from copy import deepcopy
import os

import pytest
import torch

from RL.tdmpc2_core.ambi_agent import AMBITDMPC2Agent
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


def _worker(mode, *, device="cpu", compiled=False):
    cfg = _build_cfg(**_params(
        inner_critic_execution=mode, inner_critic_adaptation="lora_rl",
        inner_critic_lora_rank=4, inner_critic_lora_layers="input_hidden",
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
    for head, base in zip(pool.critic, worker._critic_base):
        for i in (0, 1):
            layer = head[i]
            assert isinstance(layer, LoRARLLinear) and layer.rank == 4
            assert not layer.base.weight.requires_grad and layer.base.weight.grad is None
            assert torch.equal(layer.base.weight, base[i].weight)
            assert layer.lora_B.count_nonzero() and layer.lora_A.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in pool.critic_params)


def _decisions(mode, mean):
    torch.default_generator.manual_seed(381)
    worker = _worker(mode)
    root = torch.randn(1, worker.cfg.latent_dim)
    initial = []
    prepare = worker._prepare_workspace

    def check_reset(*, t0):
        prepare(t0=t0)
        state = worker.state
        assert_tree_close(state.critic_target.state_dict(), worker._critic_base.state_dict())
        factors = [m for m in state.critic.modules() if isinstance(m, LoRARLLinear)]
        assert len(factors) == 20 and not any(m.lora_B.count_nonzero() for m in factors)
        initial.append(torch.stack([head[0].lora_A.detach().clone() for head in state.critic]))

    worker._prepare_workspace = check_reset
    outputs = []
    for decision in range(2):
        if decision:
            with torch.no_grad():
                for head in worker._critic_base:
                    head[-1].bias.add_(torch.linspace(-.4, .4, 101))
            worker.agent.outer_version += 1
        before = outer_snapshot(worker.agent)
        action, metrics, _ = worker.act(root, eval_mode=mean, collect_diagnostics=False)
        assert_tree_close(outer_snapshot(worker.agent), before)
        _check_pool(worker)
        assert metrics["inner_critic_optimizer_steps"] == metrics["inner_target_updates"] == 4
        assert metrics["inner_actor_optimizer_steps"] == 2 and metrics["inner_compile_fallback"] == 0
        pool = worker._action_pool
        outputs.append((action.clone(), inner_snapshot(worker),
                        [p.grad.clone() for p in (*pool.critic_params, *pool.actor_params)],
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


@pytest.mark.parametrize("mode", MODES)
def test_lora_compiles_online_target_and_prior(mode, strict_aot):
    worker = _worker(mode, compiled=True)
    action, metrics, _ = worker.act(torch.randn(1, worker.cfg.latent_dim), collect_diagnostics=False)
    assert torch.isfinite(action).all() and not metrics["inner_compile_fallback"]
    _check_pool(worker)
    assert ("_sac_critic_kernel", 4 if mode == "selective" else 3) in strict_aot
    assert ("_scaled_sac_actor_kernel", 1) in strict_aot


def test_historical_lora_graph_remains_evaluation_only():
    worker = _worker("standard")
    validate_graph_workload(worker, frozen_mean_evaluation=True)
    with pytest.raises(ValueError):
        validate_graph_workload(worker)


@pytest.mark.skipif(not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available(),
                    reason="Requires scheduled CUDA GPU.")
@pytest.mark.parametrize("mode,graph", [("packed", WholeInnerGraph), ("selective", MeanActionGraph)])
def test_cuda_captured_lora_reset_and_prior_refresh(mode, graph):
    worker = _worker(mode, device="cuda", compiled=True)
    control = _worker(mode, device="cuda", compiled=True)
    root = torch.randn(1, worker.cfg.latent_dim, device="cuda")
    saved = deepcopy(worker.agent.checkpoint_state())
    with torch.no_grad():
        for head in worker._critic_base:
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
