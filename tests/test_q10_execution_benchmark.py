"""Tests of the Q10 frozen execution benchmark and its cross-process checks."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slurm import benchmark_q10_execution as bench
from tests.test_inner_entropy_graph import make_agent
from tests.test_lora_rl_vmap import _critic
from RL.tdmpc2_core.common import lora


def command(arm):
    return ["--arm", arm, "--checkpoint", "checkpoint", "--checkpoint-sha256", "a",
            "--metadata-sha256", "b", "--output", "output"]


@pytest.mark.parametrize("arm", bench.ARMS)
def test_recipe_and_reference_contract(arm):
    if arm in lora.LORA_EXECUTION_MODES:
        with pytest.raises(SystemExit):
            bench.parse_args(command(arm) + ["--reference", "ref.json"])
        with pytest.raises(SystemExit):
            bench.parse_args(command(arm) + ["--rank", "16"])
        with pytest.raises(RuntimeError, match="rank"):
            bench.check_config(SimpleNamespace(**bench.RECIPE, inner_critic_execution=arm), arm)
        return
    extra = ["--reference", "ref.json"] if arm in ("packed", "selective") else []
    args = bench.parse_args(command(arm) + extra)
    assert args.execution == "mean" and args.repeats == 5
    assert bench.parse_args(command(arm) + extra + ["--execution", "sample"]).execution == "sample"
    if arm == "packed":
        assert bench.parse_args(command(arm)).reference is None
    else:
        with pytest.raises(SystemExit):
            bench.parse_args(command(arm) + ([] if extra else ["--reference", "ref.json"]))
    cfg = SimpleNamespace(**bench.RECIPE, inner_critic_execution=arm)
    bench.check_config(cfg, arm)
    for key in ("wandb", "wandb_mode", "inner_rounds", "compile_strict", "inner_critic_execution",
                "inner_rollouts_per_round", "inner_actor_updates_per_round", "inner_finite_horizon"):
        bad = deepcopy(cfg)
        setattr(bad, key, None)
        with pytest.raises(RuntimeError, match=key):
            bench.check_config(bad, arm)


def test_disabled_wandb_required(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    with pytest.raises(RuntimeError, match="WANDB_MODE"):
        bench.run(bench.parse_args(command("standard")))


@pytest.mark.parametrize("rank", [16, 96])
@pytest.mark.parametrize("arm", bench.ARMS)
def test_lora_recipe_and_frozen_controls(rank, arm):
    args = command(arm) + ["--rank", str(rank), "--execution", "sample"]
    if arm in ("packed", "selective", *lora.LORA_EXECUTION_MODES):
        args += ["--reference", "ref.json"]
    assert bench.parse_args(args).rank == rank
    assert bench.parse_args(command("standard")).rank == 0
    with pytest.raises(SystemExit):
        bench.parse_args(command("standard") + ["--rank", "32"])
    params = dict(bench.RECIPE, inner_critic_execution=arm, inner_critic_target_initialization="online")
    bench.base.configure(params, f"lora{rank}-batched")
    bench.check_config(SimpleNamespace(**params), arm, rank)
    for key in ("inner_critic_lora_rank", "inner_critic_lora_layers", "inner_critic_lora_scale",
                "inner_critic_lora_weight_decay", "inner_critic_target_initialization"):
        with pytest.raises(RuntimeError, match=key):
            bench.check_config(SimpleNamespace(**dict(params, **{key: None})), arm, rank)
    assert bench.graph_class("mean", rank, arm) is bench.base.MeanActionGraph
    runner = bench.graph_class("sample", rank, arm)
    assert runner._solve is bench.WholeInnerGraph._solve
    assert runner._frozen_mean_evaluation == (arm == "standard")
    assert bench.graph_class("sample", 0, arm) is bench.WholeInnerGraph


def test_lora_adapter_checks_require_active_factors_frozen_kernels_and_dense_ema():
    prior = _critic(None)
    online = lora.make_lora_rl_critic(prior, rank=3)
    target = lora.dense_lora_rl_critic(online)
    optimizer = torch.optim.AdamW(lora.lora_rl_parameter_groups(online, 2e-4))
    pool = SimpleNamespace(critic=online, critic_target=target, critic_optim=optimizer,
                           critic_params=lora.trainable_parameters(online))
    worker = SimpleNamespace(_critic_base=prior, _action_pool=pool)
    with pytest.raises(RuntimeError, match="factors"):
        bench.check_adapters(worker, 3)
    online(torch.randn(32, 7, dtype=torch.float64)).square().mean().backward()
    optimizer.step()
    with pytest.raises(RuntimeError, match="target"):
        bench.check_adapters(worker, 3)
    lora.update_lora_rl_target_(online, target, .01)
    assert bench.check_adapters(worker, 3) == 20
    with torch.no_grad():
        online[0][0].base.weight.add_(.01)
    with pytest.raises(RuntimeError, match="frozen base"):
        bench.check_adapters(worker, 3)
    optimizer.param_groups[0]["weight_decay"] = 0.
    with pytest.raises(RuntimeError, match="parameter groups"):
        bench.check_adapters(worker, 3)


def test_probe_keeps_first_step_and_does_not_change_solve():
    left, right = make_agent(), make_agent()
    right.load(deepcopy(left.checkpoint_state()))
    probe = bench.observe_first_step(right.inner_engine)
    region = right.inner_engine._compile_regions["critic"]
    for i in range(2):
        root = torch.full((1, left.cfg.latent_dim), .25 * i)
        expected = left.inner_engine.act(root, eval_mode=True, collect_diagnostics=False)
        observed = right.inner_engine.act(root, eval_mode=True, collect_diagnostics=False)
        torch.testing.assert_close(expected[0], observed[0], atol=0, rtol=0)
        assert right.inner_engine._compile_regions["critic"] is region
        assert probe["rollout_noise"].numel() > 0
        assert probe["target"].numel() == right.cfg.inner_batch_size
        assert all(n.shape == (right.cfg.inner_batch_size, right.cfg.action_dim) for n in probe["noise"])
        assert not torch.equal(*probe["noise"])
        last = right.inner_engine._action_pool.critic_params
        assert len(probe["grad"]) == len(last)
        assert all(p.grad.data_ptr() != g.data_ptr() for p, g in zip(last, probe["grad"]))
        assert probe["loss"].isfinite()
        if i:
            assert not torch.equal(previous, probe["noise"][0])
        previous = probe["noise"][0].clone()


def comparison_pair(tmp_path):
    reference = tmp_path / "batched.json"
    baseline = {k: k for k in bench.IDENTITY}
    baseline.update(arm="batched", checks=dict(
        actions=[[.1, -.1]], targets=[1., 2.], changed_prior_targets=[.9, 1.9],
        loss=.02, rng_digest="rng", rng_bytes=16, noise_digest="draws", initial_rollout_digest="rollouts",
        rollout_noise_digest="policy draws",
    ))
    reference.write_text(json.dumps(baseline))
    grads = np.array([.01, -.5], dtype=np.float32)
    np.save(str(reference) + ".grad.npy", grads, allow_pickle=False)
    rollout = np.zeros((4, 1048), dtype=np.float32)
    np.save(str(reference) + ".rollout.npy", rollout, allow_pickle=False)
    return dict(baseline, arm="packed"), grads, reference, rollout


def test_compare_all_components(tmp_path):
    result, gradients, path, rollout = comparison_pair(tmp_path)
    result["checks"]["targets"][0] += 1.e-6
    deltas = bench.compare(result, gradients, path, rollout)
    assert deltas["targets"]["max_abs"] == pytest.approx(1.e-6)
    assert all(row["passed"] for row in deltas.values())


def test_matmul_precision_matches_reference_and_legacy_default(tmp_path):
    cmd = command("packed")
    assert bench.parse_args(cmd).matmul_precision == "high"
    assert bench.parse_args(cmd + ["--matmul-precision", "highest"]).matmul_precision == "highest"
    with pytest.raises(SystemExit):
        bench.parse_args(cmd + ["--matmul-precision", "medium"])
    result, gradients, path, rollout = comparison_pair(tmp_path)
    result["matmul_precision"] = "high"
    bench.compare(result, gradients, path, rollout)
    result["matmul_precision"] = "highest"
    with pytest.raises(ValueError, match="matmul precision"):
        bench.compare(result, gradients, path, rollout)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), matmul_precision="highest")))
    bench.compare(result, gradients, path, rollout)
    result["matmul_precision"] = "high"
    with pytest.raises(ValueError, match="matmul precision"):
        bench.compare(result, gradients, path, rollout)


def test_rank_must_match_reference_including_legacy_dense(tmp_path):
    result, gradients, path, rollout = comparison_pair(tmp_path)
    result["rank"] = 16
    with pytest.raises(ValueError, match="rank"):
        bench.compare(result, gradients, path, rollout)
    path.write_text(json.dumps(dict(json.loads(path.read_text()), rank=96)))
    with pytest.raises(ValueError, match="rank"):
        bench.compare(result, gradients, path, rollout)
    result["rank"] = 96
    bench.compare(result, gradients, path, rollout)


@pytest.mark.parametrize("arm", lora.LORA_EXECUTION_MODES)
def test_reuse_requires_matched_packed_reference(tmp_path, arm):
    result, gradients, path, rollout = comparison_pair(tmp_path)
    result.update(rank=16, arm=arm)
    baseline = dict(json.loads(path.read_text()), rank=16)
    for reference in (baseline, dict(baseline, arm="packed", rank=96),
                      dict(baseline, arm="packed", execution="wrong")):
        path.write_text(json.dumps(reference))
        with pytest.raises(ValueError, match="packed"):
            bench.compare(result, gradients, path, rollout)
    path.write_text(json.dumps(dict(baseline, arm="packed")))
    assert all(row["passed"] for row in bench.compare(result, gradients, path, rollout).values())
    result["checks"]["actions"][0][0] += .003
    with pytest.raises(RuntimeError, match="Diverged"):
        bench.compare(result, gradients, path, rollout)


@pytest.mark.parametrize("key", ("rng_digest", "noise_digest", "initial_rollout_digest", "loss",
                                 "gradients", "targets", "changed_prior_targets", "actions", "execution",
                                 "rollout", "rollout_noise_digest"))
def test_comparison_rejects_wrong_run_or_divergent_values(tmp_path, key):
    result, gradients, path, rollout = comparison_pair(tmp_path)
    if key == "gradients":
        gradients[0] += .1
    elif key == "rollout":
        rollout[0, 533] = 1.e-8
    elif key == "execution":
        result["execution"] = "sample"
    else:
        result["checks"][key] = 10.
    with pytest.raises((RuntimeError, ValueError)):
        bench.compare(result, gradients, path, rollout)


@pytest.mark.parametrize("rank", [0, 16, 96])
@pytest.mark.parametrize("arm", bench.ARMS)
def test_execution_flags_detect_fallback(arm, rank):
    module = SimpleNamespace(_vmap_preflight=None if arm == "standard" else "dense",
                             _packed_weights=object() if arm in lora.LORA_EXECUTION_MODES else None)
    online = SimpleNamespace(_vmap_preflight="lora" if rank else module._vmap_preflight,
                             _packed_weights=object() if arm in ("lora_cached", "lora_merged") else None,
                             _merged_weights=object() if arm == "lora_merged" else None)
    worker = SimpleNamespace(
        _critic_execution=arm, _critic_base=module,
        _packed_prior=object() if arm in ("packed", "selective", *lora.LORA_EXECUTION_MODES) else None,
        _action_pool=SimpleNamespace(critic=online, critic_target=module),
    )
    assert bench.execution_flags(worker, arm, rank)["inner_critic_execution"] == arm
    for ensemble, attr in [(module, "_packed_weights"), (online, "_packed_weights"), (online, "_merged_weights")]:
        original = getattr(ensemble, attr)
        setattr(ensemble, attr, object() if original is None else None)
        with pytest.raises(RuntimeError, match="weight reuse"):
            bench.execution_flags(worker, arm, rank)
        setattr(ensemble, attr, original)
    if rank:
        with pytest.raises(RuntimeError, match="preflight"):
            bench.execution_flags(worker, arm, 0)
    worker._critic_execution = "wrong"
    with pytest.raises(RuntimeError, match="execution"):
        bench.execution_flags(worker, arm, rank)
    worker._critic_execution = arm
    worker._packed_prior = object() if worker._packed_prior is None else None
    with pytest.raises(RuntimeError, match="packed"):
        bench.execution_flags(worker, arm, rank)
    module._vmap_preflight = "bad"
    with pytest.raises(RuntimeError, match="preflight"):
        bench.execution_flags(worker, arm, rank)


@pytest.mark.parametrize("arm", ("packed", *lora.LORA_EXECUTION_MODES))
def test_microbench_uses_live_worker_after_full_replay(monkeypatch, arm):
    from tests.test_lora_critic_execution import _worker

    worker = _worker(arm)
    worker.cfg.inner_rollouts_per_round = 768
    worker.cfg.inner_replay_capacity = 3072
    worker.act(torch.ones(1, worker.cfg.latent_dim), eval_mode=True, collect_diagnostics=False)
    flags = bench.execution_flags(worker, arm, 4)

    def inspect(operation, repetitions):
        output = operation()
        if output is not None:
            assert output.isfinite().all()
        return output

    monkeypatch.setattr(bench.base, "measure_graph", inspect)
    result = bench.base.critic_timings(worker)
    assert result["forward"].shape == (10, 256, 101)
    assert result["actor_q_input_grad"].shape == (256, worker.cfg.latent_dim + worker.cfg.action_dim)
    assert result["actor_q_input_grad"].count_nonzero()
    assert worker.state.critic_target_steps == 2
    assert flags == bench.execution_flags(worker, arm, 4)


@pytest.mark.parametrize("key", ["base", "merged"])
def test_adapter_probe_rejects_stale_cached_weights(key):
    from tests.test_lora_critic_execution import _worker

    worker = _worker("lora_merged")
    worker.act(torch.ones(1, worker.cfg.latent_dim), eval_mode=True, collect_diagnostics=False)
    assert bench.check_adapters(worker, 4) == 20
    q = worker._action_pool.critic
    if key == "base":
        q._packed_weights["0.base.weight"].neg_()
    else:
        q._merged_weights["1.weight"].neg_()
    with pytest.raises(RuntimeError, match="stale"):
        bench.check_adapters(worker, 4)
