"""Tests of the Q10 frozen execution benchmark and its cross-process checks."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slurm import benchmark_q10_execution as bench
from tests.test_inner_entropy_graph import make_agent


def command(arm):
    return ["--arm", arm, "--checkpoint", "checkpoint", "--checkpoint-sha256", "a",
            "--metadata-sha256", "b", "--output", "output"]


@pytest.mark.parametrize("arm", bench.ARMS)
def test_recipe_and_reference_contract(arm):
    extra = ["--reference", "ref.json"] if arm in ("packed", "selective") else []
    args = bench.parse_args(command(arm) + extra)
    assert args.execution == "mean" and args.repeats == 5
    assert bench.parse_args(command(arm) + extra + ["--execution", "sample"]).execution == "sample"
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


@pytest.mark.parametrize("arm", bench.ARMS)
def test_execution_flags_detect_fallback(arm):
    module = SimpleNamespace(_vmap_preflight=None if arm == "standard" else "dense")
    worker = SimpleNamespace(
        _critic_execution=arm, _critic_base=module,
        _packed_prior=object() if arm in ("packed", "selective") else None,
        _action_pool=SimpleNamespace(critic=module, critic_target=module),
    )
    assert bench.execution_flags(worker, arm)["inner_critic_execution"] == arm
    worker._critic_execution = "wrong"
    with pytest.raises(RuntimeError, match="execution"):
        bench.execution_flags(worker, arm)
    worker._critic_execution = arm
    worker._packed_prior = object() if worker._packed_prior is None else None
    with pytest.raises(RuntimeError, match="packed"):
        bench.execution_flags(worker, arm)
    module._vmap_preflight = "bad"
    with pytest.raises(RuntimeError, match="preflight"):
        bench.execution_flags(worker, arm)
