"""Controls and workload checks for the Q10 latency experiment."""

import pytest
import torch

from slurm import benchmark_q10_lora as benchmark
from tests.test_inner_entropy_graph import make_agent


@pytest.mark.parametrize("arm", benchmark.ARMS)
def test_recipe_preserves_reference_and_disables_publication(arm):
    options = dict(inner_rounds=8, inner_critic_updates_per_round=16, inner_actor_updates_per_round=4,
                   inner_rollouts_per_round=128, inner_batch_size=256, inner_rollout_horizon=3)
    expected = options.copy()
    benchmark.configure(options, arm)
    assert all(options[k] == v for k, v in expected.items())
    assert options["wandb"] is False and options["wandb_mode"] == "disabled"
    assert options["compile"] == options["compile_strict"] == (arm != "lora96-uncompiled")
    assert options["inner_cuda_graph"] is True
    assert options["critic_ensemble_backend"] == "vmap"
    if arm.startswith("lora"):
        assert options["inner_critic_adaptation"] == "lora_rl"
        assert options["inner_critic_lora_rank"] == (16 if arm.startswith("lora16") else 96)
    else:
        assert options["inner_critic_adaptation"] == "clone"


@pytest.mark.parametrize("arm", ["dense-batched", "lora16-batched", "lora96-uncompiled"])
def test_worker_can_measure_updates_from_finished_solve(monkeypatch, arm):
    # The CUDA timing harness reuses the populated action pool once the last
    # timed solve finishes. Exercise those real updates on a tiny CPU agent.
    agent = make_agent()
    opts = {}
    benchmark.configure(opts, arm)
    opts.update(compile=False, compile_strict=False)
    if arm.startswith("lora"):
        opts["inner_critic_lora_rank"] = 4
    for k, v in opts.items():
        setattr(agent.cfg, k, v)
    monkeypatch.setattr(benchmark, "validate_training_graph", lambda *args, **kwargs: None)
    worker = benchmark.prepare_worker(agent, arm)
    for _ in range(2):
        _, stats, _ = worker.act(torch.zeros(1, agent.cfg.latent_dim), eval_mode=True, collect_diagnostics=False)
        assert stats["inner_compile_fallback"] == 0
        assert stats["inner_actor_optimizer_steps"] == stats["inner_critic_optimizer_steps"] == 2
    pool = worker._action_pool
    assert pool.replay.size == 8
    assert pool.critic._vmap_preflight == ("lora" if arm.startswith("lora") else "dense")
    assert pool.critic_target._vmap_preflight == "dense"
    worker.state = pool
    loss = worker._run_update_counts(critic_count=1, actor_count=0, temperature_count=0)[0]["critic_loss"]
    assert torch.isfinite(loss) and pool.critic_target_steps == 1


def test_runner_counts_and_fixed_work():
    class Runner:
        calls = 0

        def reset_rng(self):
            self.did_reset = True

        def __call__(self, root):
            self.calls += 1
            return root, dict(inner_model_steps=3072, inner_critic_optimizer_steps=128,
                              inner_actor_optimizer_steps=32, inner_compile_fallback=0), []

    runner = Runner()
    roots = [torch.randn(1, 8) for _ in range(8)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "synchronize", lambda: None)
        result = benchmark.solve_timings(runner, roots, 3)
    assert runner.did_reset and runner.calls == 5 + 3 * len(roots)
    assert len(result["samples_ms"]) == 3


def test_eager_graph_scale_levels_match_ordinary_actor_updates():
    from copy import deepcopy
    from tests.test_inner_entropy_graph import assert_tree_close, inner_snapshot

    agents = [make_agent(update="per_update") for _ in range(2)]
    agents[1].load(deepcopy(agents[0].checkpoint_state()))
    root = torch.ones(1, agents[0].cfg.latent_dim)
    agents[1].inner_engine._graph_scale_levels = root.new_tensor([5., 95.])
    for agent in agents:
        agent.inner_engine.act(root, eval_mode=True, collect_diagnostics=False)
    assert_tree_close(inner_snapshot(agents[0].inner_engine), inner_snapshot(agents[1].inner_engine))
