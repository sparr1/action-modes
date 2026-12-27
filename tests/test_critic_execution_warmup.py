"""Check frozen graph startup accounting separately from scored controller timing."""
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate_ambi_checkpoint as evaluator
from RL.tdmpc2_core.common.lora import LORA_EXECUTION_MODES
from RL.tdmpc2_core.frozen_graph import PROTOCOL
from tests.test_consecutive_checkpoint_evaluation import fake_runtime
from utils.ambi_benchmark import solver_seed


def evaluate(runtime, monkeypatch, execution, *, graph=True, consecutive=True, bundle=True):
    # Only the evaluator clock is patched. Each timed call advances one tick.
    monkeypatch.setattr(evaluator, "time", SimpleNamespace(perf_counter=itertools.count().__next__))
    params = dict(inner_operator="sac", inner_cuda_graph=True)
    if execution is not None:
        params["inner_critic_execution"] = execution
    options = dict(execution_action="mean", recording="returns",
                   execution_backend=PROTOCOL if graph else "native")
    if consecutive:
        options.update(episode_sampling="consecutive", environment_seed=77, num_episodes=3)
    resolved = dict(algorithm_config={"alg_params": params}, evaluation=options, selector="controller/graph",
                    comparison="controller", variant="graph", reference="prior", description="warmup test")
    run = {"episodes": [], "roots": []}
    recorder = SimpleNamespace(episode=lambda record, episode, events: record["episodes"].append(episode))
    result = evaluator.evaluate_preset(
        resolved, runtime.checkpoint, [] if consecutive else [101, 102, 103], controller_seed=55,
        max_steps=2, bundle=recorder if bundle else None, bundle_run=run if bundle else None,
    )
    return runtime.models[-1], runtime.envs[-1], result, run


@pytest.mark.parametrize("execution", [None, "standard", "batched", "packed", "selective", *LORA_EXECUTION_MODES])
@pytest.mark.parametrize("graph", [False, True])
def test_only_accelerated_graph_skips_native_warmup(fake_runtime, monkeypatch, execution, graph):
    model, env, result, run = evaluate(fake_runtime, monkeypatch, execution, graph=graph)
    native = int(not graph or execution in (None, "standard"))
    assert len(model.predictions) == 6 + native
    assert model.agent.inner_engine.boundaries == 3 + native
    assert env.reset_seeds == [77, None, None]
    assert model.global_seeds == model.agent.inner_engine.resets == [55]
    np.testing.assert_array_equal(env.actions, np.random.default_rng(55).uniform(size=6))
    assert run["native_warmup_seconds"] == native
    assert run["graph_setup_seconds"] == int(graph)
    assert run["warmup_including_compile_seconds"] == native + int(graph)
    if graph:
        assert model.saved_graph.resets == [55]
        assert result["graph_replays"] == 6
        for key in ("native_warmup_seconds", "graph_setup_seconds", "warmup_including_compile_seconds"):
            assert result[key] == run[key]
    else:
        assert model.saved_graph is None
    assert result["outer_state_unchanged"] and model.closed and env.closed
    assert result["model_metrics"]["inner_model_steps"]["count"] == 6
    assert result["model_metrics"]["inner_actor_optimizer_steps"]["mean"] == 32
    assert [episode["control_seconds"] for episode in run["episodes"]] == [2, 2, 2]


@pytest.mark.parametrize("execution", ["standard", "batched", "packed", "selective", *LORA_EXECUTION_MODES])
def test_independent_episodes_keep_their_own_streams(fake_runtime, monkeypatch, execution):
    model, env, result, _ = evaluate(fake_runtime, monkeypatch, execution, consecutive=False)
    seeds = [101, 102, 103]
    assert env.reset_seeds == ([101] if execution == "standard" else []) + seeds
    stream_seeds = [solver_seed(55, "episode", seed) for seed in seeds]
    assert model.agent.inner_engine.resets == model.saved_graph.resets == stream_seeds
    assert model.global_seeds == []
    expected = [x for seed in stream_seeds for x in np.random.default_rng(seed).uniform(size=2)]
    np.testing.assert_array_equal(env.actions, expected)
    assert result["graph_replays"] == 6


def test_no_bundle_still_sets_up_graph_once(fake_runtime, monkeypatch):
    model, env, result, _ = evaluate(fake_runtime, monkeypatch, "packed", bundle=False)
    assert len(model.predictions) == result["graph_replays"] == len(env.actions) == 6
    assert result["native_warmup_seconds"] == 0
    assert result["graph_setup_seconds"] == result["warmup_including_compile_seconds"] == 1


def test_mock_without_cfg_defaults_to_native_warmup(fake_runtime, monkeypatch):
    initialize = evaluator._initialize_frozen_model

    def without_cfg(*args, **kwargs):
        model, config = initialize(*args, **kwargs)
        return SimpleNamespace(agent=model.agent, predict=model.predict, _set_seed=model._set_seed,
                               close=model.close), config

    monkeypatch.setattr(evaluator, "_initialize_frozen_model", without_cfg)
    model, _, result, run = evaluate(fake_runtime, monkeypatch, None, graph=False)
    assert run["native_warmup_seconds"] == 1
    assert run["resolved_config"] == result["alg_params"]
    assert len(model.predictions) == 7
