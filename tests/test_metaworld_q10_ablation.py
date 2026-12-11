"""Contract tests for the final-checkpoint Meta-World Q10 ablation worker."""

import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from RL.AMBITDMPC2 import AMBITDMPC2
from slurm.eval_metaworld_assembly import rollout
from slurm.eval_metaworld_q10_ablation import (
    SETTINGS,
    checkpoint_config,
    configure_workload,
    validate_runtime,
    verify_decision,
    workload,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def context():
    run = json.loads((ROOT / "configs/metaworld/algs/ambi_state_mrsq_q10.json").read_text())
    return SimpleNamespace(
        trial_run_params={**run, "seed": 56},
        experiment_params={"env_params": {"task": "push"}},
        metadata={"checkpoint": {"step": 1_000_000}},
    )


@pytest.mark.parametrize("setting", SETTINGS)
def test_workload_resolves_through_learner_config(context, setting):
    run, _ = checkpoint_config(context, "push", 56)
    selected = workload(setting)
    configure_workload(run["alg_params"], selected)
    learner = object.__new__(AMBITDMPC2)
    learner.env = SimpleNamespace(
        observation_type="state",
        observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(39,), dtype=np.float32),
        action_space=gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32),
        spec=SimpleNamespace(max_episode_steps=100),
    )
    learner.run_params = {**run, "device": "cpu"}
    learner.custom_params = {**run["alg_params"], "device": "cpu"}
    cfg = learner._build_cfg(learner.custom_params)
    model = SimpleNamespace(
        cfg=cfg, agent=SimpleNamespace(model=SimpleNamespace(q_backend=SimpleNamespace(pair_size=10))),
    )
    validate_runtime(model, run["alg_params"])
    assert cfg.inner_operator == "sac"
    assert cfg.inner_model_step_budget == selected["model_steps_per_decision"]
    assert cfg.inner_critic_updates_per_action == selected["critic_updates_per_decision"]
    assert cfg.inner_actor_updates_per_action == selected["actor_updates_per_decision"]
    assert cfg.inner_replay_capacity >= cfg.inner_model_step_budget
    if setting == "j8":
        assert cfg.inner_replay_capacity == 3072
    assert cfg.seed == 55 and not cfg.wandb
    assert context.trial_run_params["seed"] == 56
    assert context.trial_run_params["alg_params"]["inner_rounds"] == 8


def test_preflight_rejects_wrong_task_wrong_seed_and_incomplete_checkpoint(context):
    with pytest.raises(ValueError, match="for seed 56"):
        checkpoint_config(context, "assembly", 56)
    with pytest.raises(ValueError, match="for seed 55"):
        checkpoint_config(context, "push", 55)
    context.metadata["checkpoint"]["step"] = 950_000
    with pytest.raises(ValueError, match="final Meta-World"):
        checkpoint_config(context, "push", 56)


def test_prior_counter_guard_rejects_any_inner_work_or_compile_fallback():
    metrics = {
        "inner_active": 0.0,
        "inner_rounds": 0.0,
        "inner_model_steps": 0.0,
        "inner_critic_optimizer_steps": 0.0,
        "inner_actor_optimizer_steps": 0.0,
        "inner_temperature_optimizer_steps": 0.0,
        "inner_compile_fallback": 0.0,
    }
    verify_decision(metrics, selected=workload("j0"))
    for key in metrics:
        with pytest.raises(RuntimeError, match=key):
            verify_decision({**metrics, key: 1}, selected=workload("j0"))


def test_shared_evaluation_keeps_one_seed_and_uses_final_raw_step_success():
    class Environment:
        def __init__(self):
            self.seeds = []
            self.decisions = 0

        def reset(self, *, seed):
            self.seeds.append(seed)
            self.decisions = 0
            return np.zeros(39, dtype=np.float32), {}

        def step(self, action):
            self.decisions += 1
            done = self.decisions == 100
            # Success early in every episode and only on even final steps.
            success = not done or len(self.seeds) % 2 == 0
            return np.ones(39, dtype=np.float32), 0.5, False, done, {"success": int(success)}

    class Controller:
        agent = SimpleNamespace(last_inner_metrics={})

        def predict(self, obs, *, deterministic, episode_start, collect_diagnostics):
            assert deterministic and not collect_diagnostics
            assert episode_start == (env.decisions == 0)
            return np.zeros(4, dtype=np.float32), None

    env = Environment()
    checked = []
    rows = rollout(Controller(), env, smoke=False, verify_decision=checked.append)
    assert env.seeds == [55] + [None] * 9
    assert len(checked) == 1000
    assert [row["success"] for row in rows] == [0, 1] * 5
    assert all(row["decisions"] == 100 and row["return"] == 50 for row in rows)
