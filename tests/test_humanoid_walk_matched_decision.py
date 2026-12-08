import json
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from slurm import humanoid_walk_matched_decision as matched


class TestEnv:
    __test__ = False

    def __init__(self):
        self.restores = 0

    def restore(self, decision):
        self.restores += 1
        self.decision = decision
        return np.array([decision], dtype=np.float32)

    def step(self, action):
        self.decision += 1
        return np.array([self.decision], dtype=np.float32), action[0], False, self.decision == 500, {}


class Controller:
    def __init__(self, rounds):
        self.runner = SimpleNamespace(calls=0)
        self.model = SimpleNamespace(
            predict=self.predict, agent=SimpleNamespace(last_inner_metrics={"rounds": rounds}),
        )
        self.rounds = rounds
        self.random = Random()
        self.draws = []

    def reset_episode(self, seed):
        self.random.seed(seed)

    def predict(self, observation, *, deterministic, episode_start, collect_diagnostics):
        assert deterministic and not episode_start and not collect_diagnostics
        draw = self.random.random()
        self.draws.append(draw)
        self.runner.calls += 1
        return np.array([self.rounds + draw]), None


def test_pair_changes_only_first_round_count_and_preserves_native_cutoff(monkeypatch):
    monkeypatch.setattr(matched, "restore_simulator_snapshot", lambda env, snapshot: env.restore(snapshot))
    checkpoint_env = TestEnv()
    controllers = {4: Controller(4), 8: Controller(8)}
    workloads = {4: {"rounds": 4}, 8: {"rounds": 8}}
    decision = 450
    first_seed, continuation_seed = matched.controller_seeds(0, decision)
    assert first_seed != continuation_seed
    obs_hash = matched.observation_digest(np.array([decision], dtype=np.float32))
    j4, j8 = (
        matched.rollout_branch(
            checkpoint_env, decision, obs_hash, controllers[rounds], controllers[8],
            workloads, rounds, first_seed, continuation_seed, decision,
        )
        for rounds in (4, 8)
    )
    assert checkpoint_env.restores == 2
    assert controllers[4].runner.calls == 1
    assert controllers[8].runner.calls == 99
    assert controllers[4].draws[0] == controllers[8].draws[49]
    assert controllers[8].draws[:49] == controllers[8].draws[50:]
    assert j4["native_truncation"] and j8["native_truncation"]
    assert j4["decisions"] == j8["decisions"] == 50
    assert j4["rewards"][1:] == j8["rewards"][1:]
    assert j8["return"] - j4["return"] == pytest.approx(4)
    assert j8["prefix_returns"]["25"] - j4["prefix_returns"]["25"] == pytest.approx(4)


def test_bank_requires_matching_checkpoint_and_root_indices(tmp_path):
    bank = tmp_path / "bank.json"
    settings = matched.protocol(smoke=True)
    identity = {"training_seed": 55, "checkpoint_sha256": "expected"}
    roots = [{"decision_index": decision} for decision in settings["decision_indices"]]
    episode = {"episode_index": 0, "roots": roots}
    contents = {
        **identity, "kind": "matched-decision-bank", "protocol": settings, "episodes": [episode],
    }
    bank.write_text(json.dumps(contents))
    assert matched.load_episode(bank, identity, settings, 0) == episode
    with pytest.raises(ValueError, match="does not match"):
        matched.load_episode(bank, {**identity, "training_seed": 56}, settings, 0)
    roots.pop()
    bank.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="paired decision indices"):
        matched.load_episode(bank, identity, settings, 0)
