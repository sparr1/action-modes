import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slurm import tdmpc2_warmstart as runner


def test_grid_has_one_pair_per_budget_per_release():
    assert len(runner.PAIRS) == 84
    assert set(runner.PAIRS) == {(t, s, j) for t in runner.TASKS
                                 for s in (1, 2, 3) for j in (1, 2, 4, 8)}
    for i in range(0, 84, 28):
        assert len({(t, s) for t, s, _ in runner.PAIRS[i:i+28]}) == 7


@pytest.mark.parametrize("iterations", (1, 2, 4, 8))
def test_effective_iterations_after_native_heuristic(monkeypatch, iterations):
    env = SimpleNamespace(action_space=SimpleNamespace(shape=(38,)),
                          observation_space=SimpleNamespace(shape=(223,)))

    def build(cfg):
        assert cfg.iterations == 6 and cfg.enable_wandb is False
        cfg.iterations += 2
        return SimpleNamespace(cfg=cfg)

    monkeypatch.setattr(runner, "TDMPC2", build)
    agent = runner.make_agent(env, iterations, "cpu")
    assert agent.cfg.iterations == iterations


class Stub:
    def __init__(self):
        self._prev_mean = torch.zeros(3, 1)
        self.seed_log, self.calls = [], []

    def reset(self, seed=None):
        self.t = 0
        self._prev_mean.zero_()
        self.seed_log.append(seed)
        return np.ones(2, dtype=np.float32), {}

    def act(self, obs, *, t0, eval_mode):
        assert eval_mode
        self.calls.append((t0, self._prev_mean.sum().item()))
        self._prev_mean.fill_(1)
        return torch.rand(1)

    def step(self, a):
        self.t += 1
        return np.ones(2, dtype=np.float32), 1., False, self.t == 500, {}


def test_paired_stream_and_only_mean_is_reset():
    data = []
    for mode in ("warm", "cold"):
        env, agent = Stub(), Stub()
        row = runner.evaluate(env, agent, mode)
        assert env.seed_log == [55] + [None]*9
        assert row["lengths"] == [500]*10 and row["returns"] == [500.]*10
        assert agent.calls == ([(True, 0.)] + [(False, 3. if mode == "warm" else 0.)]*499)*10
        assert len(set(row["first_action_sha256"])) == 10
        data.append(row["first_action_sha256"])
    assert data[0] == data[1]


def test_no_overwrite(tmp_path):
    path = tmp_path / "result.json"
    runner.publish(path, {"x": 5})
    with pytest.raises(FileExistsError):
        runner.publish(path, {"x": 10})
    assert json.loads(path.read_text()) == {"x": 5}


def test_legacy_transform_applies_only_to_sequential_checkpoints():
    legacy = []
    for i, (task, replica, _) in enumerate(runner.PAIRS):
        assert runner.release_transform(task, replica, False) == "raw"
        if task.startswith("humanoid-") and replica == 3:
            legacy.append(i)
            assert runner.release_transform(task, replica, True) == "symlog"
        else:
            with pytest.raises(ValueError, match="sequential"):
                runner.release_transform(task, replica, True)
    assert legacy == [5, 12, 19, 26, 32, 39, 46, 53, 62, 69, 76, 83]


@pytest.mark.parametrize("mode", ["warm", "cold"])
def test_legacy_input_is_transformed_once_without_mutation(mode):
    obs = np.array([-3., 0., 1.], np.float32)
    seen = []
    agent = SimpleNamespace(_prev_mean=torch.ones(3, 1),
                            act=lambda x, **kw: seen.append(x) or x[:1])
    runner.action(agent, obs, True, mode, "symlog")
    runner.action(agent, obs, False, mode)
    torch.testing.assert_close(seen[0], torch.tensor([-1., 0., 1.])
                               * torch.tensor([4., 1., 2.]).log())
    torch.testing.assert_close(seen[1], torch.tensor([-3., 0., 1.]))
    assert agent._prev_mean.sum().item() == (3 if mode == "warm" else 0)
