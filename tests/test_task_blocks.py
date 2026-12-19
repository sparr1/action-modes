"""Block handoffs, replay, launcher compatibility and summary logging. No optimization."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

import main
from modes.blocks import TaskBlocks, BlockReplayBuffer


ROOT = Path(__file__).resolve().parents[1]


class Counter(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float64)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def __init__(self, end=0, limit=0):
        self.end, self.limit, self.resets = end, limit, 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.resets += 1
        self.t = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t)]), -1.0, self.t == self.end, self.t == self.limit, {}


class ProbeTask:
    def __init__(self, offset=0):
        self.offset = offset
        self.entries = 0

    def reset(self, seed=None):
        self.entries += 1

    def get_goal_length(self):
        return 1

    def get_goal(self):
        return self.entries

    def get_reward(self, state, action, contact):
        return state[0] + self.offset, {}

    def get_termination(self, state):
        return False


def modes():
    return [
        {"name": "A", "task": __name__ + ":ProbeTask", "next": ["B"]},
        {"name": "B", "task": __name__ + ":ProbeTask", "task_params": {"offset": 10},
         "include_goal": True, "next": ["B"]},
    ]


class BlockTests(unittest.TestCase):
    def test_two_500_step_blocks(self):
        raw = Counter()
        with TaskBlocks(raw, [500, 500], modes(), ["A"]) as env:
            env.reset(seed=55)
            for step in range(1, 1001):
                _, reward, terminated, truncated, info = env.step(np.zeros(1))
                self.assertEqual(info["task"], "A" if step <= 500 else "B")
                self.assertEqual(info["next_task"], "A" if step < 500 else "B")
                self.assertEqual(reward, step if step <= 500 else 10 + step)
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 1000)
            self.assertEqual(raw.resets, 1)

    def test_handoffs_self_repeats_and_replay(self):
        raw = Counter()
        with TaskBlocks(raw, [2, 1, 2], modes(), ["A"]) as env:
            obs, _ = env.reset(seed=55)
            replay = BlockReplayBuffer(5, env.observation_space, env.action_space, device="cpu")
            action = np.zeros(1, dtype=np.float32)
            for i, (name, incoming, goal, reward) in enumerate([
                ("A", "A", 0, 1), ("A", "B", 1, 2), ("B", "B", 2, 13),
                ("B", "B", 2, 14), ("B", "B", 2, 15),
            ]):
                nxt, r, term, trunc, info = env.step(action)
                self.assertTrue(env.observation_space.contains(nxt))
                self.assertEqual((r, info["task"], info["next_task"]), (reward, name, incoming))
                self.assertEqual(info["reward_info"]["task"], name)
                self.assertEqual(int(np.argmax(nxt["task"])), env.names.index(incoming))
                self.assertEqual(nxt["task_goal"].item(), goal)
                self.assertFalse(term)
                self.assertEqual(trunc, i == 4)
                replay.add({k: v[None] for k, v in obs.items()}, {k: v[None] for k, v in nxt.items()},
                           action[None], np.array([r]), np.array([trunc]), [{"TimeLimit.truncated": trunc}])
                for k in ("task", "task_goal"):
                    np.testing.assert_array_equal(replay.next_observations[k][i, 0], obs[k])
                self.assertEqual(replay.next_observations["observation"][i, 0, 0], i + 1)
                self.assertEqual(bool(replay.timeouts[i, 0]), trunc)
                obs = nxt
            self.assertEqual(raw.resets, 1)

    def test_early_end_suppresses_switch(self):
        for end, limit in [(1, 0), (0, 1)]:
            with TaskBlocks(Counter(end, limit), [1, 4], modes(), ["A"]) as env:
                env.reset(seed=9)
                _, _, term, trunc, info = env.step(np.zeros(1))
                self.assertEqual((term, trunc, info["next_task"]), (bool(end), bool(limit), "A"))
                self.assertEqual(env.tasks[1].entries, 0)

    def test_unrestricted_sampling_draws_all_four_pairs_and_reseeds(self):
        specs = modes()
        for mode in specs:
            del mode["next"]
        with TaskBlocks(Counter(), [1, 1], specs) as env:
            def draw(seed):
                _, first = env.reset(seed=seed)
                _, _, _, _, step = env.step(np.zeros(1))
                return first["task"], step["next_task"]
            pairs = [draw(seed) for seed in range(64)]
            self.assertEqual(pairs, [draw(seed) for seed in range(64)])
            self.assertEqual(set(pairs), {("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")})

    def test_launcher_and_best_trial_summary_with_and_without_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Probe.json").write_text(json.dumps(dict(
                alg="Stationary", alg_params={}, env="Count", seed=55, total_steps=6)))
            for label, scheduled in (("legacy", False), ("scheduled", True)):
                cfg = dict(overrides_alg={}, env_params={"max_episode_steps": 2},
                           configs=["Probe"], trials=1, logs="warn", save_trials="best", log_type="detailed")
                if scheduled:
                    cfg["blocks"] = dict(lengths=[1, 2], start_modes=["A"], modes=modes())
                path = root / f"{label}.json"
                path.write_text(json.dumps(cfg))
                args = ["main.py", "-r", str(path), "--alg-dir", tmp, "--log-dir", str(root / "logs")]
                with patch("sys.argv", args), patch.object(main.gym, "make",
                        side_effect=lambda env_id, max_episode_steps: Counter(limit=max_episode_steps)) as make:
                    with contextlib.redirect_stdout(io.StringIO()):
                        main.main()
                length = 3 if scheduled else 2
                make.assert_called_once_with("Count", max_episode_steps=length)
                trial = root / "logs" / label / "Probe_0"
                stats = (trial / "stats.txt").read_text().splitlines()
                self.assertEqual(len(stats), 6 // length)
                self.assertTrue(all(f"Steps = {length}," in line for line in stats))
                first = json.loads((trial / "train_episodes" / "episode_1.json").read_text())
                self.assertEqual(len(first["rewards"]), length)
                if scheduled:
                    self.assertEqual([item["task"] for item in first["info"]], ["A", "B", "B"])
                    self.assertIn("Mean B reward", stats[0])
                self.assertTrue((trial.parent / "models" / "scores.txt").is_file())

    def test_humanoid_configs_and_native_checkpoint(self):
        # This also checks the previously shipped one-hot slot order and complete native state.
        for filename in ("HumanoidStandPBlocks", "HumanoidPostureBlocks", "HumanoidPlaneCrawlP"):
            experiment = json.loads((ROOT / "configs/experiments" / (filename + ".json")).read_text())
            run = dict(experiment["overrides_alg"])
            if "blocks" in experiment:
                run["blocks"] = dict(experiment["blocks"], lengths=[2] if "StandP" in filename else [1, 1],
                                     start_modes=["StandP"])
            with main.build_domain(run, experiment["env_params"]) as env:
                obs, _ = env.reset(seed=55)
                self.assertEqual(obs["observation"].shape, (378,))
                self.assertEqual(set(obs), {"observation", "task" if "blocks" in run else "desired_goal"})
                if "blocks" in run:
                    np.testing.assert_array_equal(obs["task"], [1, 0])
                obs, reward, _, _, _ = env.step(np.zeros(env.action_space.shape))
                self.assertTrue(np.isfinite(reward))
                checkpoint = ROOT / "posture/runs/standp_500/model.zip"
                if filename == "HumanoidPostureBlocks" and checkpoint.is_file():
                    from RL.baselines import Baseline
                    agent = Baseline("SAC", env, {"start_from": str(checkpoint), "device": "cpu", "buffer_size": 32})
                    action, _ = agent.model.predict(obs, deterministic=True)
                    self.assertEqual(action.shape, (17,))
                    self.assertIsInstance(agent.model.replay_buffer, BlockReplayBuffer)


if __name__ == "__main__":
    unittest.main()
