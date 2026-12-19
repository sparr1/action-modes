"""Checks on the Humanoid-v4 geometry and the task-switch transition. No training."""
import unittest

import numpy as np

from posture_env import NAMES, SCORES, TASK_CODES, Postures, PostureReplay


class PostureTests(unittest.TestCase):
    def test_reward_distinguishes_planted_standing_from_hands_and_knees(self):
        with Postures("stand") as env:
            env.reset(seed=55, options={"start": "upright"})
            sim = env.unwrapped
            q, v = sim.init_qpos.copy(), sim.init_qvel.copy()

            def scores():
                sim.set_state(q, v)
                state = env.read_state()
                return [score(state)[0] for score in SCORES]

            sim.set_state(q, v)
            q[2] -= env.read_state()["foot_floor_gap"]
            stand, crawl = scores()
            self.assertAlmostEqual(stand, 1.0)
            self.assertLess(crawl, 0.2)

            q[2] += 0.4
            self.assertLess(scores()[0], 0.8)
            q[2] -= 0.4
            v[3] = 6.0
            self.assertLess(scores()[0], 0.8)
            v[3] = 0.0

            half_pitch = np.pi / 4
            q[3:7] = [np.cos(half_pitch), 0.0, np.sin(half_pitch), 0.0]
            for side in ("left", "right"):
                for joint, angle in (("hip_y", -75), ("knee", -110)):
                    address = sim.model.jnt_qposadr[sim.model.joint(f"{side}_{joint}").id]
                    q[address] = np.deg2rad(angle)
            sim.set_state(q, v)
            q[2] -= env.read_state()["left_hand_clearance"]
            stand, crawl = scores()
            self.assertLess(stand, 0.2)
            self.assertAlmostEqual(crawl, 1.0)

    def test_reward_and_replay_at_handoffs(self):
        block = 4
        schedule = (0, 1, 1, 0, 1)
        horizon = block * len(schedule)
        with Postures("joint", block=block, blocks=len(schedule)) as env:
            obs, _ = env.reset(seed=7, options={"schedule": schedule, "start": "upright"})
            replay = PostureReplay(horizon, env.observation_space, env.action_space, device="cpu")
            action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            for t in range(horizon):
                old = schedule[t // block]
                following = schedule[min((t + 1) // block, len(schedule) - 1)]
                nxt, reward, terminated, truncated, info = env.step(action)
                self.assertEqual(info["task"], NAMES[old])
                self.assertEqual(info["next_task"], NAMES[following])
                np.testing.assert_array_equal(obs["task"], TASK_CODES[old])
                np.testing.assert_array_equal(nxt["task"], TASK_CODES[following])
                self.assertAlmostEqual(reward, SCORES[old](env.read_state())[0])
                self.assertAlmostEqual(env.unwrapped.data.time, (t + 1) * env.unwrapped.dt)
                self.assertFalse(terminated)
                self.assertEqual(truncated, t + 1 == horizon)
                replay.add(
                    {key: value[None] for key, value in obs.items()},
                    {key: value[None] for key, value in nxt.items()},
                    action[None], np.array([reward]), np.array([terminated or truncated]),
                    [{"TimeLimit.truncated": truncated}],
                )
                np.testing.assert_array_equal(replay.next_observations["task"][t, 0], TASK_CODES[old])
                np.testing.assert_allclose(replay.next_observations["observation"][t, 0],
                                           env.unwrapped._get_obs(), rtol=1e-6)
                self.assertEqual(bool(replay.timeouts[t, 0]), truncated)
                obs = nxt


if __name__ == "__main__":
    unittest.main()
