"""Reward invariance, turn accounting, and the real launcher's physical reset/observation contract."""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from posture.evaluate_locomotion import rollout_metrics
from posture.humanoid_plane_task_info import LocomotionPose, pelvis_heading
from posture.locomotion import Rotate, WalkForward


DT = 0.015
ROOT = Path(__file__).resolve().parents[1]


def trajectory(mode, command, heading=0.0, forward=0.0, lateral=0.0, yaw_rate=0.0,
               duration=4.0, origin=(2.0, -3.0), height=1.3, up=1.0):
    xy = np.array(origin, dtype=float)
    pose = LocomotionPose(xy, heading, height, up)
    task = mode()
    task.set_task_info({"get_locomotion_pose": lambda: pose, "step_seconds": DT})
    task.reset(seed=17)
    task.set_goal(command)
    records, rewards = [], []
    for _ in range(round(duration / DT)):
        middle = heading + yaw_rate * DT / 2
        c, s = math.cos(middle), math.sin(middle)
        xy = xy + DT * np.array([c * forward - s * lateral, s * forward + c * lateral])
        heading = math.remainder(heading + yaw_rate * DT, math.tau)
        pose = LocomotionPose(xy, heading, height, up)
        reward, row = task.get_reward(None, None, None)
        rewards.append(reward)
        records.append(row)
    return records, rewards


class RewardTests(unittest.TestCase):
    def test_rotation_samples_the_literal_interval(self):
        pose = LocomotionPose(np.zeros(2), 0.0, 1.3, 1.0)
        for low, high in ((0.5, 1.5), (1, 1), (-1.5, 0.75), (-1.5, -0.25), (-1, -1), (0, 1), (0, 0)):
            with self.subTest(low=low, high=high):
                task = Rotate(min_command=low, max_command=high)
                task.set_task_info({"get_locomotion_pose": lambda: pose, "step_seconds": DT})
                for seed in range(16):
                    expected = np.random.default_rng(seed).uniform(low, high)
                    task.reset(seed)
                    self.assertEqual(task.get_goal(), expected)
                for command in (low, (low + high) / 2, high):
                    task.set_goal(command)
                    self.assertEqual(task.get_goal(), command)
                for command in (low - 1, high + 1):
                    with self.assertRaises(ValueError):
                        task.set_goal(command)
        for bounds in ((1, -1), (float("nan"), 1), (-1, float("inf"))):
            with self.assertRaises(ValueError):
                Rotate(min_command=bounds[0], max_command=bounds[1])
        with self.assertRaises(ValueError):
            WalkForward(min_command=-1, max_command=1)
        with self.assertRaises(ValueError):
            Rotate(min_command=-1, max_command=-1).set_goal(1)
        with self.assertRaises(ValueError):
            Rotate(min_command=0.5, max_command=1.5).set_goal(-1)

    def test_forward_at_any_yaw_and_translation(self):
        _, expected = trajectory(WalkForward, 1, forward=1)
        for degrees in (33, 45, 90, 180, 270):
            rows, rewards = trajectory(WalkForward, 1, math.radians(degrees), forward=1, origin=(-21, 17))
            np.testing.assert_allclose(rewards, expected, atol=1e-11)
            self.assertAlmostEqual(rows[-1]["forward_speed"], 1.0)
            self.assertAlmostEqual(rows[-1]["lateral_speed"], 0.0)
        self.assertGreater(expected[-1], 0.99)

    def test_forward_tracks_the_current_heading_through_a_turn(self):
        rows, _ = trajectory(WalkForward, 1, heading=2.8, forward=1, yaw_rate=0.75, duration=5)
        np.testing.assert_allclose([r["forward_speed"] for r in rows], 1.0, atol=1e-11)
        np.testing.assert_allclose([r["lateral_speed"] for r in rows], 0.0, atol=1e-11)

    def test_walking_discriminates_stalling_wrong_direction_and_circling(self):
        def final(**kwargs):
            return trajectory(WalkForward, 1, **kwargs)[1][-1]
        self.assertLess(final(), 0.25)
        self.assertLess(final(forward=-1), final())
        self.assertLess(final(lateral=1), final())
        self.assertLess(final(forward=1, lateral=0.6), 0.65)
        self.assertLess(final(forward=1, yaw_rate=1.5), 0.8)
        self.assertLess(final(forward=1, height=0.25, up=0.0), 0.12)
        self.assertGreater(final(forward=0.6), final(forward=0.3))

    def test_rotation_sign_wraparound_and_incomplete_turns(self):
        for sign in (-1, 1):
            rows, rewards = trajectory(Rotate, sign, heading=3.05, yaw_rate=sign, duration=8)
            summary = rollout_metrics("Rotate", sign, (2, -3), DT, rows, rewards)
            self.assertAlmostEqual(summary["yaw_rad_s"], sign)
            self.assertEqual(summary["completed_commanded_turns"], 1)
            self.assertEqual(summary["mean_drift_per_completed_turn_m"], 0)
            self.assertGreater(min(rewards[-50:]), 0.99)
            self.assertLess(trajectory(Rotate, sign, yaw_rate=-sign)[1][-1], 0.20)
            wrong = rollout_metrics("Rotate", -sign, (2, -3), DT, rows, rewards)
            self.assertEqual(wrong["completed_commanded_turns"], 0)
            self.assertIsNone(wrong["mean_drift_per_completed_turn_m"])
            stopped = rollout_metrics("Rotate", 0, (2, -3), DT, rows, rewards)
            self.assertEqual(stopped["completed_commanded_turns"], 0)
            self.assertEqual(stopped["signed_revolutions"], summary["signed_revolutions"])

    def test_returning_to_start_after_a_large_orbit(self):
        rows, rewards = trajectory(Rotate, 1, forward=1, yaw_rate=1, duration=7)
        summary = rollout_metrics("Rotate", 1, (2, -3), DT, rows, rewards)
        self.assertGreater(summary["max_pivot_drift_m"], 1.95)
        self.assertLess(summary["mean_drift_per_completed_turn_m"], 0.001)
        self.assertLess(rewards[round(math.pi / DT)], 0.25)
        self.assertGreater(trajectory(Rotate, 1, forward=0.08, yaw_rate=1)[1][-1], 0.99)

    def test_turn_drift_measures_displacement_at_the_crossing(self):
        rows, rewards = trajectory(Rotate, -1, yaw_rate=-1, duration=13)
        for i, row in enumerate(rows, start=1):
            row["com_x"] += 0.1 * DT * i
            row["pivot_drift"] = 0.1 * DT * i
        summary = rollout_metrics("Rotate", -1, (2, -3), DT, rows, rewards)
        self.assertEqual(summary["completed_commanded_turns"], 2)
        self.assertAlmostEqual(summary["mean_drift_per_completed_turn_m"], 0.1 * math.tau, places=4)

    def test_loss_and_reacquisition_of_heading(self):
        vertical = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.assertIsNone(pelvis_heading(vertical))
        pose = LocomotionPose(np.zeros(2), 0.0, 1.3, 1.0)
        task = Rotate()
        task.set_task_info({"get_locomotion_pose": lambda: pose, "step_seconds": DT})
        task.reset(seed=1)
        for heading in (None, math.pi):
            pose = pose._replace(heading=heading)
            reward, row = task.get_reward(None, None, None)
            self.assertFalse(row["heading_valid"])
            self.assertEqual(row["yaw_delta"], 0.0)
            self.assertAlmostEqual(reward, 0.15)
        task.reset(seed=1)
        self.assertTrue(np.all(task.motion_observation() == 0))


class HumanoidTests(unittest.TestCase):
    def test_signed_rotate_move_reaches_policy_and_reward(self):
        from main import build_domain
        exp = json.loads((ROOT / "configs/experiments/HumanoidRotateMove.json").read_text())
        settings = dict(env="Humanoid-v4", **exp["overrides_alg"])
        params = settings["env_wrappers"][-1]["wrapper_params"]["task_params"]
        params.update(min_command=-1.5, max_command=1.5)
        with build_domain(settings, exp["env_params"]) as env:
            action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            for override in (None, -1.5, 0.0, 0.25, 1.5):
                options = {} if override is None else {"command": override}
                obs, _ = env.reset(seed=42, options=options)
                command = obs["desired_goal"].item()
                if override is not None:
                    self.assertEqual(command, override)
                obs, reward, _, _, info = env.step(action)
                self.assertEqual(obs["desired_goal"].item(), command)
                self.assertEqual(info["reward_info"]["desired_velocity"], command)
                self.assertTrue(np.isfinite(reward))

    def test_move_rotation_axis_sign_and_command_tolerance(self):
        from main import build_domain
        exp = json.loads((ROOT / "configs/experiments/HumanoidRotateMove.json").read_text())
        settings = dict(env="Humanoid-v4", **exp["overrides_alg"])
        with build_domain(settings, exp["env_params"]) as env:
            obs, _ = env.reset(seed=55)
            state = obs["observation"].copy()
            state[2] = 1.35
            for command in (-1.5, -0.5, 0.5, 1.5):
                env.set_goal(command)
                state[24:30] = 0
                for axis, speed, expected in (
                    (29, command, 1.001), (29, -command, 0.001), (29, 0, 0.001),
                    (29, command / 4, 0.501), (26, command, 0.001),
                ):
                    state[axis] = speed
                    reward, info = env._task.get_reward(state, None, None)
                    self.assertAlmostEqual(reward, expected)
                    self.assertEqual(info["achieved_velocity"], state[29])
                    self.assertEqual(info["desired_velocity"], command)
                    state[axis] = 0

    def test_move_rotation_passive_episode(self):
        from domains.Maze import Move
        from main import build_domain
        exp = json.loads((ROOT / "configs/experiments/HumanoidRotateMove.json").read_text())
        settings = dict(env="Humanoid-v4", **exp["overrides_alg"])
        with build_domain(settings, exp["env_params"]) as env:
            obs, start = env.reset(seed=42)
            command = obs["desired_goal"].item()
            params = settings["env_wrappers"][-1]["wrapper_params"]["task_params"]
            self.assertTrue(params["min_command"] <= command <= params["max_command"])
            reference = Move(direction="ZR", metric="L2", healthy_z_range=(1.0, 2.0),
                             desired_velocity_minimum=command, desired_velocity_maximum=command,
                             adaptive_margin_minimum=1e-5)
            reference.set_task_info(env.get_wrapper_attr("get_task_info")())
            action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
            rows, rewards = [], []
            for step in range(1, 401):
                obs, reward, terminated, truncated, info = env.step(action)
                state, terms = obs["observation"], info["reward_info"]
                np.testing.assert_array_equal(state[24:30], env.unwrapped.data.qvel[:6])
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(obs["desired_goal"].item(), command)
                self.assertEqual(terms["achieved_velocity"], state[29])
                expected, _ = reference.get_reward(state, action, None)
                self.assertAlmostEqual(reward, expected)
                self.assertFalse(terminated)
                self.assertEqual(truncated, step == 400)
                rows.append(terms)
                rewards.append(reward)
            self.assertTrue(any(r["healthy_bonus"] == 0.0 for r in rows))
            summary = rollout_metrics("RotateMove", command, start["start_com_xy"], env.unwrapped.dt, rows, rewards)
            root_z = np.array([r["achieved_velocity"] for r in rows])
            self.assertEqual(summary["root_z_rad_s"], round(root_z.mean(), 4))
            self.assertEqual(summary["root_z_mae_rad_s"], round(np.abs(root_z - command).mean(), 4))

    def test_launcher_heading_command_and_true_com(self):
        from main import build_domain
        for name in ("WalkForward", "Rotate"):
            exp = json.loads((ROOT / "configs/experiments" / f"Humanoid{name}.json").read_text())
            alg = json.loads((ROOT / "configs/algs/LocomotionSAC.json").read_text())
            with build_domain(dict(alg, **exp["overrides_alg"]), exp["env_params"]) as env:
                self.assertEqual(env.unwrapped.action_space.shape, (17,))
                for deg in (0, 45, 90, 180, 270):
                    yaw = math.radians(deg)
                    cmd = 0.75 if name == "WalkForward" else -1.25
                    obs, info = env.reset(seed=42, options={"heading_radians": yaw, "command": cmd})
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertEqual(obs["desired_goal"].item(), cmd)
                    self.assertAlmostEqual(math.remainder(info["start_heading"] - yaw, math.tau), 0, places=8)
                    sim = env.unwrapped
                    qpos = sim.data.qpos.copy()
                    qpos[:2] += sim.dt * np.array([math.cos(yaw), math.sin(yaw)])
                    sim.set_state(qpos, sim.data.qvel.copy())
                    _, row = env._task.get_reward(None, None, None)
                    self.assertAlmostEqual(row["forward_speed"], 1.0)
                    self.assertAlmostEqual(row["lateral_speed"], 0.0)
                initial, initial_info = env.reset(seed=7)
                again, again_info = env.reset(seed=7)
                for key in initial:
                    np.testing.assert_array_equal(initial[key], again[key])
                self.assertEqual(initial_info["start_heading"], again_info["start_heading"])
                samples = [env.reset()[0]["desired_goal"].item() for _ in range(30)]
                params = exp["overrides_alg"]["env_wrappers"][-1]["wrapper_params"]["task_params"]
                self.assertTrue(all(params["min_command"] <= value <= params["max_command"] for value in samples))
                self.assertGreater(len(set(samples)), 1)
                self.assertEqual(min(samples) < 0, name == "Rotate")
                self.assertGreater(max(samples), 0)
                for _ in range(8):
                    obs, reward, terminated, truncated, info = env.step(np.zeros(17, dtype=np.float32))
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertTrue(0 <= reward <= 1 and not terminated and not truncated)
                    self.assertEqual(obs["desired_goal"].item(), info["reward_info"]["desired_command"])


if __name__ == "__main__":
    unittest.main()
