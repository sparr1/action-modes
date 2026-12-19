"""Task-conditioned StandP/CrawlP on one continuously simulated Humanoid-v4 plane."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

if (Path(__file__).resolve().parent / "domains" / "humanoid_plane_task_info.py").is_file():
    from domains.humanoid_plane_task_info import (
        humanoid_plane_task_info, crawl_posture_score, stand_posture_score,
    )
elif __package__:
    from .humanoid_plane_task_info import humanoid_plane_task_info, crawl_posture_score, stand_posture_score
else:
    from humanoid_plane_task_info import humanoid_plane_task_info, crawl_posture_score, stand_posture_score


NAMES = ("StandP", "CrawlP")
SCORES = (stand_posture_score, crawl_posture_score)
TASK_CODES = np.eye(2, dtype=np.float32)


class Postures(gym.Wrapper):
    """Only an episode boundary resets the humanoid. The task at obs[t] earns r[t]."""

    def __init__(self, phase, block=200, blocks=None, render_mode=None):
        if phase not in ("stand", "joint") or block < 1:
            raise ValueError("Choose stand or joint and a positive block length")
        self.blocks = (1 if phase == "stand" else 5) if blocks is None else blocks
        if self.blocks < 1:
            raise ValueError("An episode must contain at least one block")
        super().__init__(gym.make(
            "Humanoid-v4", exclude_current_positions_from_observation=False,
            terminate_when_unhealthy=False, render_mode=render_mode,
            max_episode_steps=block * self.blocks,
        ))
        self.phase, self.block = phase, block
        self.observation_space = gym.spaces.Dict({
            "observation": self.env.observation_space,
            "task": gym.spaces.Box(0.0, 1.0, (2,), dtype=np.float32),
        })
        self.read_state = humanoid_plane_task_info(self)["get_crawl_state"]

    def _choose(self, index):
        if self.schedule is not None:
            return self.schedule[index]
        return 0 if self.phase == "stand" else int(self.np_random.integers(2))

    def _obs(self, state):
        return {"observation": state, "task": TASK_CODES[self.active].copy()}

    def reset(self, *, seed=None, options=None):
        state, info = self.env.reset(seed=seed)
        options = options or {}
        self.schedule = options.get("schedule")
        if self.schedule is not None and (len(self.schedule) != self.blocks or
                                         any(mode not in (0, 1) for mode in self.schedule)):
            raise ValueError("The schedule needs one valid mode per block")
        start = options.get("start")
        if start is None:
            start = "fallen" if self.phase == "stand" and self.np_random.random() < 0.25 else "upright"
        sim = self.unwrapped
        if start == "fallen":
            # Advance only the physics; the episode clock starts after the fall.
            zero = np.zeros(self.action_space.shape)
            for _ in range(150):
                sim.do_simulation(zero, sim.frame_skip)
            state = sim._get_obs()
        elif start != "upright":
            raise ValueError(f"Unknown starting condition {start!r}")
        self.steps = 0
        self.active = self._choose(0)
        return self._obs(state), dict(info, start=start, task=NAMES[self.active])

    def step(self, action):
        old = self.active
        state, _, terminated, truncated, info = self.env.step(action)
        reward, terms = SCORES[old](self.read_state())
        self.steps += 1
        if self.steps % self.block == 0 and not (terminated or truncated):
            self.active = self._choose(self.steps // self.block)
        info.update(task=NAMES[old], next_task=NAMES[self.active], reward_info=terms)
        return self._obs(state), float(reward), terminated, truncated, info


class PostureReplay(DictReplayBuffer):
    """Evaluate each skill's Bellman target at the new physical state with its own task."""

    def add(self, obs, next_obs, action, reward, done, infos):
        super().add(obs, dict(next_obs, task=obs["task"]), action, reward, done, infos)


class PostureFeatures(BaseFeaturesExtractor):
    """Compress large force channels inside the policy. Replay stays in native units."""

    def __init__(self, observation_space):
        size = observation_space["observation"].shape[0] + observation_space["task"].shape[0]
        if "task_goal" in observation_space.spaces:
            size += observation_space["task_goal"].shape[0]
        super().__init__(observation_space, size)

    def forward(self, observations):
        features = [torch.asinh(observations["observation"]), observations["task"]]
        if "task_goal" in observations:
            features.append(observations["task_goal"])
        return torch.cat(features, dim=1)
