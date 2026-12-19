"""Task-conditioned blocks within a single Gymnasium episode."""
import numpy as np
import gymnasium as gym
from stable_baselines3.common.buffers import DictReplayBuffer

from modes.tasks import make_task


def block_horizon(lengths):
    if not isinstance(lengths, (list, tuple)) or not lengths or any(
        type(n) is not int or n < 1 for n in lengths
    ):
        raise ValueError("blocks.lengths must be a nonempty list of positive integers")
    return sum(lengths)


class TaskBlocks(gym.Wrapper):
    """An action earns the active task's reward before the next task is drawn."""

    def __init__(self, env, lengths, modes, start_modes=None):
        super().__init__(env)
        block_horizon(lengths)
        self.lengths = tuple(lengths)
        if not isinstance(modes, list) or not modes:
            raise ValueError("blocks.modes must contain at least one named task")
        self.names = tuple(mode["name"] for mode in modes)
        if any(not isinstance(name, str) or not name for name in self.names) or len(set(self.names)) != len(self.names):
            raise ValueError("Each block mode needs a distinct nonempty name")

        self.starts = self._choices(start_modes)
        self.successors = [self._choices(mode.get("next")) for mode in modes]
        self.tasks = [make_task(mode) for mode in modes]
        task_info = None
        for task in self.tasks:
            if hasattr(task, "set_task_info"):
                if task_info is None:
                    task_info = env.get_wrapper_attr("get_task_info")()
                task.set_task_info(task_info)

        self.goal_sizes = [task.get_goal_length() if mode.get("include_goal", False) else 0
                           for task, mode in zip(self.tasks, modes)]
        self.goal_size = max(self.goal_sizes)
        self.codes = np.eye(len(modes), dtype=np.float32)
        self.dict_state = isinstance(env.observation_space, gym.spaces.Dict)
        spaces = dict(env.observation_space.spaces) if self.dict_state else {"observation": env.observation_space}
        if "task" in spaces or (self.goal_size and "task_goal" in spaces):
            raise ValueError("The base observation already contains a block conditioning key")
        spaces["task"] = gym.spaces.Box(0.0, 1.0, (len(modes),), dtype=np.float32)
        if self.goal_size:
            spaces["task_goal"] = gym.spaces.Box(-np.inf, np.inf, (self.goal_size,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)
        self._next_reset_seed = None

    def seed_next_reset(self, seed):
        """Seed a new launcher trial even if its algorithm calls reset without a seed."""
        self._next_reset_seed = seed

    def _choices(self, names):
        if names is None:
            return tuple(range(len(self.names)))
        if not isinstance(names, list) or not names or any(name not in self.names for name in names):
            raise ValueError(f"Allowed modes must form a nonempty list drawn from {self.names}")
        if len(set(names)) != len(names):
            raise ValueError("A list of allowed modes contains a duplicate name")
        return tuple(self.names.index(name) for name in names)

    def _enter(self, choices):
        self.active = int(self.np_random.choice(choices))
        task = self.tasks[self.active]
        task.reset(seed=int(self.np_random.integers(2**31)))
        self.remaining = self.lengths[self.block_index]
        if self.goal_size:
            self.goal = np.zeros(self.goal_size, dtype=np.float32)
            size = self.goal_sizes[self.active]
            if size:
                goal = np.asarray(task.get_goal(), dtype=np.float32).reshape(-1)
                if goal.size != size:
                    raise ValueError(f"{self.names[self.active]} declared {size} goal values and supplied {goal.size}")
                self.goal[:size] = goal

    def _observe(self, state):
        obs = dict(state) if self.dict_state else {"observation": state}
        obs["task"] = self.codes[self.active].copy()
        if self.goal_size:
            obs["task_goal"] = self.goal.copy()
        return obs

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self._next_reset_seed
        self._next_reset_seed = None
        state, info = self.env.reset(seed=seed, options=options)
        self.block_index = 0
        self._enter(self.starts)
        return self._observe(state), dict(info, task=self.names[self.active], block_index=0)

    def step(self, action):
        state, base_reward, terminated, truncated, info = self.env.step(action)
        mode = self.active
        name = self.names[mode]
        task = self.tasks[mode]
        contact = getattr(self.unwrapped, "contact_forces", None)
        reward, terms = task.get_reward(state, action, contact)
        terminated = bool(terminated or task.get_termination(state))
        index = self.block_index
        self.remaining -= 1
        if self.remaining == 0:
            if index + 1 == len(self.lengths):
                truncated = True
            elif not (terminated or truncated):
                self.block_index += 1
                self._enter(self.successors[mode])

        next_name = self.names[self.active]
        terms = dict(terms, task=name, block_index=index, next_task=next_name)
        terms[f"{name} reward"] = float(reward)
        info = dict(info, old_reward=base_reward, reward_info=terms, task=name,
                    next_task=next_name, block_index=index)
        return self._observe(state), float(reward), terminated, truncated, info


class BlockReplayBuffer(DictReplayBuffer):
    """Bootstrap a skill at the real successor state under its outgoing command."""

    def add(self, obs, next_obs, action, reward, done, infos):
        successor = dict(next_obs, task=obs["task"])
        if "task_goal" in obs:
            successor["task_goal"] = obs["task_goal"]
        super().add(obs, successor, action, reward, done, infos)
