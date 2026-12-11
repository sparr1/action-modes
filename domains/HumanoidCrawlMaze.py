"""Goal-conditioned Humanoid crawl maze. Install with pip install 'gymnasium[mujoco]>=1,<2'.

Place this module on your Python path, then use
gymnasium.make("humanoid_crawl_maze:HumanoidCrawlMaze-v0").
Coordinates are (row, column), starting at the upper left. Columns run along
+x and rows along -y. Start and goal are free cells, separate from terrain.
"""
from collections import deque
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.utils import EzPickle

DEFAULT_MAP = (
    "#########",
    "#..OO...#",
    "#..OO...#",
    "#########",
)
ENV_ID = "HumanoidCrawlMaze-v0"


class HumanoidCrawlMaze(MujocoEnv, EzPickle):
    """Standard torque-controlled humanoid. Falls and prone poses are valid states.

    observation = qpos[2:] followed by qvel. achieved_goal and desired_goal
    are world-frame xy coordinates of the root and target. Sparse reward is
    -1 outside the success radius and 0 inside. Success ends the episode.
    The registered TimeLimit counts control steps (five physics steps each).
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 67}

    def __init__(self, maze=DEFAULT_MAP, start=(1, 1), goal=(1, 7),
                 cell_size=2.0, clearance=0.975, success_radius=0.5,
                 render_mode=None, **kwargs):
        EzPickle.__init__(self, maze, start, goal, cell_size, clearance,
                          success_radius, render_mode, **kwargs)
        self.maze = tuple(maze)
        self.start, self.goal = tuple(start), tuple(goal)
        self.cell_size = float(cell_size)
        self.clearance = float(clearance)
        self.success_radius = float(success_radius)
        self._validate()
        self.target = self._xy(self.goal)

        source = files("gymnasium.envs.mujoco").joinpath("assets", "humanoid.xml")
        tree = ET.fromstring(source.read_bytes())
        world = tree.find("worldbody")
        for r, row in enumerate(self.maze):
            for c, tile in enumerate(row):
                if tile == ".":
                    continue
                x, y = self._xy((r, c))
                bottom = self.clearance if tile == "O" else 0.0
                top = 2.5
                half = self.cell_size / 2
                ET.SubElement(world, "geom", name=f"tile_{r}_{c}", type="box",
                              size=f"{half} {half} {(top-bottom)/2}", condim="3",
                              pos=f"{x} {y} {(top+bottom)/2}",
                              rgba="0.3 0.65 0.85 0.32" if tile == "O" else "0.42 0.44 0.46 1",
                              contype="1", conaffinity="1")
        x, y = self.target
        ET.SubElement(world, "site", name="maze_goal", type="cylinder",
                      pos=f"{x} {y} 0.009", size=f"{self.success_radius} 0.008",
                      rgba="0.1 0.85 0.25 0.8")
        xy = gym.spaces.Box(-np.inf, np.inf, (2,), np.float64)
        # Stock humanoid has 24 qpos and 23 qvel, including the floating root.
        space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-np.inf, np.inf, (45,), np.float64),
            "achieved_goal": xy, "desired_goal": xy,
        })
        center = self._xy(((len(self.maze)-1)/2, (len(self.maze[0])-1)/2))
        kwargs.setdefault("default_camera_config", {
            "lookat": np.array([*center, 0.4]), "elevation": -70.0,
            "azimuth": 90.0, "distance": self.cell_size * max(len(self.maze), len(self.maze[0])) * 1.15,
        })
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "maze.xml"
            ET.ElementTree(tree).write(path)
            super().__init__(str(path), 5, observation_space=space,
                             render_mode=render_mode, **kwargs)

    def _xy(self, cell):
        r, c = cell
        return self.cell_size * np.array([c-self.start[1], self.start[0]-r], dtype=float)

    def _validate(self):
        grid = self.maze
        if len(grid) < 3 or len(grid[0]) < 3 or any(len(row) != len(grid[0]) for row in grid):
            raise ValueError("maze must be a rectangular grid with an interior")
        for r, row in enumerate(grid):
            for c, t in enumerate(row):
                if t not in "#.O" or (r in (0, len(grid)-1) or c in (0, len(row)-1)) and t != "#":
                    raise ValueError("use # (wall), . (free), O (overhang), with a closed # perimeter")
        if not (np.isfinite(self.cell_size) and self.cell_size >= 1.5
                and 0.4 <= self.clearance <= 1.2
                and 0 < self.success_radius < self.cell_size / 2):
            raise ValueError("require cell_size >= 1.5, clearance in [0.4, 1.2], and radius < half a cell")
        for r, c in (self.start, self.goal):
            if not (0 < r < len(grid)-1 and 0 < c < len(grid[0])-1 and grid[r][c] == "."):
                raise ValueError("start and goal must be interior free cells")

        def reachable(allowed):
            seen = {self.start}
            queue = deque(seen)
            while queue:
                r, c = queue.popleft()
                for cell in ((r+1,c), (r-1,c), (r,c+1), (r,c-1)):
                    if cell not in seen and grid[cell[0]][cell[1]] in allowed:
                        seen.add(cell)
                        queue.append(cell)
            return self.goal in seen

        if not reachable(".O") or reachable("."):
            raise ValueError("goal must be reachable and every route must use an overhang")

    def _get_obs(self):
        return {"observation": np.concatenate((self.data.qpos[2:], self.data.qvel)),
                "achieved_goal": self.data.qpos[:2].copy(),
                "desired_goal": self.target.copy()}

    def reset_model(self):
        qpos = self.init_qpos.copy()
        qpos[7:] += self.np_random.uniform(-0.01, 0.01, qpos.size - 7)
        qvel = self.init_qvel + self.np_random.uniform(-0.01, 0.01, self.model.nv)
        self.set_state(qpos, qvel)
        return self._get_obs()

    def _get_reset_info(self):
        return {"is_success": False}

    def compute_reward(self, achieved_goal, desired_goal, info):
        distance = np.linalg.norm(np.asarray(achieved_goal) - desired_goal, axis=-1)
        return -(distance > self.success_radius).astype(np.float32)

    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        obs = self._get_obs()
        reward = float(self.compute_reward(obs["achieved_goal"], self.target, {}))
        success = reward == 0
        if self.render_mode == "human":
            self.render()
        return obs, reward, success, False, {"is_success": success}


if ENV_ID not in gym.registry:
    gym.register(ENV_ID, entry_point=HumanoidCrawlMaze, max_episode_steps=2000)
