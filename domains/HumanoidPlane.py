import gymnasium as gym
import numpy as np
import random, math
from posture.humanoid_plane_task_info import humanoid_plane_task_info

class HumanoidPlane(gym.Wrapper):
    def __init__(self, env, random_resets = True, reset_map=[[1]*5]*5, map_scale = 4, position_noise_range = 0.25,
                 fallen_start_probability=0.0):
        super().__init__(env)
        if not 0 <= fallen_start_probability <= 1:
            raise ValueError("fallen_start_probability must lie in [0, 1]")
        self.fallen_start_probability = fallen_start_probability
        self.base_env = self.env.unwrapped
        self.random_resets = random_resets #boolean for macro-level randomness on the map level
        self.set_reset_locations(reset_map)
        self._map_scaling = map_scale
        self._map_length = len(reset_map)
        self._map_width = len(reset_map[0]) #rectangular reset map assumption
        self.x_map_center = self._map_width / 2 * self._map_scaling
        self.y_map_center = self._map_length / 2 * self._map_scaling
        self.position_noise_range = position_noise_range
        self.base_env.reset_model = self.reset_model #monkey patch the reset function to include randomly initialized position


    def reset_model(self):
        noise_low = -self.base_env._reset_noise_scale
        noise_high = self.base_env._reset_noise_scale

        qpos = self.base_env.init_qpos + self.base_env.np_random.uniform(
            low=noise_low, high=noise_high, size=self.base_env.model.nq
        )
        qvel = (
            self.base_env.init_qvel
            + self.base_env._reset_noise_scale * self.base_env.np_random.standard_normal(self.base_env.model.nv)
        )

        # print("old qpos", qpos, qpos.shape)
        # print("old qvel", qvel, qvel.shape)
        if self.random_resets:
            reset_rowcol = self.generate_reset_pos()
            # print("reset_rowcol", reset_rowcol)
            reset_coord = self.cell_rowcol_to_xy(reset_rowcol)
            # print("reset_coord", reset_coord)
            self.reset_pos = self.add_xy_position_noise(reset_coord)
            # print("self.reset_pos", self.reset_pos)
            re_init_pos = qpos.copy()
            re_init_pos[:2] = self.reset_pos
            # print("re_init_pos", re_init_pos)
            qpos = re_init_pos

        self.env.unwrapped.set_state(qpos, qvel)
        observation = self.env.unwrapped._get_obs()

        return observation


    
    def cell_rowcol_to_xy(self, rowcol_pos: tuple) -> np.ndarray:
        # print("x center", self.x_map_center)
        # print("y center", self.y_map_center)
        x = (float(rowcol_pos[1]) + 0.5) * self._map_scaling - self.x_map_center
        y = self.y_map_center - (float(rowcol_pos[0]) + 0.5) * self._map_scaling

        return np.array([x, y])
    
    def cell_xy_to_rowcol(self, xy_pos: np.ndarray) -> np.ndarray:
        i = (self.y_map_center - xy_pos[1].item()) // self._map_scaling
        j = (xy_pos[0].item() + self.x_map_center) // self._map_scaling
        return (i, j)

    def set_reset_locations(self, reset_map):
        self.reset_map = reset_map
        self.reset_locations = [(i,j) for i in range(len(self.reset_map)) for j in range(len(self.reset_map[i])) if self.reset_map[i][j]]

    def generate_reset_pos(self):
        return random.choice(self.reset_locations)

    def add_xy_position_noise(self, xy_pos: np.ndarray) -> np.ndarray:
            noise_x = (
                self.np_random.uniform(
                    low=-self.position_noise_range, high=self.position_noise_range
                )
                * self._map_scaling
            )
            noise_y = (
                self.np_random.uniform(
                    low=-self.position_noise_range, high=self.position_noise_range
                )
                * self._map_scaling
            )
            xy_pos[0] += noise_x
            xy_pos[1] += noise_y

            return xy_pos
    

    def reset(self, *, seed=None, options=None):
        state, info = super().reset(seed=seed, options=options)
        if self.fallen_start_probability:
            fallen = self.np_random.random() < self.fallen_start_probability
            if fallen:
                # The passive fall precedes the episode and consumes no block steps.
                action = np.zeros(self.action_space.shape, dtype=self.action_space.dtype)
                for _ in range(150):
                    self.base_env.do_simulation(action, self.base_env.frame_skip)
                state = self.base_env._get_obs()
            info = dict(info, start="fallen" if fallen else "upright")
        return state, info

    def get_task_info(self, incl_xy=True):
        return humanoid_plane_task_info(self, incl_xy)
