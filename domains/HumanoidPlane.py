import gymnasium as gym
import numpy as np
import random, math
import mujoco

class HumanoidPlane(gym.Wrapper):
    def __init__(self, env, random_resets = True, reset_map=[[1]*5]*5, map_scale = 4, position_noise_range = 0.25):
        super().__init__(env)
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
    

    #TODO move relative velocity calculations here?
    def get_task_info(self, incl_xy = True):
        offset = 2 if incl_xy else 0
        sim = self.base_env
        return {"position_coords":(0,3),
                "velocity_coords": (22+offset, 28+offset),
                "dir_coords": (1+offset, 5+offset),
                "get_crawl_state": self._CrawlState(sim)
        }    
    
    class _CrawlState:
        def __init__(self, sim):
            self.sim = sim
            model = sim.model
            self.torso = model.body("torso").id
            self.floor = model.geom("floor").id

            # Keep only collision geometry in the humanoid's subtree.
            bodies = {self.torso}
            for body in range(self.torso + 1, model.nbody):
                if model.body_parentid[body] in bodies:
                    bodies.add(body)
            self.ids = np.flatnonzero(
                np.isin(model.geom_bodyid, list(bodies))
                & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
            )
            types = model.geom_type[self.ids]
            sphere = mujoco.mjtGeom.mjGEOM_SPHERE
            capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
            if not np.all((types == sphere) | (types == capsule)):
                raise ValueError("Expected stock humanoid sphere/capsule collision geometry")
            self.radii = model.geom_size[self.ids, 0].copy()
            self.half_lengths = np.where(types == capsule, model.geom_size[self.ids, 1], 0.0)
            self.trunk = [model.geom(name).id for name in ("torso1", "butt")]
            self.hands = [model.geom(side + "_hand").id for side in ("left", "right")]
            self.shins = [model.geom(side + "_shin1").id for side in ("left", "right")]
            self.knees = [model.joint(side + "_knee").id for side in ("left", "right")]
            self.trunk_indices = np.searchsorted(self.ids, self.trunk)
            # A private kinematics workspace avoids changing the running simulator.
            self.kin = mujoco.MjData(model)

        def __call__(self):
            """Read the current qpos/qvel. Heights are metres above the flat floor."""
            model, data, k = self.sim.model, self.sim.data, self.kin
            k.qpos[:] = data.qpos
            k.qvel[:] = data.qvel
            mujoco.mj_kinematics(model, k)
            mujoco.mj_comPos(model, k)
            mujoco.mj_comVel(model, k)
            mujoco.mj_subtreeVel(model, k)

            floor_z = k.geom_xpos[self.floor, 2]
            center_z = k.geom_xpos[self.ids, 2] - floor_z
            # For a capsule, the vertical half-extent is radius + L * |axis_z|.
            extent = self.radii + self.half_lengths * np.abs(k.geom_xmat[self.ids, 8])
            bottom = center_z - extent
            state = {
                "top_height": float(np.max(center_z + extent)),
                "trunk_clearance": float(np.min(bottom[self.trunk_indices])),
                "com_velocity_xy": k.subtree_linvel[self.torso, :2].copy(),
            }
            for side, hand, shin, knee in zip(("left", "right"), self.hands, self.shins, self.knees):
                state[side + "_hand_clearance"] = float(
                    k.geom_xpos[hand, 2] - model.geom_size[hand, 0] - floor_z
                )
                # Select the spherical end nearest the knee hinge, even when the
                # ankle is lower in world z. The hinge itself has no contact surface.
                axis = k.geom_xmat[shin].reshape(3, 3)[:, 2]
                center = k.geom_xpos[shin]
                sign = 1 if np.dot(k.xanchor[knee] - center, axis) >= 0 else -1
                knee_end_z = center[2] + sign * model.geom_size[shin, 1] * axis[2]
                state[side + "_knee_clearance"] = float(knee_end_z - model.geom_size[shin, 0] - floor_z)
            return state
