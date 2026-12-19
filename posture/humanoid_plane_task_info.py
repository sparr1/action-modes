"""Humanoid posture measurements and rewards on a horizontal floor.

In HumanoidPlane.get_task_info(self, incl_xy=True), return
humanoid_plane_task_info(self, incl_xy) after importing the function below.
The task can cache the returned dictionary when it binds to the environment.
"""

from __future__ import annotations
import math
from typing import NamedTuple
import numpy as np


class LocomotionPose(NamedTuple):
    com_xy: np.ndarray
    heading: float | None
    torso_height: float
    torso_up: float


def pelvis_heading(xmat):
    """World yaw of pelvic +x. A nearly vertical forward axis has no useful heading."""
    x, y = np.asarray(xmat).reshape(3, 3)[:2, 0]
    return math.atan2(y, x) if math.hypot(x, y) >= 0.25 else None


def humanoid_plane_task_info(wrapper, incl_xy=True):
    offset = 2 if incl_xy else 0
    sim = wrapper.unwrapped
    reader = _CrawlState(sim)
    return {
        # Preserve the legacy key. Only the xy-inclusive layout has full xyz here.
        "position_coords": (0, 3),
        "velocity_coords": (22 + offset, 28 + offset),
        "dir_coords": (1 + offset, 5 + offset),
        "root_z_index": offset,
        "get_crawl_state": reader,
        "get_locomotion_pose": reader.locomotion_pose,
        "step_seconds": sim.dt,
    }


class _CrawlState:
    def __init__(self, sim):
        import mujoco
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
        self.feet = [model.geom(side + "_foot").id for side in ("left", "right")]
        self.foot_indices = np.searchsorted(self.ids, self.feet)
        # A private kinematics workspace avoids changing the running simulator.
        self.kin = mujoco.MjData(model)

    def _positions(self):
        import mujoco
        model, k = self.sim.model, self.kin
        k.qpos[:] = self.sim.data.qpos
        mujoco.mj_kinematics(model, k)
        mujoco.mj_comPos(model, k)
        return k

    def locomotion_pose(self):
        k = self._positions()
        return LocomotionPose(
            k.subtree_com[self.torso, :2].copy(), pelvis_heading(k.body("pelvis").xmat),
            float(k.xpos[self.torso, 2] - k.geom_xpos[self.floor, 2]), float(k.xmat[self.torso, 8]),
        )

    def __call__(self):
        """Read the current qpos/qvel. Heights are metres above the flat floor."""
        import mujoco
        model, k = self.sim.model, self._positions()
        k.qvel[:] = self.sim.data.qvel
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
            "torso_height": float(k.xpos[self.torso, 2] - floor_z),
            "torso_up": float(k.xmat[self.torso, 8]),
            "foot_floor_gap": float(np.min(bottom[self.foot_indices])),
            "com_speed": float(np.linalg.norm(k.subtree_linvel[self.torso])),
            "torso_spin": float(np.linalg.norm(k.qvel[3:6])),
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


def below_score(value, target, width):
    excess = max(0.0, value - target) / width
    return 1.0 / (1.0 + excess * excess)


def crawl_posture_score(s, top_height=0.90, trunk_height=0.15, limb_height=0.05,
                       ceiling_width=0.25, limb_width=0.15):
    """The original CrawlPosture score, shared by the subtask and the trainer."""
    ceiling = below_score(s["top_height"], top_height, ceiling_width)
    fraction = min(1.0, max(0.0, s["trunk_clearance"] / trunk_height))
    trunk = fraction * fraction * (3.0 - 2.0 * fraction)
    hand = below_score(min(s["left_hand_clearance"], s["right_hand_clearance"]),
                       limb_height, limb_width)
    knee = below_score(min(s["left_knee_clearance"], s["right_knee_clearance"]),
                       limb_height, limb_width)
    posture = ceiling * trunk * (0.4 + 0.6 * hand * knee)
    info = {key: value for key, value in s.items() if key.endswith("_clearance")}
    info.update(top_height=s["top_height"], ceiling_score=ceiling, trunk_score=trunk,
                hand_score=hand, knee_score=knee, posture=posture)
    return posture, info


def stand_posture_score(s, target_height=1.27):
    """Dense [0, 1] standing score. Heights are in m and speeds in m/s or rad/s."""
    if not math.isfinite(target_height) or target_height <= 0:
        raise ValueError("target_height must be finite and positive")
    height = max(0.0, min(1.0, s["torso_height"] / target_height))
    upright = max(0.0, min(1.0, 0.5 * (1.0 + s["torso_up"]))) ** 2
    grounded = below_score(s["foot_floor_gap"], 0.03, 0.08)
    steady = 1.0 / (1.0 + (s["com_speed"] / 0.55) ** 2 + (s["torso_spin"] / 1.5) ** 2)
    # Partial credit for rising even while the torso is tilted or moving quickly.
    posture = height * (0.3 + 0.7 * upright) * (0.65 + 0.35 * grounded) * (0.65 + 0.35 * steady)
    info = {key: s[key] for key in
            ("torso_height", "torso_up", "foot_floor_gap", "com_speed", "torso_spin")}
    info.update(height_score=height, upright_score=upright, foot_score=grounded,
                steadiness_score=steady, posture=posture)
    return posture, info
