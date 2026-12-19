"""Scalar-command Humanoid locomotion tasks. Distances are metres and angles are radians."""
import math

import numpy as np


def tracking_score(error, width):
    return 1.0 / (1.0 + (error / width) ** 2)


def body_xy(xy, heading):
    """Forward and left components of a world vector."""
    c, s = math.cos(heading), math.sin(heading)
    x, y = xy
    return c * x + s * y, -s * x + c * y


class _LocomotionTask:
    signed_command = False
    motion_size = 3

    def __init__(self, min_command=0.5, max_command=1.5, filter_seconds=0.25, target_height=1.20):
        self.min_command, self.max_command = float(min_command), float(max_command)
        self.filter_seconds, self.target_height = float(filter_seconds), float(target_height)
        if not all(math.isfinite(x) for x in (self.min_command, self.max_command)):
            raise ValueError("min_command and max_command must be finite")
        if self.max_command < self.min_command:
            raise ValueError("max_command must be at least min_command")
        if not self.signed_command and self.min_command <= 0:
            raise ValueError(f"{type(self).__name__} requires a positive min_command")
        if not all(math.isfinite(x) and x > 0 for x in (self.filter_seconds, self.target_height)):
            raise ValueError("filter_seconds and target_height must be finite and positive")
        self.command = self.min_command

    def set_task_info(self, info):
        self.read_pose = info["get_locomotion_pose"]
        self.dt = float(info["step_seconds"])
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("step_seconds must be a positive control interval")
        self.alpha = -math.expm1(-self.dt / self.filter_seconds)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.set_goal(rng.uniform(self.min_command, self.max_command))
        self.previous = self.read_pose()
        self.anchor = self.previous.com_xy.copy()
        self.filtered = np.zeros(3, dtype=np.float64)

    def get_goal_length(self):
        return 1

    def get_goal(self):
        return self.command

    def set_goal(self, command):
        value = float(np.asarray(command).item())
        if not self.min_command <= value <= self.max_command:
            raise ValueError(f"{type(self).__name__} requires command in "
                             f"[{self.min_command:g}, {self.max_command:g}] (received {value:g})")
        self.command = value

    def get_termination(self, observation):
        return False

    def motion_observation(self):
        return self.filtered.astype(np.float32)

    def measure_motion(self):
        """Advance the motion filter once per physical step and record the observed pose change."""
        pose = self.read_pose()
        before = self.previous
        valid = before.heading is not None and pose.heading is not None
        forward = lateral = delta_yaw = 0.0
        if valid:
            delta_yaw = math.remainder(pose.heading - before.heading, math.tau)
            midpoint = before.heading + 0.5 * delta_yaw
            forward, lateral = body_xy((pose.com_xy - before.com_xy) / self.dt, midpoint)
            rates = np.array([forward, lateral, delta_yaw / self.dt])
            self.filtered += self.alpha * (rates - self.filtered)
        else:
            # A fall can make planar yaw undefined. Reacquire it without paying for a fictitious turn.
            self.filtered.fill(0.0)
        self.previous = pose
        drift = float(np.linalg.norm(pose.com_xy - self.anchor))
        return {
            "desired_command": self.command, "forward_speed": float(forward),
            "lateral_speed": float(lateral), "yaw_delta": delta_yaw, "yaw_rate": delta_yaw / self.dt,
            "filtered_forward": float(self.filtered[0]), "filtered_lateral": float(self.filtered[1]),
            "filtered_yaw_rate": float(self.filtered[2]), "heading_valid": valid,
            "com_x": float(pose.com_xy[0]), "com_y": float(pose.com_xy[1]), "pivot_drift": drift,
            "torso_height": pose.torso_height, "torso_up": pose.torso_up,
        }

    def get_reward(self, observation, last_action, contact_forces):
        terms = self.measure_motion()
        height = float(np.clip(terms["torso_height"] / self.target_height, 0.0, 1.0))
        upright = float(np.clip(0.5 * (1.0 + terms["torso_up"]), 0.0, 1.0)) ** 2
        posture = height * (0.30 + 0.70 * upright)
        tracking, direction = self._motion_scores(terms["pivot_drift"])
        reward = posture * (0.15 + 0.85 * terms["heading_valid"] * tracking * direction)
        terms.update(posture=posture, tracking_score=tracking, direction_score=direction)
        return float(reward), terms


class WalkForward(_LocomotionTask):
    """Track positive pelvic-forward speed, allowing footfall sway and modest yaw corrections."""

    def _motion_scores(self, drift):
        forward, lateral, yaw_rate = self.filtered
        tracking = tracking_score(forward - self.command, max(0.12, 0.35 * self.command))
        straight = tracking_score(lateral, 0.35) * (0.65 + 0.35 * tracking_score(yaw_rate, 0.50))
        return float(tracking), float(straight)


class Rotate(_LocomotionTask):
    """Track signed yaw rate while keeping the whole-body COM inside a small pivot footprint."""

    signed_command = True
    motion_size = 5

    def __init__(self, pivot_radius=0.20, drift_width=0.30, *, min_command=-1.5, max_command=1.5, **kwargs):
        super().__init__(min_command=min_command, max_command=max_command, **kwargs)
        self.pivot_radius, self.drift_width = float(pivot_radius), float(drift_width)
        if not math.isfinite(self.pivot_radius) or self.pivot_radius < 0:
            raise ValueError("pivot_radius must be finite and nonnegative")
        if not math.isfinite(self.drift_width) or self.drift_width <= 0:
            raise ValueError("drift_width must be finite and positive")

    def motion_observation(self):
        pose = self.previous
        offset = body_xy(pose.com_xy - self.anchor, pose.heading) if pose.heading is not None else (0.0, 0.0)
        return np.array([*self.filtered, *offset], dtype=np.float32)

    def _motion_scores(self, drift):
        tracking = tracking_score(self.filtered[2] - self.command, max(0.15, 0.35 * abs(self.command)))
        footprint = tracking_score(max(0.0, drift - self.pivot_radius), self.drift_width)
        return float(tracking), footprint
