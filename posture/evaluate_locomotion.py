"""Deterministic checkpoint rollouts and physical measurements for the two upright movement tasks."""
import json
import math

import numpy as np


def completed_turn_drifts(start_xy, records, command):
    """Net COM displacement between successive full turns in the commanded direction, in metres."""
    if command == 0:
        return []
    direction = math.copysign(1.0, command)
    previous = origin = np.asarray(start_xy, dtype=float)
    progress = 0.0
    drifts = []
    for row in records:
        xy = np.array([row["com_x"], row["com_y"]])
        if not row["heading_valid"]:
            progress, origin = 0.0, xy
        else:
            increment = direction * row["yaw_delta"]
            if increment > 0 and progress + increment >= math.tau - 1e-12:
                fraction = min(1.0, (math.tau - progress) / increment)
                crossing = previous + fraction * (xy - previous)
                drifts.append(float(np.linalg.norm(crossing - origin)))
                origin = crossing
                progress -= math.tau
            progress += increment
        previous = xy
    return drifts


def rollout_metrics(mode, command, start_xy, dt, records, rewards):
    """All elapsed steps count, including initial acceleration and time on the floor."""
    def series(key):
        return np.array([row[key] for row in records])

    result = {
        "steps": len(records), "mean_reward": np.mean(rewards),
        "upright_fraction": np.mean((series("torso_height") >= 1.05) & (series("torso_up") >= 0.80)),
        "heading_valid_fraction": np.mean(series("heading_valid")),
    }
    if mode == "WalkForward":
        result.update(
            forward_m_s=np.mean(series("forward_speed")),
            tracking_mae_m_s=np.mean(np.abs(series("filtered_forward") - command)),
            mean_abs_filtered_lateral_m_s=np.mean(np.abs(series("filtered_lateral"))),
            mean_abs_filtered_yaw_rad_s=np.mean(np.abs(series("filtered_yaw_rate"))),
            world_dx_m=records[-1]["com_x"] - start_xy[0], world_dy_m=records[-1]["com_y"] - start_xy[1],
        )
    else:
        turns = completed_turn_drifts(start_xy, records, command)
        total_yaw = float(series("yaw_delta").sum())
        result.update(
            yaw_rad_s=total_yaw / (len(records) * dt),
            tracking_mae_rad_s=np.mean(np.abs(series("filtered_yaw_rate") - command)),
            signed_revolutions=total_yaw / math.tau, completed_commanded_turns=len(turns),
            mean_drift_per_completed_turn_m=np.mean(turns) if turns else None,
            max_pivot_drift_m=np.max(series("pivot_drift")),
        )
        if mode == "RotateMove":
            root_z = series("achieved_velocity")
            result.update(root_z_rad_s=np.mean(root_z), root_z_mae_rad_s=np.mean(np.abs(root_z - command)))
    return {key: round(float(val), 4) if isinstance(val, (float, np.floating)) else val
            for key, val in result.items()}


def evaluate_locomotion(env, model, mode, headings, commands, episodes, seed, horizon):
    task = env.get_wrapper_attr("_task")
    if commands is None:
        commands = sorted({task.min_command, (task.min_command + task.max_command) / 2, task.max_command})
    for command in commands:
        task.set_goal(command)  # Validate the entire command list before opening the first rollout.
    for command in commands:
        for heading in headings:
            for i in range(episodes):
                episode_seed = seed + i
                options = {"command": command, "heading_radians": math.radians(heading)}
                obs, reset_info = env.reset(seed=episode_seed, options=options)
                records, rewards = [], []
                for _ in range(horizon):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    records.append(info["reward_info"])
                    rewards.append(reward)
                    if terminated or truncated:
                        break
                metrics = rollout_metrics(mode, command, reset_info["start_com_xy"], env.unwrapped.dt,
                                          records, rewards)
                print(json.dumps(dict(mode=mode, command=command, heading_deg=heading, seed=episode_seed,
                                      **metrics), allow_nan=False), flush=True)
