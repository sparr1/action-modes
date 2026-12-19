"""Visualize action-modes checkpoints from the action_modes project root."""
import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import SAC

import domains  # Register the project's Gymnasium environments.

my_domains = {
    "ant_plane": "ant_plane",
    "ant": "Ant-v4",
    "ant_dense": "AntMaze_UMazeDense-v4",
    "ant_sparse": "AntMaze_UMaze-v4",
    "point_dense": "PointMaze_UMazeDense-v3",
    "point_sparse": "PointMaze_UMaze-v3",
    "humanoid_plane": "humanoid_plane",
    "humanoid": "Humanoid-v4",
    "variable_ant": "VarLegsAnt-v0",
    "variable_ant_plane": "variable_ant_plane",
    "2ant": "2AntMaze-v0",
    "4ant": "4AntMaze-v0",
    "6ant": "6AntMaze-v0",
    "8ant": "8AntMaze-v0",
    "my_ant": "MyAntMaze-v0",
    "my_hum": "MyHumanoidMaze-v0",
    "hum_crawl": "HumanoidCrawlMaze-v0",
    "2ant_dense": "2AntMazeDense-v0",
    "4ant_dense": "4AntMazeDense-v0",
    "6ant_dense": "6AntMazeDense-v0",
    "8ant_dense": "8AntMazeDense-v0",
}

train_env_params = {
    "id": my_domains["hum_crawl"],
    "max_episode_steps": 2000,  # 30 s for the approach and the crossing.
}
move_objective_params = {
    "direction": "X", "desired_velocity_minimum": -4.0, "desired_velocity_maximum": 4.0,
    "survival_bonus": 1.0, "adaptive_margin": True, "adaptive_margin_minimum": 0.01,
    "categorical": False, "metric": "L2",
}
change_objective_params = {
    "target_coords": "Z", "desired_coord_minimum": 0.3, "desired_coord_maximum": 0.9,
    "survival_bonus": 1.0, "margin": 0.025, "slope": 3.0,
    "categorical": False, "metric": "L2",
}
CRAWL_CHECKPOINT = "models/HumanoidCrawl/model:HumSAC_0_2000000_steps"


class CrawlPolicyObservation(gym.ObservationWrapper):
    """Expose the Humanoid-v4 state and the fixed world-x speed used in training."""

    def __init__(self, env, desired_velocity=0.5):
        super().__init__(env)
        self.desired_velocity = desired_velocity
        self.observation_space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-np.inf, np.inf, (378,), np.float64),
            "desired_goal": gym.spaces.Box(-np.inf, np.inf, (1,), np.float64),
        })

    def observation(self, _maze_obs):
        # Read from the live simulation on every reset and step, including root x/y.
        data = self.unwrapped.data
        state = np.concatenate([
            data.qpos.ravel(), data.qvel.ravel(), data.cinert.ravel(),
            data.cvel.ravel(), data.qfrc_actuator.ravel(), data.cfrc_ext.ravel(),
        ])
        return {"observation": state,
                "desired_goal": np.array([self.desired_velocity], dtype=np.float64)}


def prepare_env(env_params, objective_name=None, objective_params=None):
    params = env_params.copy()
    if params["id"] in ("ant_plane", "variable_ant_plane"):
        from domains.AntPlane import AntPlane
        params["id"] = my_domains["ant" if params["id"] == "ant_plane" else "variable_ant"]
        env = AntPlane(gym.make(**params))
    elif params["id"] == "humanoid_plane":
        from domains.HumanoidPlane import HumanoidPlane
        params["id"] = my_domains["humanoid"]
        env = HumanoidPlane(gym.make(**params))
    else:
        env = gym.make(**params)

    if objective_name is None:
        return env
    if objective_name == "crawl":
        return CrawlPolicyObservation(env, **(objective_params or {}))
    if objective_name in ("move", "change"):
        from domains.Maze import Move, Change
        from modes.tasks import Subtask
        task = Move if objective_name == "move" else Change
        return Subtask(env, task(**(objective_params or {})))
    env.close()
    raise ValueError(f"Unknown objective {objective_name!r}")


class Passage:
    """Measure passage through the single rectangular roof in the default maze."""

    def __init__(self, maze):
        self.model = model = maze.model
        tiles = [model.geom(f"tile_{row}_{col}").id
                 for row, cells in enumerate(maze.maze)
                 for col, cell in enumerate(cells) if cell == "O"]
        centers, sizes = model.geom_pos[tiles], model.geom_size[tiles]
        self.entry_x, self.min_y, self.clearance = (centers - sizes).min(axis=0)
        self.exit_x, self.max_y, _ = (centers + sizes).max(axis=0)
        self.mid_x = (self.entry_x + self.exit_x) / 2

        self.torso = model.body("torso").id
        collidable = (model.geom_contype | model.geom_conaffinity) != 0
        self.geoms = np.flatnonzero((model.body_rootid[model.geom_bodyid] == self.torso) & collidable)
        types = model.geom_type[self.geoms]
        capsule = types == mujoco.mjtGeom.mjGEOM_CAPSULE
        if not np.all(capsule | (types == mujoco.mjtGeom.mjGEOM_SPHERE)):
            raise ValueError("Expected the stock humanoid's sphere and capsule collision geoms")
        self.radii = model.geom_size[self.geoms, 0]
        self.half_lengths = np.where(capsule, model.geom_size[self.geoms, 1], 0.0)
        self.kin = mujoco.MjData(model)

    def measure(self, qpos):
        """Return torso x, whether the torso is under the roof, and rearmost body x."""
        # Get poses at the integrated qpos without changing the policy's contact inputs.
        self.kin.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.kin)
        x, y, z = self.kin.xpos[self.torso]
        under = (self.entry_x <= x <= self.exit_x and
                 self.min_y <= y <= self.max_y and z < self.clearance)
        # For a capsule, world-x extent is its radius plus its axial projection.
        axis_x = self.kin.geom_xmat[self.geoms, 2]
        rear_x = np.min(self.kin.geom_xpos[self.geoms, 0] -
                        self.radii - self.half_lengths * np.abs(axis_x))
        return x, under, rear_x


def run_crawl_episode(env, model, passage, seed, episode, step_budget):
    obs, _ = env.reset(seed=seed)
    sim = env.unwrapped
    if not model.observation_space.contains(obs):
        shapes = {key: value.shape for key, value in obs.items()}
        raise ValueError(f"Checkpoint expects {model.observation_space}, got {shapes}")
    entered = reached_middle = None
    crossed_middle = False
    previous_x, _, _ = passage.measure(sim.data.qpos)
    furthest_x = previous_x
    steps = 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        x, under, rear_x = passage.measure(sim.data.qpos)
        furthest_x = max(furthest_x, x)
        if x <= passage.exit_x and not under:
            crossed_middle = False
        if under:
            if entered is None:
                entered = steps
                print(f"Episode {episode} | torso entered the overhang at {steps * sim.dt:.2f}s",
                      flush=True)
            if previous_x < passage.mid_x <= x:
                crossed_middle = True
                if reached_middle is None:
                    reached_middle = steps
        cleared = crossed_middle and rear_x >= passage.exit_x
        if cleared or terminated or truncated or steps >= step_budget:
            break
        previous_x = x

    def when(step):
        return "—" if step is None else f"{sim.dt * step:.2f}s"

    if cleared:
        outcome = "CLEARED"
    elif truncated:
        outcome = "TIME LIMIT"
    elif terminated:
        outcome = "MAZE TERMINATED"
    else:
        outcome = "VIEWING ENDED"
    print(f"Episode {episode} | {outcome} | entered={when(entered)} | "
          f"midpoint_under_roof={when(reached_middle)} | "
          f"whole_body_clear={when(steps if cleared else None)} | "
          f"furthest_torso_x={furthest_x:.2f}m", flush=True)
    return steps


def watch_crawl(test_env_params, checkpoint=CRAWL_CHECKPOINT, total_steps=150_000):
    with prepare_env(test_env_params, "crawl", {"desired_velocity": 0.5}) as test_env:
        # SAC.load checks both declared spaces against the checkpoint.
        model = SAC.load(checkpoint, env=test_env)
        passage = Passage(test_env.unwrapped)
        print(test_env.observation_space)
        print(test_env.action_space)
        print(f"Command +0.5 m/s along world x | roof x=[{passage.entry_x:g}, "
              f"{passage.exit_x:g}] m | clearance {passage.clearance:g} m", flush=True)
        episode = 1
        remaining = total_steps
        while remaining > 0:
            seed = 42 if episode == 1 else None
            remaining -= run_crawl_episode(test_env, model, passage, seed, episode, remaining)
            episode += 1


def main():
    test_env_params = {**train_env_params, "render_mode": "human"}
    if test_env_params["id"] == my_domains["hum_crawl"]:
        watch_crawl(test_env_params)
        return

    # Original baseline path for the other domains and checkpoints.
    from RL.baselines import Baseline

    # train_env = prepare_env(train_env_params, "move", move_objective_params)
    # test_env = prepare_env(test_env_params, "move", move_objective_params)
    with prepare_env(train_env_params) as train_env, prepare_env(test_env_params) as test_env:
        print(train_env.observation_space)
        print(train_env.action_space)
        params = {"learning_starts": int(1e4), "buffer_size": int(1e6)}
        model = Baseline("SAC", train_env, params=params)
        # model.load("logs/AntPlaneRotateFinal/models/model:AntSAC_0_2000000_steps")
        # model.load("logs/AntPlane8LMoveFinal/models/model:AntSAC_0")
        # model.load("logs/AntPlaneChangeZFinal/models/model:AntSAC_0")
        # model.load("logs/AntPlaneMoveFinal_2024-11-13_10-22-56/models/model:AntSAC_1")
        # model.load("/home/sparr/projects/action_modes/models/controllers_v2/model:AntRotator")
        # model.load("/home/sparr/projects/action_modes/logs/Ant_2025-10-09_11-56-13/models/model:AntSAC_0")
        # model.load("logs/AntPlaneRotateNew_2024-10-10_16-22-19/models/model:AntSAC_0")
        # model.load("models/controllers_v2/model:AntWalker")
        # model.load("logs/AntPlaneRotateNew_2024-10-09_12-24-24/models/model:AntSAC_1")
        # model.load("logs/AntPlaneMoveNew6.0_2024-10-03_09-30-15/models/model:AntSAC_2")
        # model.load("logs/AntPlaneMove5_2024-10-11_21-28-31/models/model:AntSAC_0")
        # model.load("logs/AntPlaneRotateNew_2024-10-10_16-22-19/models/model:AntSAC_0")
        # model.load("models/AntPlaneMoveFinalNew3/model:AntSAC_1")
        # model.load("models/AntPlaneMoveY/model:AntSAC_2")
        # model.load("models/HumanoidMoveResets5xSR1.0/model:HumanoidSAC-B1M_0")
        # model.load("models/HumanoidMoveResets0.75xTR1.0/model:HumanoidSAC-2x_0_9000000_steps")
        # model.load("models/HMR1.25xTR+1.0/model:HumanoidSAC-halflr_0")
        # model.load("models/HMRzfix0.2r3.0/models/model:HumanoidSAC-halflr_0")
        # model.load("models/HumanoidBasic/model:HumanoidSAC-B2M_0")
        # model.load("model:HumanoidSAC-B1M_0")
        model.load(CRAWL_CHECKPOINT)
        obs, info = test_env.reset(seed=42)
        print(info)
        for _ in range(150_000):
            action, _ = model.predict(obs)
            obs, reward, terminated, truncated, info = test_env.step(action)
            print("info", info)
            print(reward)
            if terminated or truncated:
                obs, info = test_env.reset()
                print("EPISODE RESET")


if __name__ == "__main__":
    main()
