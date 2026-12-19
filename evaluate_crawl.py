"""Run from the action_modes project root in the modes environment."""
import argparse
from math import isclose
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC

from domains.HumanoidPlane import HumanoidPlane
from domains.Maze import Crawl, CrawlPosture
from modes.tasks import Subtask


DEFAULT_CHECKPOINTS = {
    "crawl": "models/HumanoidCrawl/model:HumSAC_0_2000000_steps",
    "posture": "models/HumanoidCrawlP/model:HumSAC_0_500000_steps",
}


def main():
    parser = argparse.ArgumentParser(description="Watch a Humanoid crawl SAC checkpoint.")
    parser.add_argument("checkpoint", nargs="?", help="Path to the saved SAC checkpoint.")
    parser.add_argument("--task", choices=DEFAULT_CHECKPOINTS,
                        help="Defaults to crawl, or posture for paths inside HumanoidCrawlP.")
    parser.add_argument("--velocity", type=float, metavar="MPS",
                        help="Signed world-x velocity command for Crawl (default +0.5 m/s).")
    parser.add_argument("--include-xy", action=argparse.BooleanOptionalAction, default=True,
                        help="Include root x/y as in training.")
    args = parser.parse_args()

    task_name = args.task
    if task_name is None:
        task_name = "posture" if "HumanoidCrawlP" in Path(args.checkpoint or "").parts else "crawl"
    if task_name == "crawl":
        speed = 0.5 if args.velocity is None else args.velocity
        task = Crawl(desired_velocity=speed, velocity_sigma=0.25)
    else:
        if args.velocity is not None:
            parser.error("--velocity applies to the crawl task")
        task = CrawlPosture()
    requested_goal = task.get_goal()
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[task_name]
    model = SAC.load(checkpoint)
    env = gym.make(
        "Humanoid-v4",
        render_mode="human",
        max_episode_steps=200,
        exclude_current_positions_from_observation=not args.include_xy,
    )
    try:
        env = HumanoidPlane(
            env,
            random_resets=True,
            reset_map=[[1] * 5 for _ in range(5)],
            map_scale=4,
            position_noise_range=0.25,
        )
        env = Subtask(env, task)
        if model.observation_space != env.observation_space:
            raise ValueError(
                f"Checkpoint expects {model.observation_space}\n"
                f"Wrapped environment declares {env.observation_space}\n"
                "Match the training wrapper settings, including root x/y."
            )
        if model.action_space != env.action_space:
            raise ValueError(f"Action spaces differ: {model.action_space} vs {env.action_space}")

        observation, _ = env.reset(seed=55)
        if not env.observation_space.contains(observation):
            raise ValueError(f"reset() returned an observation outside {env.observation_space}")
        goal = float(observation["desired_goal"][0])
        if not isclose(goal, requested_goal, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Requested goal {requested_goal}, but reset emitted {goal}")
        print(f"{checkpoint} | task={type(task).__name__} | desired_goal=[{goal:g}]", flush=True)

        episode = 1
        episode_return = 0.0
        episode_vx = []
        steps = 0
        for _ in range(150_000):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            achieved_velocity = info.get("reward_info", info).get("achieved_velocity")
            if achieved_velocity is not None:
                episode_vx.append(float(achieved_velocity))
            steps += 1
            if terminated or truncated:
                summary = (f"Episode {episode}: return={episode_return:.2f}, "
                           f"steps={steps}, mean reward={episode_return / steps:.3f}")
                if episode_vx:
                    summary += f", mean COM vx={sum(episode_vx) / len(episode_vx):+.3f} m/s"
                print(summary, flush=True)
                episode += 1
                episode_return = 0.0
                episode_vx.clear()
                steps = 0
                observation, _ = env.reset()
    finally:
        env.close()


if __name__ == "__main__":
    main()
