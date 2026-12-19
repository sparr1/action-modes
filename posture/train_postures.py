"""Train or inspect a shared task-conditioned SAC policy for humanoid posture."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from posture_env import NAMES, Postures, PostureFeatures, PostureReplay


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.zip").exists() or (out / "episodes.monitor.csv").exists() or any(out.glob("postures_*_steps.zip")):
        raise FileExistsError(f"A run already exists in {out}. Choose a fresh --out path.")
    env = VecMonitor(
        DummyVecEnv([lambda: Postures(args.phase, args.block, args.blocks) for _ in range(args.envs)]),
        filename=str(out / "episodes.monitor.csv"),
    )
    try:
        settings = dict(buffer_size=args.buffer, learning_starts=args.warmup, batch_size=128,
                        train_freq=1, gradient_steps=args.updates, replay_buffer_class=PostureReplay,
                        seed=args.seed)
        if args.start_from:
            model = SAC.load(args.start_from, env=env, device=args.device, **settings)
        else:
            model = SAC("MultiInputPolicy", env, learning_rate=3e-4, ent_coef="auto_0.05",
                        policy_kwargs=dict(net_arch=[128, 128], features_extractor_class=PostureFeatures),
                        device=args.device, **settings)
        env.seed(args.seed)
        callback = CheckpointCallback(save_freq=max(1, args.checkpoint_every // args.envs),
                                      save_path=str(out), name_prefix="postures", verbose=1)
        model.learn(args.steps, callback=callback)
        model.save(out / "model")
        (out / "run.json").write_text(json.dumps(dict(vars(args), collected_steps=model.num_timesteps),
                                                indent=2) + "\n")
        return model
    finally:
        env.close()


def evaluate(model, phase, block, episodes, seed, threshold, dwell, render=False):
    blocks = 1 if phase == "stand" else 2
    cases = ([("upright", (0,)), ("fallen", (0,))] if phase == "stand" else
             [("upright", (i, j)) for i in range(2) for j in range(2)])
    results = []
    with Postures(phase, block, blocks, "human" if render else None) as env:
        for start, schedule in cases:
            returns, end_pass, acquired, latencies = [], [], [], []
            qualified, qualified_hits, qualified_end = 0, 0, 0
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed + episode, options={"schedule": schedule, "start": start})
                source_ready = False
                for b in range(blocks):
                    run, first, score_sum = 0, None, 0.0
                    for step in range(1, block + 1):
                        action, _ = model.predict(obs, deterministic=True)
                        obs, score, terminated, truncated, _ = env.step(action)
                        score_sum += score
                        run = run + 1 if score >= threshold else 0
                        if first is None and run >= dwell:
                            first = step
                        if (terminated or truncated) != (b == blocks - 1 and step == block):
                            raise RuntimeError("Unexpected posture evaluation episode boundary")
                    if b == blocks - 1:
                        returns.append(score_sum)
                        end_pass.append(run >= dwell)
                        acquired.append(first is not None)
                        if first is not None:
                            latencies.append(first)
                        if source_ready:
                            qualified += 1
                            qualified_hits += int(first is not None)
                            qualified_end += int(run >= dwell)
                    else:
                        source_ready = run >= dwell
            row = dict(start=start, schedule=[NAMES[i] for i in schedule], episodes=episodes,
                       mean_return=float(np.mean(returns)), mean_score=float(np.mean(returns) / block),
                       acquired=sum(acquired), held_at_end=sum(end_pass),
                       median_acquisition_step=float(np.median(latencies)) if latencies else None)
            if blocks == 2:
                row.update(qualified_sources=qualified, acquired_from_qualified=qualified_hits,
                           held_from_qualified=qualified_end)
            results.append(row)
            print(json.dumps(row), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stand", "joint"))
    parser.add_argument("--out", help="New run directory (default runs/postures-PHASE)")
    parser.add_argument("--steps", type=int, default=250_000)
    parser.add_argument("--block", type=int, default=200)
    parser.add_argument("--blocks", type=int, help="Training blocks per reset (stand 1, joint 5)")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--buffer", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=2048)
    parser.add_argument("--updates", type=int, default=1, help="Gradient steps per vector step")
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--checkpoint-every", type=int, default=50_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--start-from", help="Warm-start a compatible shared SAC policy with fresh replay")
    parser.add_argument("--evaluate", metavar="MODEL", help="Evaluate an existing shared checkpoint")
    parser.add_argument("--render", action="store_true", help="Show the evaluation in the MuJoCo viewer")
    parser.add_argument("--episodes", type=int, default=8, help="Held-out seeds per evaluation case")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--dwell", type=int, default=20)
    args = parser.parse_args()
    if min(args.steps, args.envs, args.block, args.episodes, args.updates, args.checkpoint_every) < 1:
        parser.error("Steps, environments, block, episodes, updates and checkpoint interval must be positive")
    if args.blocks is not None and args.blocks < 1:
        parser.error("--blocks must be positive")
    if args.warmup < 0 or args.buffer < args.envs or not 1 <= args.dwell <= args.block or not 0 < args.threshold <= 1:
        parser.error("Check the buffer, warmup, threshold and dwell settings")
    if args.start_from and args.evaluate:
        parser.error("Choose --start-from for training or --evaluate for evaluation")
    args.out = args.out or f"runs/postures-{args.phase}"
    torch.set_num_threads(1)
    model = SAC.load(args.evaluate, device=args.device) if args.evaluate else train(args)
    results = evaluate(model, args.phase, args.block, args.episodes, args.seed + 100_000,
                       args.threshold, args.dwell, args.render)
    if not args.evaluate:
        (Path(args.out) / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
