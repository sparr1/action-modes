"""Paired MPPI evaluation of frozen, single-task TD-MPC2 releases.

Run from the repository root with python -m slurm.tdmpc2_warmstart.
Each worker owns BOTH modes for a single checkpoint and iteration budget.
"""
import argparse
import hashlib
import json
import math
import os
import random
import resource
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from tempfile import NamedTemporaryFile

import gymnasium as gym
import numpy as np
import torch

import domains  # Register DMControl-v0 with the 500-decision TimeLimit.
from RL.TDMPC2 import _DEFAULTS
from RL.tdmpc2_core.agent import TDMPC2
from RL.tdmpc2_core.common.math import symlog
from slurm.tdmpc2_weights import MANIFEST, REVISION, REPLICAS, TASKS, checkpoint_path

SEED = 55
EPISODES = 10
LENGTH = 500
BUDGETS = (8, 4, 2, 1)
# One block of seven tasks at each budget for each of three GPU groups.
# Rotate the training seeds across tasks, retaining one GPU class per checkpoint.
PAIRS = [(task, REPLICAS[(group + k) % len(REPLICAS)], budget)
         for group in range(len(REPLICAS)) for budget in BUDGETS
         for k, task in enumerate(TASKS)]


def make_agent(env, iterations, device):
    if iterations not in BUDGETS:
        raise ValueError("Bad MPPI budget")
    cfg = SimpleNamespace(**{**_DEFAULTS, "seed": SEED, "device": device,
                            "multitask": False, "episode_length": LENGTH,
                            "action_dim": env.action_space.shape[0],
                            "obs_shape": {"state": env.observation_space.shape},
                            "bin_size": 0.2, "enable_wandb": False})
    agent = TDMPC2(cfg)
    # Native initialization adds two iterations for action spaces of size >= 20.
    # Set the actual count here, after that adjustment, for both arms.
    if (agent.cfg.iterations, cfg.num_samples, cfg.num_pi_trajs, cfg.num_elites,
        cfg.outer_planning_horizon, cfg.min_std, cfg.max_std, cfg.temperature,
        cfg.mpc, cfg.num_q) != (8, 512, 24, 64, 3, .05, 2., .5, True, 5):
        raise ValueError("Unexpected native TD-MPC2 defaults")
    agent.cfg.iterations = iterations
    return agent


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def model_hash(agent):
    h = hashlib.sha256()
    for key, tensor in agent.model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def release_transform(task, replica, legacy_symlog):
    if not legacy_symlog:
        return "raw"
    if replica != 3 or task not in ("humanoid-stand", "humanoid-walk", "humanoid-run"):
        raise ValueError("Legacy symlog is only for the three sequential Humanoid releases")
    return "symlog"


def action(agent, obs, first, mode, input_transform="raw"):
    if mode == "cold":
        agent._prev_mean.zero_()
    elif mode != "warm":
        raise ValueError("Unknown transfer mode")
    # Keep the actual episode-start flag and the native stochastic elite draw.
    x = torch.from_numpy(obs)
    if input_transform == "symlog":
        x = symlog(x)
    elif input_transform != "raw":
        raise ValueError("Unexpected input transform")
    return agent.act(x, t0=first, eval_mode=True).numpy()


@torch.no_grad()
def evaluate(env, agent, mode, *, smoke_steps=0, input_transform="raw"):
    # One RNG stream per arm, restarted for pairing but never between episodes.
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    returns, lengths, observations, first_actions = [], [], [], []
    control_ns = 0
    wall = time.perf_counter()
    cpu = time.process_time()
    count = smoke_steps or LENGTH
    for episode in range(1 if smoke_steps else EPISODES):
        agent.reset()
        obs, _ = env.reset(seed=SEED if episode == 0 else None)
        observations.append(digest(obs))
        score = 0.
        for t in range(count):
            start = time.perf_counter_ns()
            a = action(agent, obs, t == 0, mode, input_transform)
            control_ns += time.perf_counter_ns() - start
            if not np.isfinite(a).all() or np.abs(a).max() > 1:
                raise RuntimeError("Invalid planner action")
            if t == 0:
                first_actions.append(digest(a))
            obs, reward, terminated, truncated, _ = env.step(a)
            if terminated or bool(truncated) != (t + 1 == LENGTH):
                raise RuntimeError(f"Unexpected end at decision {t+1}")
            score += reward
        if not math.isfinite(score):
            raise RuntimeError("Non-finite episode return")
        lengths.append(count)
        returns.append(float(score))
        print(mode, "episode", episode + 1, "return", round(score, 3), flush=True)
    return dict(mode=mode, returns=returns, lengths=lengths, initial_obs_sha256=observations,
                first_action_sha256=first_actions, decision_ms=control_ns / (1e6 * sum(lengths)),
                elapsed_s=time.perf_counter() - wall, cpu_s=time.process_time() - cpu)


def publish(path, row):
    """Commit a complete JSON file without replacing an earlier result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(row, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def run_pair(root, index, smoke_steps=0, *, device="cuda", legacy_symlog=False):
    from slurm.tdmpc2_release import load_release
    if index not in range(len(PAIRS)) or (smoke_steps != 0 and not 2 <= smoke_steps < LENGTH):
        raise ValueError("Invalid index or smoke length")
    task, replica, budget = PAIRS[index]
    transform = release_transform(task, replica, legacy_symlog)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    gpu = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    if device != "cuda" and not smoke_steps:
        raise ValueError("Full evaluations require CUDA")
    path = checkpoint_path(root / "weights", task, replica)
    prefix = f"{task}-{replica}-i{budget}"
    modes = ("warm", "cold") if index % 2 else ("cold", "warm")
    job = os.environ.get("SLURM_JOB_ID", "local")
    output = root / "smoke" / job if smoke_steps else root / "results"
    files = {mode: output / f"{prefix}-{mode}.json" for mode in modes}
    if any(p.exists() for p in files.values()):
        raise FileExistsError(f"Existing result for {prefix}, refusing to recompute")
    print(f"Pair {index} {prefix} {gpu} {job} {commit}", flush=True)
    env = gym.make("DMControl-v0", task=task, obs="state")
    try:
        agent = make_agent(env, budget, device)
        load_release(agent, path, task, replica)
        agent.model.eval().requires_grad_(False)
        before = model_hash(agent)
        updates = agent.num_updates
        # Prime the GPU outside timed evaluation. Check actual scoring calls,
        # then reset both RNG and environment in evaluate().
        obs, _ = env.reset(seed=SEED)
        calls = []
        hook = agent.model._reward.register_forward_hook(lambda *args: calls.append(1))
        try:
            action(agent, obs, True, "warm", transform)
        finally:
            hook.remove()
        if len(calls) != 3 * budget or agent.cfg.iterations != budget:
            raise RuntimeError(f"Unexpected number of reward calls: {len(calls)}")
        if not agent._prev_mean.abs().sum().item() > 0:
            raise RuntimeError("Planner did not retain a usable plan")
        rows = [evaluate(env, agent, mode, smoke_steps=smoke_steps, input_transform=transform)
                for mode in modes]
        if before != model_hash(agent) or updates != agent.num_updates:
            raise RuntimeError("Frozen model changed")
        for name in ("initial_obs_sha256", "first_action_sha256"):
            if rows[0][name] != rows[1][name]:
                raise RuntimeError(f"Pairing failed: {name}")
        for row in rows:
            row.update(task=task, replica=replica, iterations=budget, seed=SEED,
                       input_transform=transform,
                       commit=commit, checkpoint_sha256=MANIFEST[path.name][1],
                       model_sha256=before, release=REVISION, gpu=gpu, job=job,
                       gpu_memory_mb=(torch.cuda.max_memory_allocated() / 2**20
                                      if device == "cuda" else None),
                       cpu_count=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       smoke_steps=smoke_steps, model_steps=48 + 1536 * budget,
                       reward_calls=len(calls), frozen=True, action_repeat=2,
                       horizon=3, samples=512, policy_trajectories=24, elites=64,
                       torch_version=str(torch.__version__))
            publish(files[row["mode"]], row)
            print(f"{prefix} {row['mode']} {row['decision_ms']:.3f} ms/decision "
                  f"{row['elapsed_s']:.2f}s elapsed {row['cpu_s']:.2f}s CPU", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--legacy-symlog", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run_pair(args.root, args.index, args.smoke_steps, legacy_symlog=args.legacy_symlog)
