"""Screen evaluation-time critic reductions and action sampling on Assembly Q10."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import domains  # Register the pinned Meta-World adapter.
from evaluate_ambi_checkpoint import _file_sha256, _outer_state_digest, _write_output_atomic
from render_checkpoint import _initialize_model, _seed_controller
from utils.checkpoint_context import load_checkpoint_context
from utils.core import build_env


EVAL_SEED = 55
EPISODE_LENGTH = 100
SETTINGS = {
    "full-mean": (10, "mean"),
    "five-mean": (5, "mean"),
    "two-mean": (2, "mean"),
    "full-sampled": (10, "policy_sample"),
}


def evaluation_config(context, training_seed, selected_heads, *, task="assembly"):
    run = copy.deepcopy(context.trial_run_params)
    experiment = copy.deepcopy(context.experiment_params)
    params = run["alg_params"]
    if (
        run.get("env") != "MetaWorld-v0"
        or run.get("alg") != "AMBITDMPC2/AMBITDMPC2"
        or run.get("seed") != training_seed
        or experiment.get("env_params", {}).get("task") != task
        or context.metadata["checkpoint"]["step"] != 1_000_000
        or params.get("num_q") != 10
        or params.get("q_pair_size") != 10
        or params.get("inner_q_actor_reduction") != "mean_all"
        or params.get("inner_q_target_reduction") != "min_all"
        or params.get("inner_operator") != "sac"
        or params.get("inner_execution_action") != "policy_sample"
    ):
        raise ValueError(f"Expected a final Meta-World {task} Q10 checkpoint for seed {training_seed}.")
    run.update(seed=EVAL_SEED, device="cuda")
    params.update(
        seed=EVAL_SEED,
        device="cuda",
        wandb=False,
        inner_cuda_graph=False,
    )
    if selected_heads < params["num_q"]:
        params.update(
            q_pair_size=selected_heads,
            inner_q_actor_reduction="mean_pair",
            inner_q_target_reduction="min_pair",
        )
    return run, experiment


def rollout(model, env, *, smoke, verify_decision=None):
    episodes = []
    for index in range(1 if smoke else 10):
        # The environment stream advances across consecutive episodes.
        obs, _ = env.reset(seed=EVAL_SEED if index == 0 else None)
        initial_observation = hashlib.sha256(np.asarray(obs).tobytes()).hexdigest()
        # The second frame contains history from the preceding episode. The
        # current frame and goal are sufficient to check matched starts.
        start = np.concatenate((obs[:18], obs[-3:]))
        paired_start = hashlib.sha256(start.tobytes()).hexdigest()
        total_reward = 0.0
        done = False
        decision = 0
        started = time.perf_counter()
        first_action = None
        while not done and decision < (8 if smoke else EPISODE_LENGTH):
            action, _ = model.predict(
                obs, deterministic=True, episode_start=decision == 0,
                collect_diagnostics=False,
            )
            if not np.isfinite(action).all():
                raise FloatingPointError("Non-finite Meta-World action.")
            if verify_decision is not None:
                verify_decision(model.agent.last_inner_metrics)
            if decision == 0:
                first_action = np.asarray(action).tolist()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            decision += 1
            done = bool(terminated or truncated)
        if not math.isfinite(total_reward):
            raise FloatingPointError("Non-finite Meta-World return.")
        success = None
        if not smoke:
            if not done or decision != EPISODE_LENGTH:
                raise ValueError(f"Expected {EPISODE_LENGTH} decisions, got {decision}.")
            final_success = info["success"]
            if final_success not in (0, 1):
                raise ValueError(f"Expected binary final-step success, got {final_success!r}.")
            success = int(final_success)
        row = {
            "episode": index + 1,
            "decisions": decision,
            "return": total_reward,
            "success": success,
            "initial_observation_sha256": initial_observation,
            "current_frame_and_goal_sha256": paired_start,
            "first_action": first_action,
            "seconds": time.perf_counter() - started,
        }
        episodes.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--training-seed", type=int, choices=(55, 56, 57), required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--setting", choices=SETTINGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.environ["WANDB_MODE"] = "disabled"
    if args.output.exists():
        raise FileExistsError(args.output)
    context = load_checkpoint_context(args.checkpoint)
    if (
        _file_sha256(args.checkpoint) != args.checkpoint_sha256
        or _file_sha256(context.source) != args.metadata_sha256
    ):
        raise ValueError("Assembly checkpoint or metadata hash differs from the manifest.")
    selected_heads, execution_action = SETTINGS[args.setting]
    run, experiment = evaluation_config(context, args.training_seed, selected_heads)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    _seed_controller(EVAL_SEED)
    env = build_env(run, experiment, render_mode=None)
    model = None
    try:
        model = _initialize_model(args.checkpoint, run, experiment, env, "ambi_tdmpc2")
        model.agent.inner_engine.eval_execution_action = execution_action
        if model.agent.model.q_backend.pair_size != selected_heads:
            raise RuntimeError("Resolved inner critic subset size differs from the request.")
        before = _outer_state_digest(model)
        episodes = rollout(model, env, smoke=args.smoke)
        if _outer_state_digest(model) != before:
            raise RuntimeError("Evaluation mutated the frozen outer learner.")
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            env.close()
    result = {
        "task": "mw-assembly",
        "training_seed": args.training_seed,
        "source_run": args.source_run,
        "checkpoint_step": 1_000_000,
        "checkpoint_sha256": args.checkpoint_sha256,
        "metadata_sha256": args.metadata_sha256,
        "controller_seed": EVAL_SEED,
        "environment_seed": EVAL_SEED,
        "setting": args.setting,
        "stage": "smoke" if args.smoke else "full",
        "execution_action": execution_action,
        "selected_heads": selected_heads,
        "trained_heads": 10,
        "inner_q_actor_reduction": model.cfg.inner_q_actor_reduction,
        "inner_q_target_reduction": model.cfg.inner_q_target_reduction,
        "outer_state_sha256": before,
        "gpu": torch.cuda.get_device_name(),
        "episodes": episodes,
        "success_rate": None if args.smoke else sum(ep["success"] for ep in episodes) / 10,
        "mean_return": sum(ep["return"] for ep in episodes) / len(episodes),
    }
    _write_output_atomic(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", overwrite=False)


if __name__ == "__main__":
    main()
