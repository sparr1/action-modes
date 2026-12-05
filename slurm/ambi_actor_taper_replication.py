"""Evaluate one frozen checkpoint and controller in the actor taper replication."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.ambi_benchmark import solver_seed
from utils.ambi_research import load_preset_matrix
from utils.checkpoint_context import load_checkpoint_context
from utils.eval_series import _atomic_json, _file_digest


MATRIX = ROOT / "configs/research/ambi_humanoid_walk_actor_taper_replication.json"
STEP = 1_000_000
CHECKPOINT_NAME = "ambi_inner_entropy_posttanh_outer_adapt"
SOURCE_PROJECT = "rwgao_b-brown-university/ambi/"
RUN_IDS = {
    55: "fc7c433ab4734a5aa7eb1717e2165969",
    56: "a467762dcbbf4bd9ba4372593ac40747",
    57: "c257a9e27503429aaebd4d95536712bf",
}
SETTINGS = ("a1/uniform", "a1/taper", "a4/uniform", "a4/taper", "a4/discount")
ENVIRONMENT_SEEDS = tuple(range(601, 621))
CONTROLLER_SEED = 55
GPU = "NVIDIA L40S"
BACKEND = "frozen_mean_cuda_graph_v1"


def validate_checkpoint(args):
    context = load_checkpoint_context(args.checkpoint)
    name = CHECKPOINT_NAME if args.training_seed == 55 else f"{CHECKPOINT_NAME}_seed{args.training_seed}"
    env_params = context.experiment_params["env_params"]
    if (context.metadata["checkpoint"]["step"] != STEP
            or context.metadata["checkpoint"]["kind"] != "periodic"
            or context.trial_run_params["name"] != name
            or context.trial_run_params["seed"] != args.training_seed
            or context.trial_run_params["alg"] != "AMBITDMPC2/AMBITDMPC2"
            or context.trial_run_params["env"] != "DMControl-v0"
            or env_params.get("task") != "humanoid-walk"
            or env_params.get("obs") != "state"
            or _file_digest(args.checkpoint) != args.checkpoint_sha256
            or _file_digest(context.source) != args.metadata_sha256):
        raise ValueError("Checkpoint or sidecar does not match the pinned source training run.")


def validate_result(payload, args, seeds, step_limit):
    result, = payload["results"]
    budget, mode = args.setting.split("/")
    actor_updates = int(budget[1:])
    workload = {
        "inner_rounds": 1,
        "inner_model_steps": 3 * 128,
        "inner_critic_optimizer_steps": 16,
        "inner_actor_optimizer_steps": actor_updates,
    }
    expected_config = {
        "inner_rounds": 1,
        "inner_rollout_horizon": 3,
        "inner_rollouts_per_round": 128,
        "inner_critic_updates_per_round": 16,
        "inner_actor_updates_per_round": actor_updates,
        "inner_batch_size": 256,
        "inner_replay_capacity": 3072,
        "inner_actor_depth_weighting": mode,
    }
    if (payload["checkpoint_sha256"] != args.checkpoint_sha256
            or payload["checkpoint"] != str(args.checkpoint.resolve())
            or not payload["frozen_outer_learning"]
            or not payload["deterministic_execution"]
            or result["selector"] != args.setting
            or not result["outer_state_unchanged"]
            or result["execution_backend"] != BACKEND
            or result["execution_action"] != "mean"
            or result["controller_seed"] != CONTROLLER_SEED
            or result["seed_scheme"] != "sha256-v1"
            or result["environment_seeds"] != list(seeds)
            or result["graph_replays"] != len(seeds) * step_limit
            or any(result["resolved_config"].get(key) != value for key, value in expected_config.items())):
        raise ValueError("Evaluation does not match the frozen graph experiment settings.")

    episodes = result["episodes"]
    if [row["seed"] for row in episodes] != list(seeds):
        raise ValueError("Expected exactly one complete episode per ordered environment seed.")
    for episode in episodes:
        if (episode["length"] != step_limit
                or not math.isfinite(episode["return"])
                or not math.isfinite(episode["control_seconds"])
                or episode["control_seconds"] <= 0
                or episode["solver_seed"] != solver_seed(CONTROLLER_SEED, "episode", episode["seed"])
                or re.fullmatch(r"[0-9a-f]{64}", episode.get("initial_observation_sha256", "")) is None):
            raise ValueError("Expected finite full episodes with paired start and controller seeds.")
        if any(episode["model_metrics"].get(key) != value for key, value in workload.items()):
            raise ValueError(f"Unexpected actual planner work for {args.setting}.")
    return result, workload


def evaluate(args):
    if os.environ.get("WANDB_MODE") != "disabled":
        raise ValueError("Evaluation workers require WANDB_MODE=disabled.")
    validate_checkpoint(args)
    matrix = load_preset_matrix(MATRIX)
    settings = matrix["evaluation"]
    if (tuple(settings["seeds"]) != ENVIRONMENT_SEEDS
            or settings["controller_seed"] != CONTROLLER_SEED
            or settings["max_steps"] != 500
            or settings["episode_sampling"] != "independent_seeds"):
        raise ValueError("The replication matrix does not match the specified independent episode protocol.")
    seeds = ENVIRONMENT_SEEDS[:2] if args.smoke else ENVIRONMENT_SEEDS
    step_limit = 16 if args.smoke else settings["max_steps"]
    source_run = SOURCE_PROJECT + RUN_IDS[args.training_seed]

    import torch
    from evaluate_ambi_checkpoint import evaluate_matrix

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != GPU:
        raise ValueError(f"Every replication episode worker requires an {GPU}.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")

    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = evaluate_matrix(
        MATRIX, args.checkpoint, selectors=[args.setting], seeds=seeds, max_steps=step_limit,
        device="cuda", bundle_dir=args.output / "bundle", source_run=source_run,
        stage_results=False,
    )
    result, workload = validate_result(payload, args, seeds, step_limit)
    provenance = {
        "checkpoint_step": STEP,
        "metadata_sha256": args.metadata_sha256,
        "source_run": source_run,
        "training_seed": args.training_seed,
        "setting": args.setting,
    }
    _atomic_json(args.output / "result.json", {**payload, **provenance})
    receipt = {
        **provenance,
        "checkpoint": payload["checkpoint"],
        "checkpoint_sha256": args.checkpoint_sha256,
        "matrix_sha256": payload["matrix_sha256"],
        "workload": workload,
        "smoke": args.smoke,
        "gpu": GPU,
        "episodes": len(seeds),
        "decisions": len(seeds) * step_limit,
        "return": result["return"],
        "graph_setup_seconds": result["graph_setup_seconds"],
        "control_seconds": sum(row["control_seconds"] for row in result["episodes"]),
        "seconds": time.perf_counter() - started,
    }
    _atomic_json(args.output / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--training-seed", type=int, choices=RUN_IDS, required=True)
    parser.add_argument("--setting", choices=SETTINGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
