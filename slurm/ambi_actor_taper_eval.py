"""Evaluate and pair the frozen Humanoid Walk actor taper experiment."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.checkpoint_context import load_checkpoint_context
from utils.eval_series import _atomic_json, _file_digest
from utils.evaluation_episodes import consecutive_protocol, validate_consecutive_episodes, validate_paired_starts


MATRIX = ROOT / "configs/research/ambi_humanoid_walk_actor_taper.json"
STEPS = (400_000, 1_000_000)
ROUNDS = (1, 8)
WEIGHTINGS = ("uniform", "taper")
SETTINGS = tuple(f"j{rounds}/{weighting}" for rounds in ROUNDS for weighting in WEIGHTINGS)


def evaluate(args):
    if os.environ.get("WANDB_MODE") != "disabled":
        raise ValueError("Evaluation workers require WANDB_MODE=disabled.")
    context = load_checkpoint_context(args.checkpoint)
    if (context.metadata["checkpoint"]["step"] != args.step
            or context.trial_run_params["name"] != "ambi_inner_entropy_posttanh_outer_adapt"
            or context.trial_run_params["seed"] != 55
            or context.experiment_params["env_params"]["task"] != "humanoid-walk"
            or _file_digest(args.checkpoint) != args.checkpoint_sha256
            or _file_digest(context.source) != args.metadata_sha256):
        raise ValueError("Checkpoint or sidecar does not match the pinned source training run.")

    import torch
    from evaluate_ambi_checkpoint import evaluate_matrix

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA L40S":
        raise ValueError("This comparison uses the same NVIDIA L40S model in all episode workers.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()
    matrix = json.loads(MATRIX.read_text())
    settings = matrix["evaluation"]
    count = 2 if args.smoke else settings["num_episodes"]
    step_limit = 16 if args.smoke else settings["max_steps"]
    args.output.mkdir(parents=True, exist_ok=False)
    payload = evaluate_matrix(
        MATRIX, args.checkpoint, selectors=[args.setting], num_episodes=count, max_steps=step_limit,
        device="cuda", bundle_dir=args.output / "bundle", source_run=matrix["source_run"],
        stage_results=False,
    )
    result, = payload["results"]
    rounds, mode = args.setting.split("/")
    rounds = int(rounds[1:])
    config = result["resolved_config"]
    episodes = result["episodes"]
    sampling = consecutive_protocol({**settings, "num_episodes": count})
    validate_consecutive_episodes(episodes, sampling, settings["controller_seed"])
    if (payload["checkpoint_sha256"] != args.checkpoint_sha256
            or result["selector"] != args.setting
            or result["episode_sampling"] != sampling
            or not result["outer_state_unchanged"]
            or not payload["deterministic_execution"]
            or result["execution_backend"] != "frozen_mean_cuda_graph_v1"
            or result["graph_replays"] != count * step_limit
            or config["inner_actor_depth_weighting"] != mode
            or config["inner_rollout_horizon"] != 3
            or config["inner_replay_capacity"] != 3072):
        raise ValueError("Frozen graph evaluation or actor weighting does not match the requested experiment.")
    workload = {"inner_rounds": rounds, "inner_model_steps": rounds * 3 * 128,
                "inner_critic_optimizer_steps": rounds * 16, "inner_actor_optimizer_steps": rounds * 4}
    for episode in episodes:
        if episode["length"] != step_limit or not math.isfinite(episode["return"]):
            raise ValueError("Expected complete episodes and finite environment returns.")
        if any(episode["model_metrics"].get(key) != value for key, value in workload.items()):
            raise ValueError(f"Unequal actual planner work for {args.setting}.")
    _atomic_json(args.output / "result.json", payload)
    receipt = {"checkpoint_step": args.step, "metadata_sha256": args.metadata_sha256,
               "checkpoint_sha256": args.checkpoint_sha256, "matrix_sha256": payload["matrix_sha256"],
               "setting": args.setting, "workload": workload, "smoke": args.smoke,
               "gpu": torch.cuda.get_device_name(), "episodes": count, "decisions": count * step_limit,
               "return": result["return"], "graph_setup_seconds": result["graph_setup_seconds"],
               "control_seconds": sum(row["control_seconds"] for row in result["episodes"]),
               "seconds": time.perf_counter() - started}
    _atomic_json(args.output / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def summarize(root):
    comparisons = []
    for step in STEPS:
        for rounds in ROUNDS:
            pair = []
            for mode in WEIGHTINGS:
                directory = root / "episodes" / str(step) / f"j{rounds}-{mode}"
                receipt = json.loads((directory / "receipt.json").read_text())
                payload = json.loads((directory / "result.json").read_text())
                result, = payload["results"]
                if (receipt["smoke"] or receipt["checkpoint_step"] != step
                        or receipt["setting"] != f"j{rounds}/{mode}"
                        or receipt["checkpoint_sha256"] != payload["checkpoint_sha256"]):
                    raise ValueError(f"Mismatched receipt in {directory}.")
                pair.append((receipt, result))
            (base_receipt, base), (taper_receipt, taper) = pair
            for key in ("checkpoint_sha256", "metadata_sha256", "matrix_sha256", "workload", "gpu"):
                if base_receipt[key] != taper_receipt[key]:
                    raise ValueError(f"Comparison at step {step}, J={rounds} differs in {key}.")
            validate_paired_starts(base["episodes"], taper["episodes"])
            episode_deltas = [b["return"] - a["return"] for a, b in zip(base["episodes"], taper["episodes"])]
            comparisons.append({"checkpoint_step": step, "inner_rounds": rounds,
                                "uniform": base["return"], "taper": taper["return"],
                                "mean_paired_gain": statistics.mean(episode_deltas),
                                "sd_paired_gain": statistics.stdev(episode_deltas),
                                "episode_paired_gains": episode_deltas})
    _atomic_json(root / "episode-comparison.json", {"comparisons": comparisons})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--checkpoint-sha256", required=True)
    run.add_argument("--metadata-sha256", required=True)
    run.add_argument("--step", type=int, choices=STEPS, required=True)
    run.add_argument("--setting", choices=SETTINGS, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--smoke", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
