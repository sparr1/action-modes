"""Validate and summarize the paired Humanoid Walk actor taper replication."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.ambi_benchmark import solver_seed
from utils.eval_series import _atomic_json, _file_digest
from utils.evaluation_episodes import validate_paired_starts


MATRIX = ROOT / "configs/research/ambi_humanoid_walk_actor_taper_replication.json"
TRAINING_SEEDS = (55, 56, 57)
ENVIRONMENT_SEEDS = tuple(range(601, 621))
CONTROLLER_SEED = 55
CHECKPOINT_STEP = 1_000_000
EPISODE_LENGTH = 500
SETTINGS = ("a1/uniform", "a1/taper", "a4/uniform", "a4/taper", "a4/discount")
CONTRASTS = (
    "a4_taper_minus_uniform",
    "a1_taper_minus_uniform",
    "taper_interaction_a4_minus_a1",
    "a4_discount_minus_uniform",
    "a4_taper_minus_discount",
)


def _valid_digest(digest):
    return isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest) is not None


def _require_fields(actual, expected, context):
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"{context}: unexpected {field} {actual.get(field)!r}; expected {value!r}.")


def _checkpoint_rows(root):
    with (root / "checkpoints.tsv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    checkpoints = {int(row["training_seed"]): row for row in rows}
    if len(rows) != len(TRAINING_SEEDS) or set(checkpoints) != set(TRAINING_SEEDS):
        raise ValueError("Checkpoint inventory must contain one row per training seed.")
    for row in checkpoints.values():
        if (not Path(row["checkpoint"]).is_absolute()
                or not _valid_digest(row["checkpoint_sha256"])
                or not _valid_digest(row["metadata_sha256"])):
            raise ValueError(f"Invalid checkpoint provenance for training seed {row['training_seed']}.")
    if len({row["checkpoint_sha256"] for row in checkpoints.values()}) != len(checkpoints):
        raise ValueError("Training seeds must use distinct checkpoint weights.")
    return checkpoints


def _read_result(root, training_seed, setting, checkpoint, matrix_digest):
    directory = root / "episodes" / str(training_seed) / setting.replace("/", "-")
    receipt = json.loads((directory / "receipt.json").read_text())
    payload = json.loads((directory / "result.json").read_text())
    result, = payload["results"]
    actor_updates, weighting = setting.split("/")
    actor_updates = int(actor_updates[1:])
    workload = {
        "inner_rounds": 1,
        "inner_model_steps": 384,
        "inner_critic_optimizer_steps": 16,
        "inner_actor_optimizer_steps": actor_updates,
    }
    count = len(ENVIRONMENT_SEEDS)
    total_decisions = count * EPISODE_LENGTH
    common = {
        **{field: checkpoint[field] for field in ("checkpoint", "checkpoint_sha256", "metadata_sha256")},
        "training_seed": training_seed,
        "setting": setting,
        "matrix_sha256": matrix_digest,
    }
    _require_fields(receipt, {
        **common,
        "checkpoint_step": CHECKPOINT_STEP,
        "gpu": "NVIDIA L40S",
        "smoke": False,
        "episodes": count,
        "decisions": total_decisions,
    }, directory)
    _require_fields(receipt["workload"], workload, directory)
    source_run = receipt.get("source_run")
    if not source_run or not isinstance(source_run, str):
        raise ValueError(f"{directory}: missing training run provenance.")
    _require_fields(payload, {
        **common,
        "source_run": source_run,
        "deterministic_execution": True,
        "frozen_outer_learning": True,
    }, directory)
    _require_fields(result, {
        "selector": setting,
        "execution_action": "mean",
        "execution_backend": "frozen_mean_cuda_graph_v1",
        "graph_replays": total_decisions,
        "outer_state_unchanged": True,
        "controller_seed": CONTROLLER_SEED,
        "environment_seeds": list(ENVIRONMENT_SEEDS),
        "seed_scheme": "sha256-v1",
    }, directory)
    _require_fields(result["resolved_config"], {
        "inner_actor_depth_weighting": weighting,
        "inner_rounds": 1,
        "inner_rollout_horizon": 3,
        "inner_rollouts_per_round": 128,
        "inner_critic_updates_per_round": 16,
        "inner_actor_updates_per_round": actor_updates,
        "inner_batch_size": 256,
        "inner_replay_capacity": 3072,
        "inner_solve_interval": 1,
    }, directory)
    if result["outer_updates_before"] != result["outer_updates_after"]:
        raise ValueError(f"{directory}: checkpoint was updated during evaluation.")

    episodes = result["episodes"]
    by_seed = {row["seed"]: row for row in episodes}
    if len(episodes) != count or set(by_seed) != set(ENVIRONMENT_SEEDS):
        raise ValueError(f"{directory}: missing or duplicate environment seeds.")
    for seed, row in by_seed.items():
        _require_fields(row, {
            "solver_seed": solver_seed(CONTROLLER_SEED, "episode", seed),
            "length": EPISODE_LENGTH,
        }, f"{directory}, environment seed {seed}")
        _require_fields(row["model_metrics"], workload, f"{directory}, environment seed {seed}")
        if ("episode_index" in row or not _valid_digest(row.get("initial_observation_sha256"))
                or not math.isfinite(row["return"])):
            raise ValueError(f"{directory}: invalid observation or return for environment seed {seed}.")
    calculated_mean = statistics.fmean(row["return"] for row in episodes)
    for report in (receipt["return"], result["return"]):
        if report["count"] != count or not math.isclose(report["mean"], calculated_mean, abs_tol=1e-9):
            raise ValueError(f"{directory}: reported mean differs from the completed episodes.")
    return receipt, by_seed


def _episode_contrasts(returns):
    a4_taper = returns["a4/taper"] - returns["a4/uniform"]
    a1_taper = returns["a1/taper"] - returns["a1/uniform"]
    return dict(zip(CONTRASTS, (
        a4_taper,
        a1_taper,
        a4_taper - a1_taper,
        returns["a4/discount"] - returns["a4/uniform"],
        returns["a4/taper"] - returns["a4/discount"],
    )))


def _summarize_training_seed(root, training_seed, checkpoint, matrix_digest):
    receipts, arms = {}, {}
    for setting in SETTINGS:
        receipts[setting], arms[setting] = _read_result(root, training_seed, setting, checkpoint, matrix_digest)
    first = SETTINGS[0]
    for setting in SETTINGS[1:]:
        _require_fields(receipts[setting], {"source_run": receipts[first]["source_run"]}, setting)
        validate_paired_starts(list(arms[first].values()), list(arms[setting].values()))
    episodes = []
    for seed in ENVIRONMENT_SEEDS:
        returns = {setting: arms[setting][seed]["return"] for setting in SETTINGS}
        anchor = arms[first][seed]
        episodes.append({
            "environment_seed": seed,
            "solver_seed": anchor["solver_seed"],
            "initial_observation_sha256": anchor["initial_observation_sha256"],
            "returns": returns,
            "paired_contrasts": _episode_contrasts(returns),
        })
    return {
        "training_seed": training_seed,
        "source_run": receipts[first]["source_run"],
        "checkpoint": checkpoint["checkpoint"],
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "metadata_sha256": checkpoint["metadata_sha256"],
        "gpu": receipts[first]["gpu"],
        "arm_mean_returns": {arm: statistics.fmean(row["returns"][arm] for row in episodes)
                             for arm in SETTINGS},
        "mean_paired_contrasts": {contrast: statistics.fmean(row["paired_contrasts"][contrast]
                                                            for row in episodes)
                                 for contrast in CONTRASTS},
        "episodes": episodes,
    }


def _across_training_seeds(values):
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values),
        "training_seed_values": dict(zip(TRAINING_SEEDS, values)),
    }


def summarize(root):
    checkpoints = _checkpoint_rows(root)
    matrix_digest = _file_digest(MATRIX)
    seeds = [_summarize_training_seed(root, seed, checkpoints[seed], matrix_digest)
             for seed in TRAINING_SEEDS]
    if len({row["source_run"] for row in seeds}) != len(seeds):
        raise ValueError("Expected separate training runs for all three training seeds.")
    report = {
        "schema_version": 1,
        "checkpoint_step": CHECKPOINT_STEP,
        "matrix_sha256": matrix_digest,
        "primary_contrast": "a4_taper_minus_uniform",
        "training_replications": len(seeds),
        "evaluation_episodes_per_arm_per_training_seed": len(ENVIRONMENT_SEEDS),
        "aggregation": "Equal weight to each mean over the paired evaluation environment seeds.",
        "across_training_seeds": {
            "arm_mean_returns": {arm: _across_training_seeds([row["arm_mean_returns"][arm] for row in seeds])
                                 for arm in SETTINGS},
            "paired_contrasts": {name: _across_training_seeds([row["mean_paired_contrasts"][name] for row in seeds])
                                 for name in CONTRASTS},
        },
        "per_training_seed": seeds,
    }
    _atomic_json(root / "episode-comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)


if __name__ == "__main__":
    main()
