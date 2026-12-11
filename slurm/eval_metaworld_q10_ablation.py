"""Evaluate one AMBI planner ablation at a final Meta-World Q10 checkpoint."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from evaluate_ambi_checkpoint import _file_sha256, _outer_state_digest, _write_output_atomic
from render_checkpoint import _initialize_model, _seed_controller
from slurm.eval_metaworld_assembly import EVAL_SEED, evaluation_config, rollout
from utils.checkpoint_context import load_checkpoint_context
from utils.core import build_env


TASKS = ("assembly", "hand-insert", "push", "stick-pull")
TRAINING_SEEDS = (55, 56, 57)
CHECKPOINT_STEP = 1_000_000
# J, critic updates per round, actor updates per round.
SETTINGS = {
    **{f"j{j}": (j, 16, 4) for j in (0, 1, 2, 4, 6, 8, 10, 12)},
    **{f"c{c}": (8, c, 4) for c in (0, 4, 8, 12)},
    **{f"a{a}": (8, 16, a) for a in (1, 2, 6, 8)},
}
TRAINED_PROFILE = {
    "inner_rounds": 8,
    "inner_critic_updates_per_round": 16,
    "inner_actor_updates_per_round": 4,
    "inner_rollout_horizon": 3,
    "inner_rollouts_per_round": 128,
    "inner_replay_capacity": 3072,
    "inner_solve_interval": 1,
    "inner_update_timing": "round",
    "inner_actor_initialization": "prior",
    "inner_critic_initialization": "prior",
    "inner_actor_scope": "action",
    "inner_critic_scope": "action",
    "inner_replay_scope": "action",
    "inner_actor_optimizer_scope": "action",
    "inner_critic_optimizer_scope": "action",
    "outer_q_actor_reduction": "mean_all",
    "outer_q_target_reduction": "min_all",
    "compile": True,
    "compile_strict": True,
    "critic_ensemble_backend": "vmap",
}


def workload(setting):
    rounds, critic, actor = SETTINGS[setting]
    horizon = TRAINED_PROFILE["inner_rollout_horizon"]
    population = TRAINED_PROFILE["inner_rollouts_per_round"]
    return {
        "rounds": rounds,
        "critic_updates_per_round": critic,
        "actor_updates_per_round": actor,
        "horizon": horizon,
        "rollouts_per_round": population,
        # The historical reference already fits in its trained capacity.
        "replay_capacity": 5120 if rounds > 8 else TRAINED_PROFILE["inner_replay_capacity"],
        "model_steps_per_decision": rounds * population * horizon,
        "critic_updates_per_decision": rounds * critic,
        "actor_updates_per_decision": rounds * actor,
    }


def checkpoint_config(context, task, training_seed):
    run, experiment = evaluation_config(context, training_seed, 10, task=task)
    params = run["alg_params"]
    for key, expected in TRAINED_PROFILE.items():
        if params.get(key) != expected:
            raise ValueError(f"Expected saved {key}={expected!r}, got {params.get(key)!r}.")
    return run, experiment


def configure_workload(params, selected):
    params.update(
        inner_rounds=selected["rounds"],
        inner_critic_updates_per_round=selected["critic_updates_per_round"],
        inner_actor_updates_per_round=selected["actor_updates_per_round"],
        inner_replay_capacity=selected["replay_capacity"],
    )


def verify_decision(metrics, *, selected):
    expected = {
        "inner_active": int(selected["rounds"] > 0),
        "inner_rounds": selected["rounds"],
        "inner_model_steps": selected["model_steps_per_decision"],
        "inner_critic_optimizer_steps": selected["critic_updates_per_decision"],
        "inner_actor_optimizer_steps": selected["actor_updates_per_decision"],
        "inner_temperature_optimizer_steps": 0,
        "inner_compile_fallback": 0,
    }
    for key, value in expected.items():
        measured = metrics.get(key)
        if measured != value:
            raise RuntimeError(f"Expected {key}={value} at each decision, got {measured!r}.")


def validate_runtime(model, params):
    cfg = model.cfg
    preserved = {
        **{key: params[key] for key in TRAINED_PROFILE},
        "inner_q_actor_reduction": "mean_all",
        "inner_q_target_reduction": "min_all",
        "num_q": 10,
        "q_pair_size": 10,
        "inner_cuda_graph": False,
    }
    for key, expected in preserved.items():
        actual = getattr(cfg, key)
        if actual != expected:
            raise RuntimeError(f"Expected resolved {key}={expected!r}, got {actual!r}.")
    if model.agent.model.q_backend.pair_size != 10:
        raise RuntimeError("Q10 ablations must resolve all ten trained critic heads.")


def evaluate(args, run, experiment, selected):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    _seed_controller(EVAL_SEED)
    env = build_env(run, experiment, render_mode=None)
    model = None
    try:
        model = _initialize_model(args.checkpoint, run, experiment, env, "ambi_tdmpc2")
        validate_runtime(model, run["alg_params"])
        # The SAC engine with J=0 takes its native prior-only path.
        model.agent.inner_engine.eval_execution_action = "mean"
        before = _outer_state_digest(model)
        episodes = rollout(
            model, env, smoke=args.smoke, verify_decision=partial(verify_decision, selected=selected),
        )
        if _outer_state_digest(model) != before:
            raise RuntimeError("Evaluation mutated the frozen outer learner.")
    finally:
        try:
            if model is not None:
                model.close()
        finally:
            env.close()
    return before, episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-settings", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--training-seed", type=int, choices=TRAINING_SEEDS)
    parser.add_argument("--source-run")
    parser.add_argument("--setting", choices=SETTINGS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    all_workloads = {setting: workload(setting) for setting in SETTINGS}
    if args.list_settings:
        print(json.dumps(all_workloads, indent=2))
        return
    for field in ("task", "checkpoint", "checkpoint_sha256", "metadata_sha256", "training_seed", "source_run"):
        if getattr(args, field) is None:
            parser.error(f"--{field.replace('_', '-')} is required")
    if not args.preflight and (args.setting is None or args.output is None):
        parser.error("--setting and --output are required for an evaluation")
    if args.output is not None and args.output.exists():
        raise FileExistsError(args.output)
    os.environ["WANDB_MODE"] = "disabled"
    context = load_checkpoint_context(args.checkpoint)
    if (
        _file_sha256(args.checkpoint) != args.checkpoint_sha256
        or _file_sha256(context.source) != args.metadata_sha256
    ):
        raise ValueError("Meta-World checkpoint or metadata hash differs from the manifest.")
    run, experiment = checkpoint_config(context, args.task, args.training_seed)
    identity = {
        "task": f"mw-{args.task}",
        "training_seed": args.training_seed,
        "source_run": args.source_run,
        "checkpoint_step": CHECKPOINT_STEP,
        "checkpoint_sha256": args.checkpoint_sha256,
        "metadata_sha256": args.metadata_sha256,
    }
    if args.preflight:
        print(json.dumps({**identity, "workloads": all_workloads}, indent=2))
        return
    selected = all_workloads[args.setting]
    configure_workload(run["alg_params"], selected)
    before, episodes = evaluate(args, run, experiment, selected)
    result = {
        **identity,
        "controller_seed": EVAL_SEED,
        "environment_seed": EVAL_SEED,
        "setting": args.setting,
        "stage": "smoke" if args.smoke else "full",
        "execution_action": "mean",
        "selected_heads": 10,
        "trained_heads": 10,
        "inner_q_actor_reduction": "mean_all",
        "inner_q_target_reduction": "min_all",
        "outer_state_sha256": before,
        "gpu": torch.cuda.get_device_name(),
        "critic_ensemble_backend": "vmap",
        "torch_compile": True,
        "torch_compile_strict": True,
        "inner_cuda_graph": False,
        "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        "workload": selected,
        "verified_decisions": sum(ep["decisions"] for ep in episodes),
        "episodes": episodes,
        "success_rate": None if args.smoke else sum(ep["success"] for ep in episodes) / len(episodes),
        "mean_return": sum(ep["return"] for ep in episodes) / len(episodes),
    }
    _write_output_atomic(args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", overwrite=False)


if __name__ == "__main__":
    main()
