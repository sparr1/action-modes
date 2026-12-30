"""Run one setting from a frozen-checkpoint DMControl ablation."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.ambi_research import load_preset_matrix, resolve_preset
from utils.checkpoint_context import load_checkpoint_context
from utils.evaluation_episodes import consecutive_protocol, validate_consecutive_episodes
from utils.eval_series import _atomic_json, _file_digest


MATRIX = ROOT / "configs/research/ambi_humanoid_walk_posttanh_1m_ablations.json"
DOG_TROT_MATRIX = ROOT / "configs/research/ambi_dog_trot_posttanh_ablations.json"
DOG_TROT_FACTORIAL_MATRIX = ROOT / "configs/research/ambi_dog_trot_posttanh_1m_factorial_ablations.json"
DOG_TROT_FACTORIAL_GRID_MATRIX = ROOT / "configs/research/ambi_dog_trot_posttanh_1m_factorial_grid.json"
WALK_FACTORIAL_GRID_MATRIX = ROOT / "configs/research/ambi_humanoid_walk_posttanh_1m_factorial_grid.json"
WALK_Q10_GRID_MATRIX = ROOT / "configs/research/ambi_humanoid_walk_q10_1m_factorial_grid.json"
Q10_LORA_RANK_MATRIX = ROOT / "configs/research/ambi_humanoid_q10_critic_lora_rank.json"
WALK_ROLLOUT_SWEEP_MATRIX = ROOT / "configs/research/ambi_humanoid_walk_posttanh_1m_rollout_sweep.json"
WALK_GRID_CHECKPOINTS = {
    55: (
        "rwgao_b-brown-university/ambi/fc7c433ab4734a5aa7eb1717e2165969",
        "9ad07194115f4b2102b255cff6b1a966e31b23648117c0aa745ca62998d4d8ac",
        "fcd46d20b62b4029edff8fe56169e59a157d60115955aa771c3ba754984d4105",
    ),
    56: (
        "rwgao_b-brown-university/ambi/a467762dcbbf4bd9ba4372593ac40747",
        "651c3ef902e5e781ab115231470a8e8679ccf8912feab5febd8c2db7aae516b4",
        "8fc84088f71a7aa57175c5c6d9a9624cd7b3bb92fce1285f09e929dc2087deca",
    ),
    57: (
        "rwgao_b-brown-university/ambi/c257a9e27503429aaebd4d95536712bf",
        "324e436414862aab9f85dbd2325570524ba49ecefca246b01f6d2df39a84d197",
        "c4cb7e4725b0c5cfc6007a0889980953e82cbf5b60fbf2da94e5f748f9b6150f",
    ),
}
GRAPH = "frozen_mean_cuda_graph_v1"
STEP = 1_000_000
WALK_Q10_GRID_STEPS = (300_000, STEP)
Q10_LORA_RANK_STEPS = {"humanoid-walk": (300_000, 500_000), "humanoid-run": (STEP,)}
HUMANOID_TASKS = ("humanoid-walk", "humanoid-run", "humanoid-stand")
DMC_POSTTANH_TASKS = (*HUMANOID_TASKS, "dog-walk", "dog-trot", "dog-run", "dog-stand")
CAMPAIGNS = {
    "humanoid-walk": (MATRIX, "ambi_inner_entropy_posttanh_outer_adapt", (STEP,)),
    "dog-trot": (DOG_TROT_MATRIX, "ambi_posttanh_outer_adapt_dog_trot", (500_000, STEP)),
}
Q10_CRITIC_PROFILE = {
    "num_q": 10,
    "q_pair_size": 10,
    "q_representation": "distributional",
    "outer_q_actor_reduction": "mean_all",
    "outer_q_target_reduction": "min_all",
    "inner_q_actor_reduction": "mean_all",
    "inner_q_target_reduction": "min_all",
}
Q10_LORA_INHERITED = {
    "ent_coef": 0.0021,
    "mppi_terminal_q_reduction": "min_all",
    "inner_actor_scope": "action",
    "inner_critic_scope": "action",
    "inner_critic_target_initialization": "online",
}
Q10_TRAINING_PROFILE = {
    **Q10_CRITIC_PROFILE,
    "outer_actor_entropy_mode": "squashed",
    "inner_actor_entropy_mode": "squashed",
    "inner_operator": "sac",
    "inner_finite_horizon": True,
    "inner_behavior_action": "policy_sample",
    "inner_batch_size": 256,
    "inner_replay_capacity": 3072,
    "inner_replay_sampling": "with_replacement",
    "inner_critic_updates_per_round": 16,
    "inner_actor_updates_per_round": 4,
    "inner_solve_interval": 1,
}


def _load_checked_checkpoint(checkpoint, checkpoint_sha256, metadata_sha256):
    context = load_checkpoint_context(checkpoint)
    if _file_digest(checkpoint) != checkpoint_sha256 or _file_digest(context.source) != metadata_sha256:
        raise ValueError("Checkpoint or sidecar SHA-256 differs from the verified source.")
    return context


def validate_checkpoint(
    checkpoint, checkpoint_sha256, metadata_sha256, *, task="humanoid-walk", step=STEP, training_seed=55,
):
    _, run_name, allowed_steps = CAMPAIGNS[task]
    if step not in allowed_steps:
        raise ValueError(f"Unsupported {task} ablation checkpoint step: {step}.")
    if training_seed != 55:
        if task != "humanoid-walk" or training_seed not in WALK_GRID_CHECKPOINTS:
            raise ValueError(f"Unsupported {task} training seed: {training_seed}.")
        run_name = f"{run_name}_seed{training_seed}"
    context = _load_checked_checkpoint(checkpoint, checkpoint_sha256, metadata_sha256)
    run = context.trial_run_params
    env = context.experiment_params["env_params"]
    parameters = run["alg_params"]
    if (context.metadata["checkpoint"]["step"] != step
            or run["name"] != run_name
            or run["seed"] != training_seed
            or run["env"] != "DMControl-v0"
            or env.get("task") != task or env.get("obs", "state") != "state"
            or parameters.get("train_unroll_horizon") != 3):
        raise ValueError(f"Expected the seed-{training_seed} post-tanh sampled {task} state checkpoint at {step:,}.")
    return context


def validate_dmc_posttanh_checkpoint(
    checkpoint, checkpoint_sha256, metadata_sha256, *, task, training_seed, q10=False, step=STEP,
):
    allowed_steps = (STEP,)
    if q10 and task == "humanoid-walk":
        allowed_steps = WALK_Q10_GRID_STEPS + Q10_LORA_RANK_STEPS[task]
    if step not in allowed_steps:
        raise ValueError(f"Unsupported {task} ablation checkpoint step: {step}.")
    context = _load_checked_checkpoint(checkpoint, checkpoint_sha256, metadata_sha256)
    run = context.trial_run_params
    env = context.experiment_params["env_params"]
    parameters = run["alg_params"]
    name = run.get("name", "")
    preset = "Q10 actor mean / target min" if q10 else "post-tanh sampled"
    matching_name = "mrsq_q10" in name if q10 else "posttanh" in name and "outer_adapt" in name
    if (context.metadata["checkpoint"]["step"] != step
            or run.get("seed") != training_seed
            or run["env"] != "DMControl-v0" or run["alg"] != "AMBITDMPC2/AMBITDMPC2"
            or env.get("task") != task or env.get("obs", "state") != "state"
            or parameters.get("obs", "state") != "state"
            or not matching_name
            or parameters.get("inner_execution_action") != "policy_sample"
            or parameters.get("num_q") != (10 if q10 else 5) or parameters.get("train_unroll_horizon") != 3
            or parameters.get("inner_rounds") != 8 or parameters.get("inner_rollout_horizon") != 3
            or parameters.get("inner_rollouts_per_round") != 128):
        raise ValueError(f"Expected the seed-{training_seed} {preset} {task} state checkpoint at {step:,}.")
    if q10:
        for key, expected in Q10_TRAINING_PROFILE.items():
            if parameters.get(key) != expected:
                raise ValueError(f"Expected the saved Q10 {key}={expected!r}; got {parameters.get(key)!r}.")
    return context


def expected_workload(parameters):
    if parameters.get("inner_operator") == "none":
        return {
            "inner_rounds": 0, "inner_model_steps": 0, "inner_critic_optimizer_steps": 0,
            "inner_actor_optimizer_steps": 0, "inner_compile_fallback": 0,
        }
    rounds = parameters["inner_rounds"]
    return {
        "inner_rounds": rounds,
        "inner_model_steps": rounds * parameters["inner_rollout_horizon"] * parameters["inner_rollouts_per_round"],
        "inner_critic_optimizer_steps": rounds * parameters["inner_critic_updates_per_round"],
        "inner_actor_optimizer_steps": rounds * parameters["inner_actor_updates_per_round"],
        "inner_cuda_graph_used": 1,
        "inner_compile_fallback": 0,
    }


def validate_result(payload, resolved, checkpoint_sha256, sampling, max_steps, *, matrix_path=MATRIX):
    result, = payload["results"]
    parameters = resolved["algorithm_config"]["alg_params"]
    expects_graph = parameters["inner_operator"] == "sac"
    if (payload["checkpoint_sha256"] != checkpoint_sha256
            or payload["matrix_sha256"] != _file_digest(matrix_path)
            or not payload["deterministic_execution"]
            or result["selector"] != resolved["selector"]
            or result["execution_action"] != "mean"
            or not result["outer_state_unchanged"]
            or result["outer_updates_before"] != result["outer_updates_after"]):
        raise ValueError("Frozen ablation source, setting, execution, or outer state did not match.")
    if (result["controller_seed"] != resolved["evaluation"]["controller_seed"]
            or result["episode_sampling"] != sampling):
        raise ValueError("Episode stream differs from the requested consecutive protocol.")
    episodes = result["episodes"]
    validate_consecutive_episodes(episodes, sampling, result["controller_seed"])
    if any(episode["length"] != max_steps or not math.isfinite(episode["return"]) for episode in episodes):
        raise ValueError("Missing decisions or non-finite episode return.")
    decisions = max_steps * sampling["num_episodes"]
    config = result["resolved_config"]
    if parameters.get("num_q") == 10:
        if (result["critic_spec"]["num_q"] != 10
                or any(config.get(key) != expected for key, expected in Q10_CRITIC_PROFILE.items())):
            raise ValueError("Evaluation must preserve all ten trained critic heads and Q10 reductions.")
    if expects_graph:
        if (result.get("execution_backend") != GRAPH or result.get("graph_replays") != decisions
                or config["critic_ensemble_backend"] != "vmap"
                or not config["compile"] or not config["compile_strict"]
                or config["inner_replay_capacity"] != parameters["inner_replay_capacity"]
                or config["inner_solve_interval"] != 1):
            raise ValueError("Expected one strict compiled vmap graph replay per decision with action-local replay.")
        if matrix_path in (WALK_Q10_GRID_MATRIX, Q10_LORA_RANK_MATRIX):
            for key in ("inner_rounds", "inner_rollout_horizon", "inner_rollouts_per_round", "inner_batch_size",
                        "inner_critic_updates_per_round", "inner_actor_updates_per_round", "inner_cuda_graph"):
                if config.get(key) != parameters[key]:
                    raise ValueError(f"Q10 ablation mismatch for {key}.")
        if matrix_path == Q10_LORA_RANK_MATRIX:
            for key in ("inner_actor_adaptation", "inner_critic_adaptation", "inner_critic_execution",
                        "inner_critic_lora_rank", "inner_critic_lora_layers", "inner_critic_lora_scale",
                        "inner_critic_lora_weight_decay", "inner_temperature_mode", "inner_actor_lr",
                        "inner_critic_lr", "inner_critic_target_tau", "inner_critic_target_update_interval",
                        "inner_replay_sampling", "inner_replay_scope", "wandb", "wandb_mode"):
                if config.get(key) != parameters[key]:
                    raise ValueError(f"Q10 LoRA rank mismatch for {key}.")
            for key, expected in Q10_LORA_INHERITED.items():
                if config.get(key) != expected:
                    raise ValueError(f"Q10 LoRA rank requires {key}={expected!r}.")
    elif result.get("graph_replays", 0) or config["inner_operator"] != "none":
        raise ValueError("J0 must execute only the frozen policy prior.")
    workload = expected_workload(parameters)
    if matrix_path == Q10_LORA_RANK_MATRIX:
        # Each Humanoid head trains two rank-r projections (533→512, 512→512),
        # two biases with LayerNorm, and the 101-bin output layer.
        rank = parameters["inner_critic_lora_rank"]
        workload.update(
            inner_critic_trainable_params=10 * (rank * (533 + 3 * 512) + 6 * 512 + 513 * 101),
            inner_actor_trainable_params=548_906,
            inner_critic_target_updates=workload["inner_critic_optimizer_steps"],
            inner_temperature_optimizer_steps=0,
            inner_replay_draws=parameters["inner_batch_size"] * (
                workload["inner_critic_optimizer_steps"] + workload["inner_actor_optimizer_steps"]
            ),
        )
    for episode in episodes:
        metrics = episode["model_metrics"]
        if matrix_path == Q10_LORA_RANK_MATRIX and not math.isclose(
            metrics.get("inner_alpha", math.nan), config["ent_coef"], rel_tol=1e-6,
        ):
            raise ValueError("Expected inner_alpha to match the inherited Q10 entropy coefficient.")
        for key, expected in workload.items():
            if metrics.get(key) != expected:
                raise ValueError(f"Unexpected workload in episode {episode['episode_index']} for {key}: "
                                 f"{metrics.get(key)!r}, expected {expected}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-settings", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Verify checkpoint provenance without CUDA.")
    parser.add_argument("--task", choices=DMC_POSTTANH_TASKS, default="humanoid-walk")
    parser.add_argument("--checkpoint-step", type=int, default=STEP)
    factorial = parser.add_mutually_exclusive_group()
    factorial.add_argument("--factorial", action="store_true", help="Select the four 1M Dog Trot factorial settings.")
    factorial.add_argument("--factorial-grid", action="store_true", help="Select the 16 new 1M Dog Trot grid settings.")
    factorial.add_argument("--walk-factorial-grid", action="store_true", help="Select the 27 1M Humanoid Walk grid settings.")
    factorial.add_argument("--walk-q10-grid", action="store_true",
                           help="Select 36 Humanoid Walk Q10 settings at 1000000 (default) or 300000 decisions.")
    factorial.add_argument("--walk-rollout-sweep", action="store_true", help="Select the 1M Humanoid Walk rollout sweep.")
    factorial.add_argument("--dmc-posttanh-sweep", action="store_true", help="Select the 16 one-axis settings for a 1M DMC checkpoint.")
    factorial.add_argument("--dmc-posttanh-horizon", action="store_true", help="Select H1/H3/H5 for a final Humanoid checkpoint.")
    factorial.add_argument("--dmc-q10-sweep", action="store_true", help="Select the 16 one-axis settings for a final DMC Q10 checkpoint.")
    factorial.add_argument("--dmc-q10-lora-rank", action="store_true",
                           help="Select four critic LoRA ranks at 300k or 500k for Humanoid Walk or 1M for Humanoid Run.")
    factorial.add_argument("--dmc-q10-horizon", action="store_true", help="Select H1/H3/H5 for a final Humanoid Q10 checkpoint.")
    parser.add_argument("--training-seed", type=int, choices=WALK_GRID_CHECKPOINTS, help="Select checkpoint seed 55, 56 or 57.")
    parser.add_argument("--source-run", help="Verified entity/project/run_id for the DMC checkpoint.")
    parser.add_argument("--setting")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--gpu-type", help="Exact torch.cuda.get_device_name() shared by all settings.")
    parser.add_argument("--output", type=Path, help="A new, setting-owned output directory.")
    parser.add_argument("--smoke", action="store_true", help="Run two 8-decision episodes instead of the paper protocol.")
    args = parser.parse_args(argv)
    dog_factorial = args.factorial or args.factorial_grid
    walk_sweep = args.walk_factorial_grid or args.walk_rollout_sweep
    dmc_horizon = args.dmc_posttanh_horizon or args.dmc_q10_horizon
    dmc_q10 = args.dmc_q10_sweep or args.dmc_q10_horizon or args.walk_q10_grid or args.dmc_q10_lora_rank
    dmc_sweep = args.dmc_posttanh_sweep or dmc_q10 or dmc_horizon
    if args.walk_q10_grid and args.task != "humanoid-walk":
        parser.error("--walk-q10-grid requires --task humanoid-walk.")
    if dmc_horizon and args.task not in HUMANOID_TASKS:
        flag = "--dmc-q10-horizon" if dmc_q10 else "--dmc-posttanh-horizon"
        parser.error(f"{flag} requires a Humanoid task.")
    if args.task not in CAMPAIGNS and not dmc_sweep:
        parser.error(f"--task {args.task} requires a DMC post-tanh sweep.")
    if args.source_run is not None and not dmc_sweep:
        parser.error("--source-run requires a DMC post-tanh sweep.")
    if dog_factorial and (args.task != "dog-trot" or args.checkpoint_step != STEP):
        parser.error("Dog Trot factorial settings require --task dog-trot and the 1000000 checkpoint.")
    if args.dmc_q10_lora_rank:
        if args.checkpoint_step not in Q10_LORA_RANK_STEPS.get(args.task, ()):
            parser.error("--dmc-q10-lora-rank requires humanoid-walk at 300000 or 500000, or humanoid-run at 1000000.")
        matrix_path = Q10_LORA_RANK_MATRIX
    elif args.walk_q10_grid:
        if args.checkpoint_step not in WALK_Q10_GRID_STEPS:
            parser.error("--walk-q10-grid requires the 300000 or 1000000 checkpoint.")
        matrix_path = WALK_Q10_GRID_MATRIX
    elif dmc_sweep:
        if args.checkpoint_step != STEP:
            parser.error("The DMC post-tanh sweep requires the 1000000 checkpoint.")
        matrix_path = MATRIX
    elif walk_sweep:
        if args.task != "humanoid-walk" or args.checkpoint_step != STEP or args.training_seed is None:
            parser.error("Humanoid Walk sweeps require --task humanoid-walk, the 1000000 checkpoint and --training-seed.")
        matrix_path = WALK_ROLLOUT_SWEEP_MATRIX if args.walk_rollout_sweep else WALK_FACTORIAL_GRID_MATRIX
    elif args.training_seed is not None:
        parser.error("--training-seed requires a Walk sweep or a DMC post-tanh sweep.")
    elif args.factorial_grid:
        matrix_path = DOG_TROT_FACTORIAL_GRID_MATRIX
    elif args.factorial:
        matrix_path = DOG_TROT_FACTORIAL_MATRIX
    else:
        matrix_path = CAMPAIGNS[args.task][0]
    matrix = load_preset_matrix(matrix_path)
    if dmc_horizon:
        reference = matrix["comparisons"]["ablation"]["reference"]
        settings = ["h1", reference, "h5"]
    elif dog_factorial or walk_sweep or args.walk_q10_grid or args.dmc_q10_lora_rank:
        settings = [selector.split("/", 1)[1] for selector in matrix["evaluation"]["default_presets"]]
    else:
        settings = list(matrix["comparisons"]["ablation"]["variants"])
        if dmc_sweep:
            settings = [setting for setting in settings if setting[0] in "jca"]
    if args.list_settings:
        print("\n".join(settings))
        return
    if not all((args.checkpoint, args.checkpoint_sha256, args.metadata_sha256)):
        parser.error("Provide --checkpoint, --checkpoint-sha256 and --metadata-sha256.")
    if dog_factorial and args.checkpoint_sha256 != matrix["checkpoint_contract"]["sha256"]:
        parser.error("Checkpoint SHA-256 must match the pinned Dog Trot factorial checkpoint.")
    seed = 55
    seed_info = {}
    if dmc_sweep:
        if args.training_seed is None or not re.fullmatch(r"[\w-]+/[\w-]+/[\w-]+", args.source_run or ""):
            parser.error("The DMC post-tanh sweep requires --training-seed and --source-run entity/project/run_id.")
        seed = args.training_seed
        source_run = args.source_run
        seed_info = {"training_seed": seed, "task": args.task}
        context = validate_dmc_posttanh_checkpoint(
            args.checkpoint, args.checkpoint_sha256, args.metadata_sha256,
            task=args.task, training_seed=seed, q10=dmc_q10, step=args.checkpoint_step,
        )
        if args.dmc_q10_lora_rank:
            for key, expected in Q10_LORA_INHERITED.items():
                if context.trial_run_params["alg_params"].get(key) != expected:
                    raise ValueError(f"Expected the saved Q10 {key}={expected!r}.")
    elif walk_sweep:
        seed = args.training_seed
        source_run, weight_hash, sidecar_hash = WALK_GRID_CHECKPOINTS[seed]
        if (args.checkpoint_sha256, args.metadata_sha256) != (weight_hash, sidecar_hash):
            parser.error("Weights and sidecar SHA-256 must match the selected Humanoid Walk grid seed.")
        seed_info["training_seed"] = seed
    else:
        source_run = matrix["source_run"]
    if not dmc_sweep:
        context = validate_checkpoint(
            args.checkpoint, args.checkpoint_sha256, args.metadata_sha256,
            task=args.task, step=args.checkpoint_step, training_seed=seed,
        )
    if args.preflight:
        for setting in settings:
            resolve_preset(matrix_path, f"ablation/{setting}", matrix=matrix, checkpoint_context=context)
        print(json.dumps({"checkpoint_step": args.checkpoint_step, "settings": settings, "source_run": source_run, **seed_info}))
        return
    if not all((args.setting, args.gpu_type, args.output)):
        parser.error("Provide --setting, --gpu-type and --output for evaluation.")
    if args.setting not in settings:
        parser.error(f"--setting must be one of {', '.join(settings)} for {args.task}.")
    if os.environ.get("WANDB_MODE") != "disabled":
        raise ValueError("Set WANDB_MODE=disabled for the ablation workers.")

    import torch
    from evaluate_ambi_checkpoint import evaluate_matrix

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != args.gpu_type:
        raise ValueError(f"Expected a CUDA device of type {args.gpu_type!r}.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    selector = f"ablation/{args.setting}"
    resolved = resolve_preset(matrix_path, selector, matrix=matrix, checkpoint_context=context)
    evaluation = resolved["evaluation"]
    max_steps = 8 if args.smoke else evaluation["max_steps"]
    count = 2 if args.smoke else evaluation["num_episodes"]
    sampling = consecutive_protocol({**evaluation, "num_episodes": count})
    args.output.mkdir(parents=True, exist_ok=False)
    payload = evaluate_matrix(
        matrix_path, args.checkpoint, selectors=[selector], num_episodes=count, max_steps=max_steps,
        device="cuda", bundle_dir=args.output / "bundle", source_run=source_run, stage_results=False,
    )
    validate_result(payload, resolved, args.checkpoint_sha256, sampling, max_steps, matrix_path=matrix_path)
    _atomic_json(args.output / "results.json", payload)
    receipt = {
        "setting": args.setting, "source_run": source_run, "checkpoint_step": args.checkpoint_step, **seed_info,
        "checkpoint_sha256": args.checkpoint_sha256, "metadata_sha256": args.metadata_sha256,
        "matrix_sha256": payload["matrix_sha256"], "gpu": torch.cuda.get_device_name(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "smoke": args.smoke, "workload": expected_workload(resolved["algorithm_config"]["alg_params"]),
        "episodes": count, "decisions": max_steps * count, "return": payload["results"][0]["return"],
    }
    _atomic_json(args.output / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
