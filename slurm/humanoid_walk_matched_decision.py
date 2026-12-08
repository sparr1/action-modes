"""Measure the effect of four extra refinement rounds at a single decision."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_ambi_checkpoint import (
    _close_resources,
    _initialize_frozen_model,
    _make_env,
    _outer_state_digest,
    _seed_spaces,
)
from RL.tdmpc2_core.frozen_graph import FrozenGraphController
from slurm.humanoid_walk_ablation import (
    GRAPH,
    MATRIX,
    STEP,
    WALK_GRID_CHECKPOINTS,
    expected_workload,
    validate_dmc_posttanh_checkpoint,
)
from utils.ambi_benchmark import atomic_json, solver_seed
from utils.ambi_real_calibration import (
    SimulatorSnapshot,
    capture_simulator_snapshot,
    restore_simulator_snapshot,
)
from utils.ambi_research import resolve_preset
from utils.eval_series import _file_digest


EPISODES = 10
DECISIONS = (25, 75, 150, 250, 350, 450)
EPISODE_LENGTH = 500
EVAL_SEED = 55
FIRST_ACTION_ROUNDS = (4, 8)
CONTINUATION_ROUNDS = 8
PREFIX_LENGTHS = (25, 50)
SMOKE_DECISIONS = (25, 495)
PROTOCOL = "humanoid-walk-matched-first-action-v1"


def protocol(smoke):
    return {
        "name": PROTOCOL,
        "smoke": smoke,
        "environment_seed": EVAL_SEED,
        "controller_seed": EVAL_SEED,
        "source_sampling": "consecutive",
        "source_episodes": 1 if smoke else EPISODES,
        "source_rounds": CONTINUATION_ROUNDS,
        "max_episode_decisions": EPISODE_LENGTH,
        "decision_indices": list(SMOKE_DECISIONS if smoke else DECISIONS),
        "first_action_rounds": list(FIRST_ACTION_ROUNDS),
        "continuation_rounds": CONTINUATION_ROUNDS,
        "continuation_ends_at_native_cutoff": not smoke,
        "prefix_lengths": list(PREFIX_LENGTHS),
        "execution_action": "mean",
        "execution_backend": GRAPH,
        "controller_rng": "shared root-local seeds with separate first-action and continuation streams",
    }


def observation_digest(observation):
    array = np.ascontiguousarray(observation)
    header = json.dumps({"shape": array.shape, "dtype": str(array.dtype)}, sort_keys=True).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def controller_seeds(episode_index, decision_index):
    first = solver_seed(EVAL_SEED, PROTOCOL, episode_index, decision_index, "first-action")
    continuation = solver_seed(EVAL_SEED, PROTOCOL, episode_index, decision_index, "continuation")
    if first == continuation:
        raise RuntimeError("First-action and continuation controller seeds collided.")
    return first, continuation


def graph_action(controller, observation, workload, *, episode_start=False):
    previous_calls = controller.runner.calls
    action, _ = controller.model.predict(
        observation, deterministic=True, episode_start=episode_start, collect_diagnostics=False,
    )
    metrics = controller.model.agent.last_inner_metrics
    if controller.runner.calls != previous_calls + 1 or any(metrics.get(k) != v for k, v in workload.items()):
        raise RuntimeError("Decision did not use the expected compiled graph workload.")
    if not np.isfinite(action).all():
        raise RuntimeError("Controller produced a nonfinite action.")
    return action


def step_finite(env, action, expected_terminal):
    observation, reward, terminated, truncated, _ = env.step(action)
    if terminated or bool(truncated) != expected_terminal or not math.isfinite(reward):
        raise RuntimeError("Expected a finite reward and native truncation exactly at decision 500.")
    return observation, float(reward)


def collect_bank(env, controller, observation, workload, settings):
    """Collect a consecutive source stream without doing branch work in that stream."""
    episodes = []
    controller.reset_episode(EVAL_SEED)
    selected = set(settings["decision_indices"])
    for episode_index in range(settings["source_episodes"]):
        if episode_index:
            observation, _ = env.reset()
        initial_observation_sha256 = observation_digest(observation)
        episode_return = 0.0
        roots = []
        for decision in range(EPISODE_LENGTH):
            if decision in selected:
                roots.append({
                    "decision_index": decision,
                    "source_prefix_return": episode_return,
                    "observation_sha256": observation_digest(observation),
                    "snapshot": capture_simulator_snapshot(env).to_dict(),
                })
            action = graph_action(controller, observation, workload, episode_start=(decision == 0))
            observation, reward = step_finite(env, action, decision + 1 == EPISODE_LENGTH)
            episode_return += reward
        episodes.append({
            "episode_index": episode_index,
            "initial_observation_sha256": initial_observation_sha256,
            "return": episode_return,
            "length": EPISODE_LENGTH,
            "roots": roots,
        })
        print(f"Captured episode {episode_index}: {len(roots)} matched states, return {episode_return:.3f}", flush=True)
    return episodes


def rollout_branch(env, snapshot, observation_sha256, first_controller, continuation, workloads,
                   first_rounds, first_seed, continuation_seed, decision_index, *, smoke=False):
    """Intervene on the first action and restore a common continuation RNG."""
    observation = restore_simulator_snapshot(env, snapshot)
    if observation_digest(observation) != observation_sha256:
        raise RuntimeError("Saved observation and restored simulator state differ.")
    remaining = EPISODE_LENGTH - decision_index
    branch_length = min(8, remaining) if smoke else remaining
    first_controller.reset_episode(first_seed)
    first_action = graph_action(first_controller, observation, workloads[first_rounds])
    observation, reward = step_finite(env, first_action, remaining == 1)
    rewards = [reward]
    continuation.reset_episode(continuation_seed)
    for offset in range(1, branch_length):
        action = graph_action(continuation, observation, workloads[CONTINUATION_ROUNDS])
        observation, reward = step_finite(env, action, offset + 1 == remaining)
        rewards.append(reward)
    return {
        "first_action_mean": np.asarray(first_action).tolist(),
        "return": sum(rewards),
        "rewards": rewards,
        "prefix_returns": {str(length): sum(rewards[:length]) for length in PREFIX_LENGTHS},
        "prefix_lengths": {str(length): min(length, len(rewards)) for length in PREFIX_LENGTHS},
        "decisions": len(rewards),
        "native_truncation": branch_length == remaining,
    }


def evaluate_roots(env, controllers, workloads, episode, settings):
    pairs = []
    for root in episode["roots"]:
        snapshot = SimulatorSnapshot.from_dict(root["snapshot"])
        decision_index = root["decision_index"]
        first_seed, continuation_seed = controller_seeds(episode["episode_index"], decision_index)
        j4, j8 = (
            rollout_branch(
                env, snapshot, root["observation_sha256"], controllers[rounds],
                controllers[CONTINUATION_ROUNDS], workloads, rounds, first_seed, continuation_seed,
                decision_index, smoke=settings["smoke"],
            )
            for rounds in FIRST_ACTION_ROUNDS
        )
        gain = j8["return"] - j4["return"]
        pairs.append({
            "decision_index": decision_index,
            "source_prefix_return": root["source_prefix_return"],
            "observation_sha256": root["observation_sha256"],
            "snapshot_sha256": snapshot.sha256,
            "initial_seed": first_seed,
            "continuation_seed": continuation_seed,
            "j4": j4,
            "j8": j8,
            "j8_minus_j4": {
                "return": gain,
                "prefix_returns": {str(n): j8["prefix_returns"][str(n)] - j4["prefix_returns"][str(n)]
                                   for n in PREFIX_LENGTHS},
            },
        })
        print(f"Episode {episode['episode_index']} decision {decision_index}: J8 minus J4 = {gain:+.3f}", flush=True)
    return pairs


def load_episode(bank_path, checkpoint_identity, settings, episode_index):
    bank = json.loads(bank_path.read_text())
    expected_header = {
        **checkpoint_identity,
        "kind": "matched-decision-bank",
        "protocol": settings,
    }
    if any(bank.get(key) != value for key, value in expected_header.items()):
        raise ValueError("Bank checkpoint, configuration or protocol does not match this evaluation.")
    episodes = bank["episodes"]
    if [row["episode_index"] for row in episodes] != list(range(settings["source_episodes"])):
        raise ValueError("Bank lacks the expected consecutive episode indices.")
    episode = episodes[episode_index]
    if [root["decision_index"] for root in episode["roots"]] != settings["decision_indices"]:
        raise ValueError("Bank lacks the expected paired decision indices.")
    return episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("capture", "branch"), required=True)
    parser.add_argument("--training-seed", type=int, choices=tuple(WALK_GRID_CHECKPOINTS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--episode-index", type=int)
    parser.add_argument("--smoke", action="store_true", help="Capture one episode and branch at two short roots.")
    args = parser.parse_args(argv)
    settings = protocol(args.smoke)
    if args.stage == "branch":
        if (args.bank is None or args.episode_index is None
                or not 0 <= args.episode_index < settings["source_episodes"]):
            parser.error("Branch requires --bank and a valid --episode-index.")
    elif args.bank is not None or args.episode_index is not None:
        parser.error("Bank and episode index are only applicable to the branch stage.")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available() or os.environ.get("WANDB_MODE") != "disabled":
        raise RuntimeError("This evaluator requires CUDA and WANDB_MODE=disabled.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    source_run, checkpoint_sha256, metadata_sha256 = WALK_GRID_CHECKPOINTS[args.training_seed]
    context = validate_dmc_posttanh_checkpoint(
        args.checkpoint, checkpoint_sha256, metadata_sha256,
        task="humanoid-walk", training_seed=args.training_seed,
    )
    checkpoint_identity = {
        "source_run": source_run,
        "checkpoint_step": STEP,
        "training_seed": args.training_seed,
        "checkpoint_sha256": checkpoint_sha256,
        "metadata_sha256": metadata_sha256,
        "matrix_sha256": _file_digest(MATRIX),
    }
    rounds_needed = FIRST_ACTION_ROUNDS if args.stage == "branch" else (CONTINUATION_ROUNDS,)
    resolved = {j: resolve_preset(MATRIX, f"ablation/j{j}", checkpoint_context=context) for j in rounds_needed}
    workloads = {j: expected_workload(item["algorithm_config"]["alg_params"]) for j, item in resolved.items()}
    env = None
    models = {}
    controllers = {}
    primary_error = None
    started = time.perf_counter()
    try:
        if args.stage == "branch":
            episode = load_episode(args.bank, checkpoint_identity, settings, args.episode_index)
        env = _make_env(resolved[CONTINUATION_ROUNDS])
        before = {}
        for j in rounds_needed:
            models[j], _ = _initialize_frozen_model(resolved[j], env, args.checkpoint, EVAL_SEED, device="cuda")
            before[j] = _outer_state_digest(models[j])
        _seed_spaces(env, EVAL_SEED)
        observation, _ = env.reset(seed=EVAL_SEED)
        for j in rounds_needed:
            controllers[j] = FrozenGraphController(models[j], observation, EVAL_SEED)
        result = {
            "schema_version": 1,
            **checkpoint_identity,
            "protocol": settings,
            "gpu": torch.cuda.get_device_name(),
            "workloads": workloads,
        }
        if args.stage == "capture":
            result.update(
                kind="matched-decision-bank",
                episodes=collect_bank(env, controllers[CONTINUATION_ROUNDS], observation,
                                      workloads[CONTINUATION_ROUNDS], settings),
            )
        else:
            result.update(
                kind="matched-decision-episode",
                bank_sha256=_file_digest(args.bank),
                episode_index=args.episode_index,
                source_return=episode["return"],
                roots=evaluate_roots(env, controllers, workloads, episode, settings),
            )
        if any(before[j] != _outer_state_digest(model) for j, model in models.items()):
            raise RuntimeError("Frozen outer state changed.")
        result["outer_state_unchanged"] = True
        result["graph_replays"] = {j: controller.runner.calls for j, controller in controllers.items()}
        result["elapsed_seconds"] = time.perf_counter() - started
        atomic_json(args.output, result)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        _close_resources(*controllers.values(), *models.values(), env, primary_error=primary_error)


if __name__ == "__main__":
    main()
