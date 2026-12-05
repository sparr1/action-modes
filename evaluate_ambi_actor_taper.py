"""Paired, real-simulator assay of AMBI's first actor update on Humanoid Walk."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_ambi_calibration import FrozenCallbacks, collect_root_bank
from evaluate_ambi_checkpoint import (
    _close_resources,
    _file_sha256,
    _initialize_frozen_model,
    _make_env,
    _outer_state_digest,
    _preflight_output,
    _validate_checkpoint_contract,
    _validate_frozen_selection,
    _write_output_atomic,
)
from RL.tdmpc2_core.inner_improvement import actor_depth_weights
from utils.ambi_benchmark import canonical_hash, solver_seed
from utils.ambi_real_calibration import SimulatorSnapshot, restore_simulator_snapshot
from utils.ambi_research import load_preset_matrix, resolve_preset
from utils.checkpoint_context import load_checkpoint_context


MATRIX = Path(__file__).parent / "configs/research/ambi_checkpoint_graph_eval_consecutive.json"
MODES = ("uniform", "discount", "taper")
BRANCHES = ("prior",) + tuple(
    f"{mode}_{step}" for mode in MODES for step in ("adam", "plus", "minus")
)


def _snapshot_params(parameters):
    return [parameter.detach().clone() for parameter in parameters]


@torch.no_grad()
def _restore_params(parameters, values):
    for parameter, value in zip(parameters, values):
        parameter.copy_(value)


def _vector_norm(vectors):
    return float(torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(vector) for vector in vectors
    ])))


@torch.no_grad()
def _mean_action(engine, root_z, model):
    policy = engine.state.actor
    modes = [(module, module.training) for module in policy.modules()]
    try:
        policy.eval()
        action, _ = engine._policy_action(root_z, policy, mode="mean", generator=None)
    finally:
        for module, mode in modes:
            module.training = mode
    return model._unscale_action(action.cpu().numpy()[0])


def first_update(model, observation, solve_seed, sgd_norm):
    """Fork the first native actor batch, preserving the policy and critic draws."""
    engine = model.agent.inner_engine
    cfg = engine.cfg
    engine.reset_for_evaluation(solve_seed, reuse_action_pool=True)
    with torch.no_grad():
        root_z = model.agent.model.encode(
            model._obs_to_tensor(observation).to(engine.device).unsqueeze(0)
        ).detach()
    original_step = engine._sac_policy_step
    probe = None

    def capture(batch, **kwargs):
        nonlocal probe
        if not kwargs["update_actor"] or probe is not None:
            return original_step(batch, **kwargs)
        state = engine.state
        parameters = state.actor_params
        before = _snapshot_params(parameters)
        before_optimizer = copy.deepcopy(state.actor_optim.state_dict())
        # The native action-local pool may recycle Adam's zeroed slot tensors.
        if state.actor_steps or any(
            bool(torch.as_tensor(value).ne(0).any())
            for slot in before_optimizer["state"].values() for value in slot.values()
        ):
            raise RuntimeError("First-update assay requires a fresh actor optimizer.")

        horizon = int(cfg.inner_rollout_horizon)
        count = int(cfg.inner_rollouts_per_round)
        ids = batch["sample_ids"]
        if bool(((ids < 0) | (ids >= horizon * count)).any()):
            raise RuntimeError("First actor batch escaped its first dense rollout round.")
        depths = ids.div(count, rounding_mode="floor")
        weights = {
            mode: batch["z"].new_tensor(actor_depth_weights(
                horizon, float(engine.agent.discount), mode
            ))[depths].reshape(-1, 1)
            for mode in MODES[1:]
        }
        losses, gradients = {}, {}
        actor_region = engine._compile_regions["actor"]

        def actor_with_counterfactuals(*actor_args, **actor_kwargs):
            for mode, multiplier in weights.items():
                with torch.random.fork_rng(devices=engine.rng._fork_devices()):
                    output = actor_region(
                        *actor_args, **{**actor_kwargs, "actor_depth_weights": multiplier}
                    )
                    losses[mode] = float(output[2].detach())
                    gradients[mode] = torch.autograd.grad(output[2], parameters)
            output = actor_region(*actor_args, **actor_kwargs)
            losses["uniform"] = float(output[2].detach())
            gradients["uniform"] = torch.autograd.grad(output[2], parameters, retain_graph=True)
            return output

        engine._compile_regions["actor"] = actor_with_counterfactuals
        try:
            critic_steps_before_actor = state.critic_steps
            actual_metrics = original_step(batch, **kwargs)
        finally:
            engine._compile_regions["actor"] = actor_region

        after_uniform = _snapshot_params(parameters)
        uniform_optimizer = copy.deepcopy(state.actor_optim.state_dict())
        uniform_grads = [parameter.grad for parameter in parameters]
        actions = {"uniform_adam": _mean_action(engine, root_z, model)}
        native_norms = {"uniform": _vector_norm([
            actual - start for actual, start in zip(after_uniform, before)
        ])}
        gradient_norms = {mode: _vector_norm(gradient) for mode, gradient in gradients.items()}
        try:
            _restore_params(parameters, before)
            actions["prior"] = _mean_action(engine, root_z, model)
            for mode in MODES:
                gradient, gradient_norm = gradients[mode], gradient_norms[mode]
                if not math.isfinite(gradient_norm) or gradient_norm == 0.0:
                    raise RuntimeError(f"The {mode} actor gradient cannot define a finite direction.")
                if mode != "uniform":
                    _restore_params(parameters, before)
                    state.actor_optim.load_state_dict(copy.deepcopy(before_optimizer))
                    for parameter, value in zip(parameters, gradient):
                        parameter.grad = value.detach().clone()
                    torch.nn.utils.clip_grad_norm_(
                        parameters, float(cfg.inner_actor_grad_clip_norm)
                    )
                    state.actor_optim.step()
                    actions[f"{mode}_adam"] = _mean_action(engine, root_z, model)
                    native_norms[mode] = _vector_norm([
                        parameter.detach() - start
                        for parameter, start in zip(parameters, before)
                    ])
                # Plus follows the update direction, the negative loss gradient.
                direction_scale = sgd_norm / gradient_norm
                for suffix, sign in (("plus", -1.0), ("minus", 1.0)):
                    _restore_params(parameters, [
                        start + (sign * direction_scale) * value
                        for start, value in zip(before, gradient)
                    ])
                    actions[f"{mode}_{suffix}"] = _mean_action(engine, root_z, model)
        finally:
            _restore_params(parameters, after_uniform)
            state.actor_optim.load_state_dict(uniform_optimizer)
            for parameter, grad in zip(parameters, uniform_grads):
                parameter.grad = grad
        probe = dict(
            actions=actions,
            gradient_norms=gradient_norms,
            actor_losses=losses,
            adam_step_norms=native_norms,
            q_scale=float(actual_metrics["actor_q_scale_used"]),
            alpha=float(kwargs["alpha"]),
            critic_steps_before_actor=critic_steps_before_actor,
            depth_counts=torch.bincount(depths, minlength=horizon).cpu().tolist(),
            first_batch_sample_ids=ids.cpu().tolist(),
        )
        return actual_metrics

    engine._sac_policy_step = capture
    try:
        model.predict(observation, deterministic=True, episode_start=True)
    finally:
        del engine._sac_policy_step
    if probe is None:
        raise RuntimeError("Frozen AMBI solve produced no actor update.")
    return probe


def evaluate_branches(envs, snapshot, actions, prior, *, max_tail_steps, discount):
    """Use the saved real clocks and one common frozen policy after the branch."""
    active = dict.fromkeys(actions)
    observations = {}
    results = {}
    for branch, env in envs.items():
        restore_simulator_snapshot(env, snapshot)
        results[branch] = dict(discounted_return=0.0, steps=0)
    for offset in range(max_tail_steps):
        if not active:
            break
        if offset:
            remaining = list(active)
            states = np.stack([observations[branch] for branch in remaining])
            noise = np.zeros((len(remaining), prior.model.cfg.action_dim), dtype=np.float32)
            actions = dict(zip(remaining, prior.actor(states, noise)))
        for branch in list(active):
            observation, reward, terminated, truncated, _ = envs[branch].step(actions[branch])
            row = results[branch]
            row["discounted_return"] += discount ** offset * float(reward)
            row["steps"] += 1
            row["terminated"] = bool(terminated)
            row["truncated"] = bool(truncated)
            observations[branch] = observation
            if terminated or truncated:
                del active[branch]
    return results


def summarize(rows, sgd_norm):
    per_seed = {}
    for row in rows:
        returns = {
            name: result["discounted_return"] for name, result in row["outcomes"].items()
        }
        slopes = {
            mode: (returns[f"{mode}_plus"] - returns[f"{mode}_minus"]) / (2 * sgd_norm)
            for mode in MODES
        }
        paired = {
            **{f"{mode}_adam_vs_prior": returns[f"{mode}_adam"] - returns["prior"]
               for mode in MODES},
            **{f"{mode}_central_slope": slope for mode, slope in slopes.items()},
            **{f"{mode}_adam_vs_uniform": returns[f"{mode}_adam"] - returns["uniform_adam"]
               for mode in MODES[1:]},
            **{f"{mode}_slope_vs_uniform": slopes[mode] - slopes["uniform"]
               for mode in MODES[1:]},
            "taper_adam_vs_discount": returns["taper_adam"] - returns["discount_adam"],
            "taper_slope_vs_discount": slopes["taper"] - slopes["discount"],
        }
        row["paired"] = paired
        per_seed.setdefault(row["seed"], []).append(paired)

    seed_means = {
        seed: {key: float(np.mean([row[key] for row in values])) for key in values[0]}
        for seed, values in per_seed.items()
    }
    rng = np.random.default_rng(39851)
    indices = rng.integers(len(seed_means), size=(2000, len(seed_means)))
    summary = {}
    for key in next(iter(seed_means.values())):
        values = np.array([row[key] for row in seed_means.values()])
        bootstrap = values[indices].mean(axis=1)
        summary[key] = {
            "mean": float(values.mean()),
            "paired_seed_bootstrap_95": (
                np.quantile(bootstrap, [0.025, 0.975]).tolist() if len(values) > 1 else None
            ),
        }
    return summary, seed_means


def run(args):
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        raise ValueError("Choose distinct NumPy environment seeds.")
    if not 0 <= args.controller_seed < 2**32:
        raise ValueError("Choose a valid NumPy controller seed.")
    if (len(set(args.decisions)) != len(args.decisions)
            or any(not 0 <= d < args.max_steps for d in args.decisions)
            or not 1 <= args.max_steps <= 500):
        raise ValueError("Choose distinct root decisions before the configured cutoff (at most 500).")
    if not math.isfinite(args.sgd_norm) or args.sgd_norm <= 0:
        raise ValueError("SGD probe norm must be positive and finite.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    _preflight_output(args.output, overwrite=False)
    matrix = load_preset_matrix(MATRIX)
    context = load_checkpoint_context(args.checkpoint)
    resolved = resolve_preset(MATRIX, "controller/graph", matrix, checkpoint_context=context)
    _validate_frozen_selection(matrix, [resolved])
    _validate_checkpoint_contract(matrix, args.checkpoint, context, [resolved])
    params = resolved["algorithm_config"]["alg_params"]
    params.update(
        inner_rounds=1, inner_cuda_graph=False, compile=False, compile_strict=False,
        inner_actor_depth_weighting="uniform",
    )
    checkpoint_hash = _file_sha256(args.checkpoint)
    started = time.perf_counter()
    resources = []
    error = None
    try:
        env = _make_env(resolved)
        resources.append(env)
        model, config = _initialize_frozen_model(
            resolved, env, args.checkpoint, args.controller_seed, device=args.device
        )
        resources.append(model)
        cfg = model.cfg
        if (cfg.inner_operator != "sac" or cfg.obs != "state"
                or cfg.inner_actor_adaptation != "clone" or cfg.inner_rollout_horizon != 3
                or cfg.episodic or cfg.inner_update_timing != "round"
                or cfg.inner_explorer_mode != "none" or cfg.inner_outer_replay_fraction
                or cfg.inner_actor_writeback_coef or cfg.inner_critic_writeback_coef
                or not model._identity_action_scale):
            raise ValueError("The assay requires the dense H3, single-policy, frozen Humanoid Walk setup.")
        for component in ("actor", "critic", "replay", "temperature",
                          "actor_optimizer", "critic_optimizer", "temperature_optimizer"):
            if getattr(cfg, f"inner_{component}_scope") != "action":
                raise ValueError("The assay requires fresh component lifetimes at each root.")
        envs = {}
        for branch in BRANCHES:
            envs[branch] = _make_env(resolved)
            resources.append(envs[branch])
        prior = FrozenCallbacks(model)
        discount = float(model.agent.discount)
        before = _outer_state_digest(model)
        root_collection_protocol = dict(
            seeds=args.seeds, decisions=sorted(args.decisions),
            max_steps=max(args.decisions) + 1,
            action_rule="tanh_mean", selection="fixed_decisions_on_frozen_prior",
        )
        bank, timing = collect_root_bank(
            env, model, checkpoint_sha256=checkpoint_hash, protocol=root_collection_protocol,
        )
        rows = []
        for root in bank["roots"]:
            decision = root["decision_index"]
            solve_seed = solver_seed(args.controller_seed, "actor_depth_taper", root["root_id"])
            observation = np.asarray(root["observation"], dtype=np.float32)
            snapshot = SimulatorSnapshot.from_dict(root["snapshot"])
            probe = first_update(model, observation, solve_seed, args.sgd_norm)
            actions = probe.pop("actions")
            prior_action = prior.actor(
                observation[None], np.zeros((1, cfg.action_dim), np.float32)
            )[0]
            np.testing.assert_allclose(actions["prior"], prior_action, rtol=1e-5, atol=1e-6)
            actions["prior"] = prior_action
            outcomes = evaluate_branches(
                envs, snapshot, actions, prior,
                max_tail_steps=args.max_steps - decision, discount=discount,
            )
            rows.append(dict(
                seed=root["seed"], decision=decision, root_id=root["root_id"],
                simulator_sha256=snapshot.sha256, solve_seed=solve_seed,
                actions={branch: action.tolist() for branch, action in actions.items()},
                outcomes=outcomes, **probe,
            ))
        if before != _outer_state_digest(model):
            raise RuntimeError("The assay mutated the frozen checkpoint state.")
        summaries, seed_means = summarize(rows, args.sgd_norm)
        result = dict(
            schema_version=1,
            kind="ambi_first_actor_update_depth_taper",
            checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_hash,
            checkpoint_metadata_sha256=_file_sha256(context.source),
            checkpoint_step=context.metadata["checkpoint"]["step"],
            matrix_sha256=_file_sha256(MATRIX),
            source_sha256={
                p.name: _file_sha256(p) for p in (
                    Path(__file__),
                    Path(__file__).parent / "RL/tdmpc2_core/inner_improvement.py",
                )
            },
            algorithm_config=config,
            controller_seed=args.controller_seed,
            actor_execution="tanh_mean",
            prior_tail="same_frozen_prior_mean_to_real_episode_cutoff",
            max_episode_decisions=args.max_steps,
            shortened_probe=args.max_steps < 500,
            discount=discount, root_collection=root_collection_protocol,
            root_bank_id=bank["id"], sgd_step_parameter_norm=args.sgd_norm,
            depth_weights={mode: actor_depth_weights(3, discount, mode) for mode in MODES},
            summaries=summaries, per_seed=seed_means, roots=rows,
            duration_seconds=time.perf_counter() - started, **timing,
        )
        result["id"] = canonical_hash(result)
        _write_output_atomic(
            args.output, json.dumps(result, indent=2, allow_nan=False) + "\n", overwrite=False
        )
    except BaseException as exc:
        error = exc
        raise
    finally:
        _close_resources(*reversed(resources), primary_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(201, 213)))
    parser.add_argument("--decisions", nargs="+", type=int, default=[0, 25, 75, 150])
    parser.add_argument("--controller-seed", type=int, default=55)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--sgd-norm", type=float, default=0.01)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
