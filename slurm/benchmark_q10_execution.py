"""Benchmark one frozen Humanoid Walk Q10 graph in a fresh process.

For a LoRA speed comparison, run packed first. Pass its JSON as --reference
to lora_ema, lora_cached and lora_merged with the same rank and action mode.
For a comparison against batched, pass the batched JSON as --reference to
packed or selective. Keep each reference's .grad.npy and .rollout.npy files.
A rank of zero uses dense critics.
Reuse the same private per-allocation Inductor/Triton cache across arms to
pair compiled kernels for common inputs. Do not compare cold-start times.
Both mean and sampled actions use a frozen checkpoint and no outer updates.
For a full FP32 diagnostic, use --matmul-precision highest on both arms.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from RL.tdmpc2_core.common.lora import LORA_EXECUTION_MODES, LoRARLLinear
from RL.tdmpc2_core.whole_inner_graph import WholeInnerGraph, validate_training_graph
from slurm import benchmark_q10_lora as base
from slurm.humanoid_walk_ablation import Q10_CRITIC_PROFILE

ARMS = ("standard", "batched", "packed", "selective", *LORA_EXECUTION_MODES)
TRAINABLE = {0: 5_899_250, 16: 879_890, 96: 2_535_090}
RECIPE = dict(
    **Q10_CRITIC_PROFILE, compile=True, compile_strict=True, wandb=False, wandb_mode="disabled",
    inner_cuda_graph=True, inner_critic_adaptation="clone", critic_ensemble_backend="vmap",
    inner_rounds=8, inner_rollouts_per_round=128, inner_rollout_horizon=3, inner_batch_size=256,
    inner_critic_updates_per_round=16, inner_actor_updates_per_round=4, inner_replay_capacity=5120,
    inner_critic_target_update_interval=1, inner_bootstrap_source="inner_target",
    inner_finite_horizon=True, inner_replay_sampling="with_replacement",
    inner_execution_action="policy_sample", inner_temperature_mode="inherit_outer",
    inner_critic_dropout_enabled=True, dropout=0.01, action_dim=21,
)
WORK = dict(inner_model_steps=3072, inner_critic_optimizer_steps=128,
            inner_actor_optimizer_steps=32, inner_critic_target_updates=128,
            inner_replay_draws=40960, inner_compile_fallback=0)
IDENTITY = ("checkpoint_sha256", "metadata_sha256", "matrix_sha256", "execution",
            "gpu", "torch_version", "cuda_version", "seed", "root_digest")


class _FrozenLoRASampleGraph(WholeInnerGraph):
    """Allow historical evaluation-only LoRA on a frozen sampled control.

    Inherit the sampled solve and use the evaluator's workload checks only
    for this benchmark. This does not enable resuming a LoRA training run.
    """
    _frozen_mean_evaluation = True


def graph_class(execution, rank, arm):
    if execution == "mean":
        return base.MeanActionGraph
    if rank and arm == "standard":
        return _FrozenLoRASampleGraph
    return WholeInnerGraph


def check_config(cfg, arm, rank=0):
    if arm in LORA_EXECUTION_MODES and not rank:
        raise RuntimeError(f"{arm} requires a nonzero LoRA rank.")
    expected = dict(RECIPE, inner_critic_execution=arm)
    if rank:
        expected.update(inner_critic_adaptation="lora_rl", inner_critic_lora_rank=rank,
                        inner_critic_lora_layers="input_hidden", inner_critic_lora_scale=1.,
                        inner_critic_lora_weight_decay=2e-4, inner_critic_target_initialization="online")
    for key, value in expected.items():
        if getattr(cfg, key, None) != value:
            raise RuntimeError(f"Expected {key}={value!r}, got {getattr(cfg, key, None)!r}.")


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def observe_first_step(worker):
    """Keep existing first-step tensors alive without adding work to graph replay.

    Interpose outside the compiled loss region. The runner captures the Python
    update loop only once and changes tensor values at those addresses on replay.
    Adam uses zero_grad(set_to_none=True), so each step has distinct gradients.
    """
    probe = {}
    original = worker._sac_critic_step
    rollout = worker._compile_regions["rollout"]
    collect = worker._collect_dense_round

    def observed_collection(*args, **kwargs):
        if worker.state.critic_steps:
            return collect(*args, **kwargs)

        def forward(root, policy_noise, support):
            probe["rollout_noise"] = policy_noise
            return rollout(root, policy_noise, support)

        worker._compile_regions["rollout"] = forward
        try:
            return collect(*args, **kwargs)
        finally:
            worker._compile_regions["rollout"] = rollout

    worker._collect_dense_round = observed_collection

    def observed(*args, **kwargs):
        if worker.state.critic_steps:
            return original(*args, **kwargs)
        region = worker._compile_regions["critic"]

        def forward(*inputs, **options):
            result = region(*inputs, **options)
            probe["target"] = result[2].detach()
            probe["noise"] = (inputs[6], inputs[9])
            return result

        worker._compile_regions["critic"] = forward
        try:
            result = original(*args, **kwargs)
        finally:
            worker._compile_regions["critic"] = region
        probe["grad"] = [p.grad.detach() for p in worker.state.critic_params]
        probe["loss"] = result["critic_loss"]
        return result

    worker._sac_critic_step = observed
    return probe


def execution_flags(worker, arm, rank=0):
    pool = worker._action_pool
    if worker._critic_execution != arm:
        raise RuntimeError("Resolved worker execution differs from requested arm.")
    flags = {name: module._vmap_preflight for name, module in (
        ("prior", worker._critic_base), ("online", pool.critic), ("target", pool.critic_target)
    )}
    dense = None if arm == "standard" else "dense"
    if flags != dict(prior=dense, online="lora" if rank else dense, target=dense):
        raise RuntimeError(f"Incorrect vmap preflight for rank {rank}: {flags}.")
    packed = worker._packed_prior is not None
    if packed != (arm in ("packed", "selective", *LORA_EXECUTION_MODES)):
        raise RuntimeError("Incorrect packed prior state.")
    reuse = dict(
        packed_target=pool.critic_target._packed_weights is not None,
        cached_base=pool.critic._packed_weights is not None,
        merged_actor=pool.critic._merged_weights is not None,
    )
    if reuse != dict(packed_target=arm in LORA_EXECUTION_MODES, cached_base=arm in ("lora_cached", "lora_merged"),
                     merged_actor=arm == "lora_merged"):
        raise RuntimeError(f"Incorrect LoRA weight reuse for {arm}: {reuse}.")
    return dict(inner_critic_execution=worker._critic_execution, vmap_preflight=flags,
                packed_prior=packed, weight_reuse=reuse)


@torch.no_grad()
def check_adapters(worker, rank):
    """Check live updates outside the timed window, after a full graph replay."""
    pool = worker._action_pool
    adapters = {name: module for name, module in pool.critic.named_modules()
                if isinstance(module, LoRARLLinear)}
    if len(adapters) != (20 if rank else 0):
        raise RuntimeError("Wrong number of critic adapters.")
    if not rank:
        return 0
    if not isinstance(pool.critic_optim, torch.optim.AdamW):
        raise RuntimeError("LoRA critic requires AdamW.")
    factors = {id(p) for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)}
    decay = {id(p): group["weight_decay"] for group in pool.critic_optim.param_groups
             for p in group["params"]}
    if decay != {id(p): 2e-4 if id(p) in factors else 0. for p in pool.critic_params}:
        raise RuntimeError("Unexpected LoRA parameter groups.")
    for name, layer in adapters.items():
        prior = worker._critic_base.get_submodule(name).weight
        target = pool.critic_target.get_submodule(name).weight
        if (layer.rank != rank or layer.scaling != 1. or layer.base.weight.requires_grad
                or layer.base.weight.grad is not None or id(layer.base.weight) in decay
                or not torch.equal(layer.base.weight, prior)):
            raise RuntimeError(f"Incorrect LoRA rank, scale or frozen base at {name}.")
        if (not torch.isfinite(layer.lora_A).all() or not torch.isfinite(layer.lora_B).all()
                or not torch.count_nonzero(layer.lora_B)):
            raise RuntimeError(f"Inactive or nonfinite LoRA factors at {name}.")
        if target.requires_grad or not torch.isfinite(target).all() or torch.equal(target, prior):
            raise RuntimeError(f"Inactive or invalid dense LoRA target at {name}.")
    # Recompute from the current optimizer-owned factors, independently
    # of the storage used by the compiled online and actor forwards.
    online = pool.critic
    if online._packed_weights is not None:
        for index in (0, 1):
            base_weights = torch.stack([head[index].weight for head in worker._critic_base])
            if not torch.equal(online._packed_weights[f"{index}.base.weight"], base_weights):
                raise RuntimeError("Compiled LoRA forward has stale prior weights.")
            if online._merged_weights is not None:
                a = torch.stack([head[index].lora_A for head in online])
                b = torch.stack([head[index].lora_B for head in online])
                if not torch.equal(online._merged_weights[f"{index}.weight"], base_weights + torch.bmm(b, a)):
                    raise RuntimeError("Compiled actor forward has stale LoRA weights.")
    return len(adapters)


def work_check(worker, metrics, arm, rank):
    execution_flags(worker, arm, rank)
    for key, value in WORK.items():
        if float(metrics[key]) != value:
            raise RuntimeError(f"Wrong workload for {key}: {metrics[key]}")
    pool = worker._action_pool
    if pool.replay.size != 3072 or pool.critic_trainable_count != TRAINABLE[rank]:
        raise RuntimeError("Wrong replay size or trainable parameter count.")
    for optimizer, count in ((pool.critic_optim, 128), (pool.actor_optim, 32)):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        steps = torch.stack([optimizer.state[p]["step"] for p in parameters])
        if not (steps == count).all():
            raise RuntimeError("Optimizer did not perform the full workload or reset.")
    for key in ("rollout", "critic", "actor"):
        region = worker._compile_regions[key]
        if not region.enabled or not region.strict or region.failed or region._compiled is None:
            raise RuntimeError(f"Missing strict compiled {key} region.")


def capture_checks(runner, roots, probe, arm, rank):
    """Check reset, fresh draws, captured optimizer steps and live prior reads."""
    worker = runner.engine
    runner.reset_rng()
    initial_rng = runner.rng_state.clone()
    action, metrics, _ = runner(roots[0])
    work_check(worker, metrics, arm, rank)
    check_adapters(worker, rank)
    first = action.detach().clone()
    gradients = torch.cat([g.flatten() for g in probe["grad"]]).cpu()
    targets = probe["target"].flatten().cpu()
    noise = probe["noise"]
    if (gradients.numel() != TRAINABLE[rank] or not torch.isfinite(gradients).all()
            or not gradients.abs().max() or targets.numel() != 256 or not torch.isfinite(targets).all()
            or any(tuple(x.shape) != (256, 21) for x in noise) or torch.equal(*noise)):
        raise RuntimeError("Invalid gradients, targets or bootstrap draws.")
    rng = runner.rng_state.clone()
    if rng.shape != initial_rng.shape or torch.equal(rng, initial_rng):
        raise RuntimeError("The private RNG did not advance.")
    draws = digest(torch.stack(noise))
    step_loss = float(probe["loss"])
    if not np.isfinite(step_loss):
        raise RuntimeError("Nonfinite critic loss.")
    replay = worker._action_pool.replay
    first_rollouts = replay._storage[:384].cpu()
    rollout_noise = digest(probe["rollout_noise"])
    if not torch.isfinite(first_rollouts).all():
        raise RuntimeError("Nonfinite first rollout.")
    actions = [first] + [runner(root)[0].detach().clone() for root in roots[1:]]
    if torch.equal(rng, runner.rng_state) or draws == digest(torch.stack(probe["noise"])):
        raise RuntimeError("Graph replay reused its bootstrap noise.")
    actions = torch.stack(actions)
    if not torch.isfinite(actions).all() or not actions.std(0).max() or actions.abs().max() > 1.:
        raise RuntimeError("Invalid or constant actions across distinct roots.")

    # Change every online Q prior in place, exercise the *same* graph, then
    # restore the exact checkpoint before timing. Verify both refresh and reset.
    biases = [head[-1].bias for head in worker._critic_base]
    kernels = [head[i].weight for head in worker._critic_base for i in (0, 1)]
    saved = [p.detach().clone() for p in biases + kernels]
    try:
        with torch.no_grad():
            for kernel in kernels:
                kernel.neg_()
            for bias in biases:
                bias.add_(torch.linspace(-0.5, 0.5, bias.numel(), device=bias.device))
        runner.reset_rng()
        runner(roots[0])
        check_adapters(worker, rank)
        changed = probe["target"].flatten().cpu()
        if not torch.isfinite(changed).all() or torch.equal(targets, changed):
            raise RuntimeError("Changed online prior had no effect on the first-step targets.")
    finally:
        with torch.no_grad():
            for parameter, value in zip(biases + kernels, saved):
                parameter.copy_(value)
    runner.reset_rng()
    restored, metrics, _ = runner(roots[0])
    work_check(worker, metrics, arm, rank)
    torch.testing.assert_close(first, restored, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(targets, probe["target"].flatten().cpu(), rtol=1e-5, atol=1e-5)
    if not torch.equal(rng, runner.rng_state):
        raise RuntimeError("Restored solve consumed a different RNG sequence.")
    return dict(actions=actions.cpu().tolist(), targets=targets.tolist(), loss=step_loss,
                changed_prior_targets=changed.tolist(), rng_digest=digest(rng), rng_bytes=rng.numel(),
                noise_digest=draws, rollout_noise_digest=rollout_noise,
                initial_rollout_digest=digest(first_rollouts)), gradients.numpy(), first_rollouts.numpy()


def compare(result, gradients, reference, rollout):
    """Compare all 256 first-step targets, all critic gradients and 8 final actions."""
    saved = json.loads(reference.read_text())
    # Legacy records without a rank were dense only.
    baseline_arm = "packed" if result["arm"] in LORA_EXECUTION_MODES else "batched"
    # Earlier versions of this benchmark always selected "high".
    if result.get("matmul_precision", "high") != saved.get("matmul_precision", "high"):
        raise ValueError("Reference and candidate must use the same matmul precision.")
    if (saved.get("arm") != baseline_arm or result.get("rank", 0) != saved.get("rank", 0)
            or any(result[k] != saved[k] for k in IDENTITY)):
        raise ValueError(f"Expected matched {baseline_arm} reference with identical rank, execution and roots.")
    checks, expected = result["checks"], saved["checks"]
    mismatches = [key for key in ("rng_digest", "rng_bytes", "noise_digest",
                  "rollout_noise_digest", "initial_rollout_digest") if checks[key] != expected[key]]
    if mismatches:
        print("Exact check failures", mismatches, flush=True)
    # Allow TF32 rounding from different GEMM batch dimensions. The solve
    # compounds these errors over 160 optimizer steps; report its error too.
    pairs = {
        "rollout": (rollout, np.load(str(reference) + ".rollout.npy", allow_pickle=False), 0., 0.),
        "targets": (checks["targets"], expected["targets"], 2e-4, 2e-3),
        "changed_prior_targets": (checks["changed_prior_targets"], expected["changed_prior_targets"], 2e-4, 2e-3),
        "loss": (checks["loss"], expected["loss"], 1e-5, 1e-5),
        "gradients": (gradients, np.load(str(reference) + ".grad.npy", allow_pickle=False), 2e-3, 1e-5),
        "actions": (checks["actions"], expected["actions"], 1e-3, 2e-3),
    }
    deltas = {}
    for key, (actual, baseline, rtol, atol) in pairs.items():
        a, b = np.asarray(actual), np.asarray(baseline)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError(f"Invalid {key} comparison.")
        delta = np.abs(a - b)
        deltas[key] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()), rtol=rtol, atol=atol,
                           passed=bool(np.allclose(a, b, rtol=rtol, atol=atol)))
        if key == "rollout" and delta.any():
            print("First rollout max abs by column group", {
                name: float(delta[:, cols].max()) for name, cols in (
                    ("z", slice(512)), ("action", slice(512, 533)), ("reward", slice(533, 534)),
                    ("next_z", slice(534, 1046)), ("flags", slice(1046, None)))}, flush=True)
    print(f"{baseline_arm.capitalize()} reference deltas", json.dumps(deltas), flush=True)
    if mismatches:
        raise RuntimeError(f"RNG or initial rollout mismatch: {mismatches}.")
    if not all(row["passed"] for row in deltas.values()):
        raise RuntimeError(f"Diverged from the {baseline_arm} reference.")
    return deltas


def run(args):
    if os.getenv("WANDB_MODE") != "disabled" or not torch.cuda.is_available():
        raise RuntimeError("Requires WANDB_MODE=disabled and a scheduled CUDA GPU.")
    if any(Path(str(args.output) + suffix).exists() for suffix in ("", ".grad.npy", ".rollout.npy")):
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.manual_seed(55)
    matrix = base.WALK_Q10_GRID_MATRIX
    context = base.validate_dmc_posttanh_checkpoint(
        args.checkpoint, args.checkpoint_sha256, args.metadata_sha256,
        task="humanoid-walk", training_seed=55, step=300000, q10=True,
    )
    resolved = base.resolve_preset(matrix, "ablation/j8-c16-a4", matrix=base.load_preset_matrix(matrix),
                                   checkpoint_context=context)
    params = resolved["algorithm_config"]["alg_params"]
    base.configure(params, f"lora{args.rank}-batched" if args.rank else "dense")
    params["inner_critic_execution"] = args.arm
    with ExitStack() as stack:
        env = stack.enter_context(base._make_env(resolved))
        model, _ = base._initialize_frozen_model(resolved, env, args.checkpoint, 55, device="cuda")
        if hasattr(model, "close"):
            stack.callback(model.close)
        check_config(model.cfg, args.arm, args.rank)
        if torch.get_float32_matmul_precision() != args.matmul_precision:
            raise RuntimeError("Matmul precision changed during model initialization.")
        before = base._outer_state_digest(model)
        worker = base.InnerImprovementEngine(model.agent)
        worker._whole_graph_worker = True
        graph = graph_class(args.execution, args.rank, args.arm)
        validate_training_graph(worker, frozen_mean_evaluation=graph._frozen_mean_evaluation)
        roots = []
        with torch.no_grad():
            for seed in range(55, 63):
                obs, _ = env.reset(seed=seed)
                roots.append(model.agent.model.encode(model._obs_to_tensor(obs).to("cuda").unsqueeze(0)))
        probe = observe_first_step(worker)
        runner = graph(worker, roots[0], warmup=4, seed=55)
        checks, grads, rollout = capture_checks(runner, roots, probe, args.arm, args.rank)
        if base._outer_state_digest(model) != before:
            raise RuntimeError("Prior restoration failed.")
        result = dict(
            arm=args.arm, rank=args.rank, execution=args.execution, scope="frozen_encoded_roots_no_outer_training",
            seed=55, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda, checkpoint_step=300000,
            checkpoint_sha256=args.checkpoint_sha256, metadata_sha256=args.metadata_sha256,
            matrix_sha256=base._file_digest(matrix), root_digest=digest(torch.stack(roots)),
            job=os.environ.get("SLURM_JOB_ID"), compile=True, workload=WORK,
            matmul_precision=args.matmul_precision,
            warmup_seconds=runner.warmup_seconds, capture_seconds=runner.capture_seconds,
            trainable_critic_parameters=worker._action_pool.critic_trainable_count,
            timed_solves=args.repeats * len(roots), checks=checks, **execution_flags(worker, args.arm, args.rank),
        )
        if args.reference:
            result["comparison"] = compare(result, grads, args.reference, rollout)
        runner.reset_rng()
        result["solve"] = base.solve_timings(runner, roots, args.repeats)
        result["graph_replays"] = runner.calls
        if runner.graph is None or runner.calls != 15 + result["timed_solves"]:
            raise RuntimeError("Unexpected CUDA graph replay count.")
        print("Whole solve ms", result["solve"]["median_ms"], flush=True)
        result["adapter_count"] = check_adapters(worker, args.rank)
        result.update(base.critic_timings(worker))
        if torch.get_float32_matmul_precision() != args.matmul_precision:
            raise RuntimeError("Matmul precision changed during the benchmark.")
        if base._outer_state_digest(model) != before or worker._compile_fallback_metrics()["inner_compile_fallback"]:
            raise RuntimeError("Outer state changed or compiler fallback.")
        result.update(outer_state_unchanged=True, compile_fallback=False, reset_checked=True)
        if args.arm in ("batched", "packed"):
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with Path(str(args.output) + ".grad.npy").open("xb") as handle:
                np.save(handle, grads, allow_pickle=False)
            with Path(str(args.output) + ".rollout.npy").open("xb") as handle:
                np.save(handle, rollout, allow_pickle=False)
        base._atomic_json(args.output, result)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--rank", type=int, choices=tuple(TRAINABLE), default=0,
                        help="LoRA rank for input and hidden critic layers, or 0 for dense.")
    parser.add_argument("--execution", choices=("mean", "sample"), default="mean")
    parser.add_argument("--matmul-precision", choices=("high", "highest"), default="high",
                        help="Torch float32 matmul precision. Use highest for a full FP32 diagnostic.")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, choices=range(3, 21), default=5)
    args = parser.parse_args(argv)
    if args.arm in LORA_EXECUTION_MODES:
        if not args.rank or not args.reference:
            parser.error("LoRA stages require a positive --rank and --reference to the matching packed JSON.")
    elif args.arm != "packed" and (args.arm == "selective") != bool(args.reference):
        parser.error("Provide --reference to the batched JSON for selective or optionally for packed.")
    return args


if __name__ == "__main__":
    run(parse_args())
