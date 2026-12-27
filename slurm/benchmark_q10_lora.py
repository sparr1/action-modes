"""Time one Humanoid Walk Q10 critic variant. Run each in a fresh process on one GPU."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from evaluate_ambi_checkpoint import _initialize_frozen_model, _make_env, _outer_state_digest
from RL.tdmpc2_core.common.lora import LoRARLLinear
from RL.tdmpc2_core.frozen_graph import MeanActionGraph
from RL.tdmpc2_core.inner_improvement import InnerImprovementEngine
from RL.tdmpc2_core.whole_inner_graph import validate_training_graph
from slurm.humanoid_walk_ablation import WALK_Q10_GRID_MATRIX, validate_dmc_posttanh_checkpoint
from utils.ambi_research import load_preset_matrix, resolve_preset
from utils.eval_series import _atomic_json, _file_digest


# rank, preflight the dense heads too, torch.compile (every arm uses CUDA graph replay).
ARMS = {
    "dense": (0, False, True),
    "dense-batched": (0, True, True),
    "lora96": (96, False, True),
    "lora96-batched": (96, True, True),
    "lora16-batched": (16, True, True),
    "lora96-uncompiled": (96, True, False),
}


def configure(parameters, arm):
    rank, _, compiled = ARMS[arm]
    parameters.update(
        wandb=False, wandb_mode="disabled", compile=compiled, compile_strict=compiled,
        inner_cuda_graph=True, critic_ensemble_backend="vmap",
        inner_critic_adaptation="lora_rl" if rank else "clone",
    )
    if rank:
        parameters.update(inner_critic_lora_layers="input_hidden", inner_critic_lora_rank=rank,
                          inner_critic_lora_scale=1., inner_critic_lora_weight_decay=2e-4)


def prepare_worker(agent, arm):
    rank, batch_dense, compiled = ARMS[arm]
    worker = InnerImprovementEngine(agent)
    worker._whole_graph_worker = True
    if compiled:
        validate_training_graph(worker, frozen_mean_evaluation=True)
    if batch_dense:
        worker._critic_base.enable_dense_vmap()
        prepare = worker._prepare_workspace

        def preflight(*, t0):
            prepare(t0=t0)
            if not rank:
                worker.state.critic.enable_dense_vmap()
            worker.state.critic_target.enable_dense_vmap()

        worker._prepare_workspace = preflight
    return worker


def summary(times):
    return {"median_ms": statistics.median(times), "min_ms": min(times),
            "max_ms": max(times), "samples_ms": times}


def measure_graph(operation, repetitions):
    """Capture individual passes after the complete solve. Keep buffers alive."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            output = operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = operation()
    for _ in range(10):
        graph.replay()
    samples = []
    for _ in range(9):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repetitions):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / repetitions)
    if output is not None and not torch.isfinite(output).all():
        raise RuntimeError("Nonfinite critic measurement.")
    return summary(samples)


def critic_timings(worker):
    # The solve is finished. Its action-scoped modules and populated latent
    # replay are now in the private pool. Never run another solve on this worker.
    state = worker._action_pool
    if state.replay.size != 3072 or state.critic is None:
        raise RuntimeError("Expected a populated J8/N128/H3 action workspace.")
    worker.state = state
    inputs = torch.cat((state.replay.z[:256], state.replay.action[:256]), dim=-1).contiguous()

    @torch.no_grad()
    def forward():
        return state.critic(inputs)

    def update():
        return worker._run_update_counts(
            critic_count=1, actor_count=0, temperature_count=0
        )[0]["critic_loss"]

    def target():
        worker._maybe_update_targets(critic_updated=True, actor_updated=False)

    actor_inputs = inputs.detach().requires_grad_()

    def actor_q_input_grad():
        # Isolate the actor's Q path, including its backward into the joint
        # input but excluding the policy, Q decoding and optimizer. Reuse
        # the post-step online weights produced by the preceding target EMA.
        logits = state.critic.forward_detached(actor_inputs)
        return torch.autograd.grad(logits.sum(), actor_inputs)[0]

    # Forward includes inherited dropout, with no gradient tape. The full step
    # also samples replay, constructs SAC targets, backpropagates, clips,
    # updates the optimizer and performs one dense target EMA.
    forward_ms = measure_graph(forward, 100)
    update_ms = measure_graph(update, 32)
    before = state.critic_target_steps
    target_ms = measure_graph(target, 100)
    if state.critic_target_steps == before:
        raise RuntimeError("Target update was skipped.")
    actor_q_ms = measure_graph(actor_q_input_grad, 100)
    return dict(forward=forward_ms, critic_update=update_ms, target_ema=target_ms,
                actor_q_input_grad=actor_q_ms)


def solve_timings(runner, roots, repeats):
    first = runner(roots[0])[0].detach().clone()
    runner.reset_rng()
    repeat = runner(roots[0])[0].detach().clone()
    torch.testing.assert_close(first, repeat, atol=1e-5, rtol=1e-5)
    if not torch.isfinite(first).all():
        raise RuntimeError("Nonfinite action.")
    for root in roots[:3]:
        runner(root)
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for root in roots:
            action, metrics, _ = runner(root)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start) / len(roots))
        if not torch.isfinite(action).all():
            raise RuntimeError("Nonfinite action.")
    expected = dict(inner_model_steps=3072, inner_critic_optimizer_steps=128,
                    inner_actor_optimizer_steps=32, inner_compile_fallback=0)
    for key, value in expected.items():
        if float(metrics[key]) != value:
            raise RuntimeError(f"Unexpected {key}: {metrics[key]}")
    return summary(times)


def run(args):
    if os.getenv("WANDB_MODE") != "disabled" or not torch.cuda.is_available():
        raise RuntimeError("Requires WANDB_MODE=disabled and a scheduled CUDA GPU.")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(55)
    context = validate_dmc_posttanh_checkpoint(
        args.checkpoint, args.checkpoint_sha256, args.metadata_sha256,
        task="humanoid-walk", training_seed=55, step=300000, q10=True,
    )
    matrix = load_preset_matrix(WALK_Q10_GRID_MATRIX)
    resolved = resolve_preset(WALK_Q10_GRID_MATRIX, "ablation/j8-c16-a4", matrix=matrix,
                              checkpoint_context=context)
    configure(resolved["algorithm_config"]["alg_params"], args.arm)
    rank, dense_batched, compiled = ARMS[args.arm]
    with ExitStack() as stack:
        env = stack.enter_context(_make_env(resolved))
        model, _ = _initialize_frozen_model(resolved, env, args.checkpoint, 55, device="cuda")
        if hasattr(model, "close"):
            stack.callback(model.close)
        cfg = model.cfg
        if (cfg.wandb or cfg.wandb_mode != "disabled" or cfg.compile != compiled
                or cfg.inner_batch_size != 256 or cfg.inner_critic_target_update_interval != 1
                or cfg.inner_replay_capacity != 5120 or cfg.inner_bootstrap_source != "inner_target"):
            raise RuntimeError("Unexpected runtime configuration.")
        before = _outer_state_digest(model)
        worker = prepare_worker(model.agent, args.arm)
        with torch.no_grad():
            roots = []
            for i in range(8):
                obs, _ = env.reset(seed=55 + i)
                roots.append(model.agent.model.encode(model._obs_to_tensor(obs).to("cuda").unsqueeze(0)))
        runner = MeanActionGraph(worker, roots[0], warmup=4, seed=55)
        solve = solve_timings(runner, roots, args.repeats)
        pool = worker._action_pool
        adapters = [m for m in pool.critic.modules() if isinstance(m, LoRARLLinear)]
        if len(adapters) != (20 if rank else 0) or any(
            m.rank != rank or m.base.weight.requires_grad or not torch.count_nonzero(m.lora_B)
            for m in adapters
        ):
            raise RuntimeError("Wrong or inactive adapters.")
        result = dict(
            arm=args.arm, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda, rank=rank, compile=compiled, batch_dense=dense_batched,
            checkpoint_step=300000, checkpoint_sha256=args.checkpoint_sha256,
            metadata_sha256=args.metadata_sha256, matrix_sha256=_file_digest(WALK_Q10_GRID_MATRIX),
            job=os.environ.get("SLURM_JOB_ID"), graph_replays=runner.calls,
            warmup_seconds=runner.warmup_seconds, capture_seconds=runner.capture_seconds,
            trainable_critic_parameters=pool.critic_trainable_count,
            timed_solves=args.repeats * len(roots), solve=solve,
        )
        print("Whole solve ms", solve["median_ms"], flush=True)
        result.update(critic_timings(worker))
        if _outer_state_digest(model) != before or worker._compile_fallback_metrics()["inner_compile_fallback"]:
            raise RuntimeError("Outer state changed or unexpected compiler fallback.")
        result.update(outer_state_unchanged=True, compile_fallback=False, reset_checked=True)
        _atomic_json(args.output, result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, choices=range(3, 21), default=5)
    run(parser.parse_args())
