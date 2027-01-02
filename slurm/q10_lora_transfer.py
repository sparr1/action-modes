"""Factorial and adapter-only LoRA critic transfer on frozen Q10 Walk checkpoints."""
import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from evaluate_ambi_checkpoint import (
    _close_resources, _initialize_frozen_model, _jsonable, _make_env,
    _outer_state_digest, _seed_spaces,
)
from slurm.humanoid_walk_ablation import (
    Q10_CRITIC_PROFILE, Q10_LORA_INHERITED, expected_workload, validate_dmc_posttanh_checkpoint,
)
from utils.ambi_research import load_preset_matrix, resolve_preset
from RL.tdmpc2_core.lora_transfer_graph import PROTOCOL, MODES, LoRATransferGraphController
from RL.tdmpc2_core.transfer_probes import TransferProbes

MATRIX = Path(__file__).resolve().parents[1] / "configs/research/ambi_q10_lora_transfer.json"
LR_MATRIX = MATRIX.with_name("ambi_q10_lora_lr.json")
SEED = 255
RHO = 0.5
RANK = 32
GRID = [(j, seed, mode) for j in (2, 4, 8) for seed in (55, 56, 57)
        for mode in (MODES if j != 8 else ("fresh",))]
ADAPTER_GRID = [(rank, seed, rho) for rank in (8, 16, 32) for seed in (55, 56, 57)
                for rho in (0., .25, .5, .75, 1.)]
PROBE_STEPS = (0, 1, *range(25, 500, 25), 499)


def cell(index):
    if type(index) is not int or not 0 <= index < len(GRID):
        raise ValueError("Invalid LoRA transfer cell")
    rounds, seed, method = GRID[index]
    return dict(index=index, task="humanoid-walk", training_seed=seed, checkpoint_step=300_000,
                J=rounds, method=method, rank=RANK, actor_rho=0.,
                adapter_rho=RHO if method in ("adapters", "full") else 0.,
                auxiliary_rho=RHO if method in ("auxiliary", "full") else 0.)


def adapter_cell(index, *, rounds=8):
    """Use a fixed six- or eight-round budget. Zero restores the ordinary fresh LoRA solver."""
    if type(rounds) is not int or rounds not in (6, 8):
        raise ValueError("Expected six or eight refinement rounds")
    if type(index) is not int or not 0 <= index < len(ADAPTER_GRID):
        raise ValueError("Invalid adapter cell")
    rank, seed, rho = ADAPTER_GRID[index]
    return dict(index=index, task="humanoid-walk", training_seed=seed, checkpoint_step=300_000,
                J=rounds, method="adapters" if rho else "fresh", rank=rank,
                actor_rho=0., adapter_rho=rho, auxiliary_rho=0.)


def lr_cell(index):
    """Vary just the adapter learning rate within each fresh rank-32 block."""
    spec = LR_MATRIX.read_bytes()
    cfg = json.loads(spec)
    grid = [(j, seed, lr) for j in cfg["rounds"] for seed in cfg["training_seeds"]
            for lr in cfg["adapter_lrs"]]
    if type(index) is not int or not 0 <= index < len(grid):
        raise ValueError("Invalid learning-rate cell")
    rounds, seed, lr = grid[index]
    if cfg["rank"] != RANK or rounds not in (2, 4):
        raise ValueError("Unexpected learning-rate study rank or budget")
    control = cell(GRID.index((rounds, seed, "fresh")))
    return dict(control, index=index, adapter_lr=lr, lr_matrix_sha256=hashlib.sha256(spec).hexdigest())


def check_optimizer_lrs(pool, adapter_lr):
    """Audit the actual per-parameter rates used to capture the graph."""
    rates = {}
    for component in ("actor", "critic"):
        module = getattr(pool, component)
        optimizer = getattr(pool, component + "_optim")
        lookup = {id(p): float(group["lr"]) for group in optimizer.param_groups for p in group["params"]}
        for name, p in module.named_parameters():
            if p.requires_grad:
                suffix = name.rsplit(".", 1)[-1]
                key = suffix if suffix in ("lora_A", "lora_B") else component
                value = lookup.pop(id(p))
                if rates.setdefault(key, value) != value:
                    raise RuntimeError(f"Inconsistent learning rates for {key}")
        if lookup:
            raise RuntimeError(f"Unexpected {component} optimizer parameters")
    if rates != dict(lora_A=adapter_lr, lora_B=adapter_lr, actor=.0003, critic=.0003):
        raise RuntimeError(f"Unexpected learning rates: {rates}")
    return rates


def prepare(root, row):
    task, seed, step = row['task'], row['training_seed'], row['checkpoint_step']
    inventory = json.loads((MATRIX.parent / "checkpoints/q10_lora_walk.json").read_text())["checkpoints"]
    source, = [x for x in inventory
               if (x['task'], x['training_seed'], x['checkpoint_step']) == (task, seed, step)]
    name = f"model:ambi_humanoid_walk_mrsq_q10_seed{seed}_0_{step}"
    checkpoint = root / 'checkpoints' / name
    ctx = validate_dmc_posttanh_checkpoint(
        checkpoint, source["checkpoint_sha256"], source["metadata_sha256"],
        task=task, training_seed=seed, step=step, q10=True)
    matrix = load_preset_matrix(MATRIX)
    resolved = resolve_preset(MATRIX, f"ablation/j{row['J']}", matrix=matrix, checkpoint_context=ctx)
    params = resolved['algorithm_config']['alg_params']
    # Keep the same base preset and evaluation stream as the paired J8 controls.
    if params["inner_critic_lora_rank"] != RANK or row["rank"] not in (8, 16, 32):
        raise ValueError("Unexpected base or study LoRA rank")
    params["inner_critic_lora_rank"] = row["rank"]
    checks = {**Q10_CRITIC_PROFILE, "inner_batch_size": 256, "inner_rounds": row['J'],
              "inner_critic_updates_per_round": 16, "inner_actor_updates_per_round": 4,
              "inner_rollout_horizon": 3, "inner_rollouts_per_round": 128,
              "inner_replay_capacity": 5120, "inner_solve_interval": 1,
              "inner_actor_writeback_coef": 0., "inner_critic_writeback_coef": 0.,
              "critic_ensemble_backend": "vmap", "compile": False, "compile_strict": False,
              "inner_cuda_graph": True, "wandb": False, "wandb_mode": "disabled"}
    checks.update(inner_critic_lora_rank=row["rank"], inner_actor_adaptation="clone",
                  inner_critic_adaptation="lora_rl", inner_critic_execution="packed",
                  inner_critic_lora_layers="input_hidden", inner_critic_lora_scale=1.,
                  inner_critic_lora_weight_decay=.0002, inner_critic_lr=.0003,
                  inner_actor_lr=.0003, inner_critic_target_tau=.01,
                  inner_critic_target_update_interval=1, inner_temperature_mode="inherit_outer",
                  inner_replay_scope="action")
    for key, expected in dict(environment_seed=SEED, controller_seed=SEED, num_episodes=10,
                              episode_sampling="consecutive", execution_action="mean",
                              max_steps=500, execution_backend="frozen_mean_cuda_graph_v1").items():
        if resolved["evaluation"][key] != expected:
            raise ValueError(f"{key} mismatch in LoRA evaluation")
    for key, value in checks.items():
        if params.get(key) != value:
            raise ValueError(f"{key} mismatch in transfer preset")
    row.update(source, protocol=PROTOCOL, matrix_sha256=hashlib.sha256(MATRIX.read_bytes()).hexdigest())
    return checkpoint, resolved, checks


def digest(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(json.dumps(dict(shape=x.shape, dtype=str(x.dtype)),
                                     sort_keys=True).encode() + x.tobytes()).hexdigest()


def publish(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(row, stream, allow_nan=False)
    try:
        os.link(stream.name, path)
    finally:
        os.unlink(stream.name)


@torch.no_grad()
def verify_mix(raw, previous, worker, rhos):
    """Check realized captured parameters against the last online solution."""
    actor, critic = raw[:2]
    adapter, auxiliary = rhos
    for name, value in actor.named_parameters():
        if not torch.equal(value, worker._actor_base.get_parameter(name)):
            raise RuntimeError(f"Stale actor parameter {name}")
    for name, value in critic.named_parameters():
        if name.endswith(".lora_A"):
            if not adapter:
                if not torch.isfinite(value).all() or not torch.count_nonzero(value):
                    raise RuntimeError(f"Invalid A initialization in {name}")
                continue
            expected = previous[name]
        elif name.endswith(".lora_B"):
            expected = previous[name] * adapter if adapter else torch.zeros_like(value)
        else:
            base = worker._critic_base.get_parameter(name.replace(".base.", "."))
            frozen = name.endswith(".base.weight")
            expected = base if frozen or not auxiliary else torch.lerp(previous[name], base, 1 - auxiliary)
        if not torch.equal(value, expected):
            raise RuntimeError(f"LoRA transfer mismatch in {name}, retention {rhos}")


def workload(params):
    work = expected_workload(params)
    critic_steps = work["inner_critic_optimizer_steps"]
    # Two rank-r pairs per Q head, plus biases, normalizations and output heads.
    count = 10 * (params["inner_critic_lora_rank"] * (533 + 3*512) + 6*512 + 513*101)
    work.update(inner_critic_trainable_params=count, inner_actor_trainable_params=548_906,
                inner_critic_target_updates=critic_steps, inner_temperature_optimizer_steps=0,
                inner_replay_draws=256 * (critic_steps + work["inner_actor_optimizer_steps"]))
    return work


def evaluate(root, index, smoke_steps=0, *, adapter_sweep=False, lr_sweep=False,
             rounds=8, cluster="oscar"):
    started = time.perf_counter()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not adapter_sweep and rounds != 8:
        raise ValueError("A fixed budget requires the adapter sweep")
    if lr_sweep and adapter_sweep:
        raise ValueError("Choose only one LoRA sweep")
    if lr_sweep:
        row = lr_cell(index)
    else:
        row = adapter_cell(index, rounds=rounds) if adapter_sweep else cell(index)
    eval_seed = SEED
    job = os.environ['SLURM_JOB_ID']
    path = root / (f"smoke/{job}" if smoke_steps else "results") / f"cell-{index:03d}.json"
    if path.exists():
        raise FileExistsError(path)
    if smoke_steps and not 2 <= smoke_steps < 500:
        raise ValueError("Invalid short check")
    print('Starting', row, job, commit, torch.cuda.get_device_name(), flush=True)
    checkpoint, resolved, checks = prepare(root, row)
    params = resolved['algorithm_config']['alg_params']
    work = workload(params)
    env = _make_env(resolved)
    controller = model = None
    try:
        model, _ = _initialize_frozen_model(resolved, env, checkpoint, eval_seed, device='cuda')
        for key, value in {**checks, **Q10_LORA_INHERITED}.items():
            if getattr(model.cfg, key, params.get(key)) != value:
                raise ValueError(f"Runtime mismatch for {key}")
        before = _outer_state_digest(model)
        _seed_spaces(env, eval_seed)
        obs, _ = env.reset(seed=eval_seed)
        model._set_seed(eval_seed)
        model.agent.inner_engine.reset_for_evaluation(eval_seed, reuse_action_pool=True)
        probe = TransferProbes(model)
        rhos = (row["adapter_rho"], row["auxiliary_rho"])
        controller = LoRATransferGraphController(
            model, obs, eval_seed, row["method"], max(rhos), adapter_lr=row.get("adapter_lr"))
        if lr_sweep:
            row["optimizer_lrs"] = check_optimizer_lrs(
                controller.runner.engine._action_pool, row["adapter_lr"])
        rng_ends = []
        controller.reset_episode(eval_seed)
        runner = controller.runner
        count, length = (2, smoke_steps) if smoke_steps else (10, 500)
        setup = time.perf_counter() - started
        print(f'Graph ready in {setup:.2f}s',flush=True)
        returns, starts, first, probes, costs = [], [], [], [], []
        probe_s = 0.
        for episode in range(count):
            if episode:
                obs, _ = env.reset()
                controller.begin_episode()
            starts.append(digest(obs))
            score = 0.
            old = None
            for t in range(length):
                tic = time.perf_counter()
                a, _ = model.predict(obs, deterministic=True, episode_start=t == 0, collect_diagnostics=False)
                costs.append(time.perf_counter()-tic)
                if not np.isfinite(a).all() or (np.abs(a)>1.).any():
                    raise RuntimeError("Invalid action")
                expected = rhos if t else (0.,0.)
                if controller.applied_rhos != expected:
                    raise RuntimeError("Stale donor or transfer missing")
                if not t:
                    first.append(digest(a))
                    metrics = model.agent.last_inner_metrics
                    for k, v in work.items():
                        if float(metrics.get(k,-1)) != v:
                            raise RuntimeError(f"Expected {k}={v}, received {metrics.get(k)}")
                if t in PROBE_STEPS or (smoke_steps and t==length-1):
                    tic = time.perf_counter()
                    snapshot = controller.snapshot()
                    if t in (0, 1):
                        raw = controller.raw_snapshot()
                        verify_mix(raw, old, runner.engine, expected)
                        old = ({n: p.detach().clone() for n, p in raw[3].named_parameters()}
                               if t == 0 else None)
                    seed = 910_000 + episode*500 + t
                    rng = runner.rng_state.clone()
                    result = probe.measure(obs, snapshot, seed)
                    if not torch.equal(rng,runner.rng_state):
                        raise RuntimeError("Probe affected graph RNG")
                    probes.append(dict(episode=episode+1,decision=t,seed=seed,**result))
                    probe_s += time.perf_counter()-tic
                obs, r, terminated, truncated, _ = env.step(a)
                if terminated or bool(truncated) != (t==499):
                    raise RuntimeError("Unexpected episode boundary")
                score += float(r)
            if not math.isfinite(score):
                raise RuntimeError("Invalid return")
            returns.append(score)
            rng_ends.append(digest(runner.rng_state.cpu().numpy()))
            print(f'Episode {episode+1} return {score:.4f}, decision {1000*np.mean(costs):.3f} ms, '
                  f'elapsed {time.perf_counter()-started:.2f}s',flush=True)
        if before != _outer_state_digest(model) or runner.calls != count*length:
            raise RuntimeError("Outer state mutation or unexpected number of solves")
        row.update(graph_rng_sha256=rng_ends, backend="eager", cluster=cluster,
                   job=job, gpu=torch.cuda.get_device_name(), commit=commit,
                   torch_version=str(torch.__version__), config=_jsonable(vars(model.cfg)),
                   seed=eval_seed, smoke_steps=smoke_steps, frozen=True, outer_sha256=before,
                   setup_s=setup, workload=work, graph_calls=runner.calls, returns=returns,
                   lengths=[length]*count, initial_obs_sha256=starts, first_action_sha256=first,
                   decision_ms=1000*float(np.mean(costs)), control_seconds_per_episode=[
                       sum(costs[i:i+length]) for i in range(0,len(costs),length)],
                   probe_s=probe_s, probes=probes, elapsed_s=time.perf_counter()-started,
                   cpu_s=time.process_time(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated())
        publish(path, row)
        print('Complete',index,row['elapsed_s'],row['cpu_s'],row['peak_rss_kib'],flush=True)
    finally:
        if controller is not None:
            controller.close()
        _close_resources(model, env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke-steps", type=int, default=0)
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--adapter-sweep", action="store_true",
                       help="Select the rank-by-retention grid instead of the component study.")
    sweep.add_argument("--lr-sweep", action="store_true",
                       help="Vary both adapter rates together on fresh rank-32 critics.")
    parser.add_argument("--rounds", type=int, choices=(6, 8), default=8)
    parser.add_argument("--cluster", choices=("oscar", "hydra"), default="oscar")
    args = parser.parse_args()
    if os.environ.get("WANDB_MODE") != "disabled":
        raise RuntimeError("WANDB_MODE must be disabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.root, args.index, args.smoke_steps, adapter_sweep=args.adapter_sweep,
             lr_sweep=args.lr_sweep, rounds=args.rounds, cluster=args.cluster)
