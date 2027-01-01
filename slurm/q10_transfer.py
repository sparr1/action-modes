"""Paired warm starts of frozen Q10 SAC solvers on DMControl Humanoid."""
import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import time
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from evaluate_ambi_checkpoint import (
    _close_resources, _initialize_frozen_model, _jsonable, _make_env,
    _outer_state_digest, _seed_spaces,
)
from slurm.humanoid_walk_ablation import (
    Q10_CRITIC_PROFILE, expected_workload, validate_dmc_posttanh_checkpoint,
)
from utils.ambi_research import load_preset_matrix, resolve_preset
from RL.tdmpc2_core.transfer_graph import PROTOCOL, TransferGraphController
from RL.tdmpc2_core.transfer_probes import TransferProbes

MATRIX = Path(__file__).resolve().parents[1] / "configs/research/ambi_q10_transfer.json"
TASKS = {"humanoid-walk": 300_000, "humanoid-run": 1_000_000}
RHOS = (0., .5, 1.)
GRID = list(product(TASKS, (55, 56, 57), (1, 2, 4, 8), RHOS, RHOS))
SEED = 55
PROBE_STEPS = (0, 1, *range(25, 500, 25), 499)


def cell(index):
    if type(index) is not int or not 0 <= index < len(GRID):
        raise ValueError("Invalid transfer cell")
    task, seed, rounds, actor, critic = GRID[index]
    return dict(index=index, task=task, training_seed=seed, checkpoint_step=TASKS[task],
                J=rounds, actor_rho=actor, critic_rho=critic)


def prepare(root, row, *, matrix_path=MATRIX):
    task, seed, step = row['task'], row['training_seed'], row['checkpoint_step']
    source, = [x for x in json.loads((MATRIX.parent / "checkpoints/q10_transfer.json").read_text())["checkpoints"]
               if (x['task'], x['training_seed'], x['checkpoint_step']) == (task, seed, step)]
    name = f"model:ambi_{task.replace('-', '_')}_mrsq_q10_seed{seed}_0_{step}"
    checkpoint = root / 'checkpoints' / name
    ctx = validate_dmc_posttanh_checkpoint(
        checkpoint, source["checkpoint_sha256"], source["metadata_sha256"],
        task=task, training_seed=seed, step=step, q10=True)
    matrix = load_preset_matrix(matrix_path)
    resolved = resolve_preset(matrix_path, f"ablation/j{row['J']}", matrix=matrix, checkpoint_context=ctx)
    params = resolved['algorithm_config']['alg_params']
    checks = {**Q10_CRITIC_PROFILE, "inner_batch_size": 256, "inner_rounds": row['J'],
              "inner_critic_updates_per_round": 16, "inner_actor_updates_per_round": 4,
              "inner_rollout_horizon": 3, "inner_rollouts_per_round": 128,
              "inner_replay_capacity": 5120, "inner_solve_interval": 1,
              "inner_actor_writeback_coef": 0., "inner_critic_writeback_coef": 0.,
              "critic_ensemble_backend": "vmap", "compile": True, "compile_strict": True,
              "inner_cuda_graph": True, "wandb": False, "wandb_mode": "disabled"}
    if matrix_path == MATRIX.with_name("ambi_q10_bernoulli.json"):
        checks.update(compile=False, compile_strict=False, inner_critic_bernoulli_p=0.)
    for key, value in checks.items():
        if params.get(key) != value:
            raise ValueError(f"{key} mismatch in transfer preset")
    row.update(source, protocol=PROTOCOL, matrix_sha256=hashlib.sha256(matrix_path.read_bytes()).hexdigest())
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
def verify_mix(snapshot, previous, worker, rhos):
    # Audit actual captured tensors, independent of any configuration flags.
    for initial, ref, old, rho in zip(snapshot[:2], (worker._actor_base, worker._critic_base),
                                      previous or (None, None), rhos, strict=True):
        for name, parameter in initial.named_parameters():
            base = ref.get_parameter(name)
            expected = base if rho == 0 else torch.lerp(old[name], base, 1 - rho)
            if not torch.equal(parameter, expected):
                raise RuntimeError(f"Transfer mismatch in {name}, retention {rho}")


def evaluate(root, index, cluster, smoke_steps=0, backend='compiled', *, bernoulli_study=False,
             critic_grid=False):
    started = time.perf_counter()
    commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    paired_study = bernoulli_study or critic_grid
    if critic_grid:
        from slurm import q10_critic_grid as study
        if bernoulli_study or backend != "eager":
            raise ValueError("Critic grid requires a dedicated eager evaluation")
        row = study.resolve(root, index, commit)
        matrix_path, eval_seed = study.MATRIX, row["seed"]
    elif bernoulli_study:
        from slurm import q10_bernoulli as study
        if backend != 'eager':
            raise ValueError('The Bernoulli study requires eager CUDA graph replay')
        row, matrix_path, eval_seed = study.cell(index), study.MATRIX, study.SEED
    else:
        row, matrix_path, eval_seed = cell(index), MATRIX, SEED
    masked = row.get("method") == "bernoulli"
    job = os.environ['SLURM_JOB_ID']
    path = root / (f"smoke/{job}" if smoke_steps else "results") / f"cell-{index:03d}.json"
    if path.exists():
        raise FileExistsError(path)
    if smoke_steps and not 2 <= smoke_steps < 500:
        raise ValueError("Invalid short check")
    print('Starting',row,cluster,job,commit,torch.cuda.get_device_name(),flush=True)
    checkpoint, resolved, checks = prepare(root, row, matrix_path=matrix_path)
    if critic_grid:
        # Preset seed overrides apply to the environment and the controller together.
        resolved["evaluation"].update(controller_seed=eval_seed, environment_seed=eval_seed)
    if paired_study:
        row.update(protocol=study.PROTOCOL)
        for key in ("controller_seed", "environment_seed"):
            if resolved["evaluation"][key] != eval_seed:
                raise ValueError(f"Paired study {key} mismatch")
    params = resolved['algorithm_config']['alg_params']
    eager = backend == 'eager'
    if eager:
        params.update(compile=False, compile_strict=False)
        checks.update(compile=False, compile_strict=False)
    work = expected_workload(params)
    env = _make_env(resolved)
    controller = model = None
    try:
        model, _ = _initialize_frozen_model(resolved, env, checkpoint, eval_seed, device='cuda')
        for key, value in checks.items():
            if getattr(model.cfg, key, params[key]) != value:
                raise ValueError(f"Runtime mismatch for {key}")
        before = _outer_state_digest(model)
        _seed_spaces(env, eval_seed)
        obs, _ = env.reset(seed=eval_seed)
        model._set_seed(eval_seed)
        model.agent.inner_engine.reset_for_evaluation(eval_seed, reuse_action_pool=True)
        probe = TransferProbes(model)
        rhos = (row['actor_rho'], row['critic_rho'])
        if masked:
            controller = study.BernoulliController(
                model, obs, eval_seed, row["critic_rho"], row["mask_seed"])
        else:
            controller = TransferGraphController(model, obs, eval_seed, *rhos, eager_graph=eager)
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
                if masked and t == 1:
                    mask_state = controller.mask_rng_state().clone()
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
                    if t in (0,1):
                        if masked and t == 1:
                            study.verify_mask(snapshot, old, runner.engine, expected[1],
                                              mask_state, controller.mask_rng_state())
                        else:
                            verify_mix(snapshot, old, runner.engine, expected)
                        if t==0:
                            old = tuple({n:p.detach().clone() for n,p in m.named_parameters()}
                                        for m in snapshot[2:])
                        else:
                            old = None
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
            if paired_study:
                rng_ends.append(digest(runner.rng_state.cpu().numpy()))
            print(f'Episode {episode+1} return {score:.4f}, decision {1000*np.mean(costs):.3f} ms, '
                  f'elapsed {time.perf_counter()-started:.2f}s',flush=True)
        if before != _outer_state_digest(model) or runner.calls != count*length:
            raise RuntimeError("Outer state mutation or unexpected number of solves")
        if paired_study:
            row.update(graph_rng_sha256=rng_ends,
                       retention_history=controller.retention_history() if masked else [])
            if bernoulli_study:
                study.validate_history(row, count, length)
        row.update(backend=backend, cluster=cluster, job=job, gpu=torch.cuda.get_device_name(), commit=commit,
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
    parser.add_argument("cluster", choices=('hydra','oscar'))
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--backend", choices=('compiled', 'eager'), default='compiled')
    study_group = parser.add_mutually_exclusive_group()
    study_group.add_argument("--bernoulli-study", action="store_true")
    study_group.add_argument("--critic-grid", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WANDB_MODE") != "disabled":
        raise RuntimeError("WANDB_MODE must be disabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.root, args.index, args.cluster, args.smoke_steps, args.backend,
             bernoulli_study=args.bernoulli_study, critic_grid=args.critic_grid)
