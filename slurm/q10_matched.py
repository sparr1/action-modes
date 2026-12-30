"""Compare one-step transfer on matched roots with a common eight-round donor.

The auxiliary behavior policy executes a fresh eight-round mean action at
decisions 0,125,250,375 and frozen outer means elsewhere. At the following
observation all nine counterfactuals start from the same donor and RNG. Their
actions never affect the behavior trajectory. Each budget is an actual prefix
of the same eight-round solve. This diagnostic does not report control returns.
"""
import argparse
from copy import deepcopy
from itertools import product
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from evaluate_ambi_checkpoint import (
    _close_resources, _initialize_frozen_model, _make_env, _outer_state_digest,
    _seed_spaces,
)
from RL.tdmpc2_core.transfer_prefix import PrefixController
from RL.tdmpc2_core.transfer_score import TransferScore
from slurm.q10_transfer import (
    RHOS, SEED, cell, digest, expected_workload, prepare, publish, verify_mix,
)


PROTOCOL = "q10_matched_next_state_prefix_v1"
ROUNDS = (0, 1, 2, 4, 8)
DECISIONS = (0, 125, 250, 375)
ARMS = tuple(product(RHOS, repeat=2))


def reference_cell(group):
    if type(group) is not int or group not in range(6):
        raise ValueError("Invalid task and training seed group")
    return cell(group*36 + 27)


@torch.no_grad()
def prior_action(model, observation):
    engine = model.agent.inner_engine
    obs = model._obs_to_tensor(observation).to(model.agent.device).unsqueeze(0)
    z = engine.model.encode(obs)
    return engine.model.pi_action(
        z, policy=engine._actor_base, deterministic=True, **engine._actor_options,
    )[0].cpu().numpy()


def predict(model, obs):
    action, _ = model.predict(obs, deterministic=True, episode_start=False,
                              collect_diagnostics=False)
    if not np.isfinite(action).all() or (np.abs(action) > 1).any():
        raise RuntimeError("Invalid action")
    return action


def check_curve(curve):
    if tuple(curve) != ROUNDS or any(
            set(values) != {"mean_action_value", "stochastic_value"}
            or not all(np.isfinite(v) for v in values.values())
            for values in curve.values()):
        raise ValueError("Invalid prefix curve")


def matched(model, ctrl, score, observation, donor, seed, *, check_repeat):
    probe_seed = seed + 100000
    ref_rng = None
    rows = []
    initial = {}
    donor_states = tuple(m.state_dict() for m in donor)
    for a, c in ARMS + (ARMS[:1] if check_repeat else ()):
        ctrl.reset_episode(seed)
        ctrl.load_donor(*donor, a, c)
        action = predict(model, observation)
        prefixes = ctrl.prefixes()
        if tuple(sorted(prefixes)) != ROUNDS:
            raise RuntimeError("Missing prefix")
        verify_mix(prefixes[0], donor_states, ctrl.runner.engine, (a,c))
        if ref_rng is None:
            ref_rng = ctrl.runner.rng_state.clone()
        if not torch.equal(ctrl.runner.rng_state, ref_rng):
            raise RuntimeError("Randomness consumed differs between arms")
        curve = {j: score.measure(observation, prefixes[j][0], probe_seed) for j in ROUNDS}
        check_curve(curve)
        if initial.setdefault(a, curve[0]) != curve[0]:
            raise RuntimeError("Critic changed the pre-update actor score")
        rows.append(dict(actor_rho=a, critic_rho=c, scores=curve, action_sha256=digest(action)))
    if check_repeat and rows.pop() != rows[0]:
        raise RuntimeError("Fresh repeat changed after a full-retention solve")
    return rows


def evaluate(root, group, cluster, *, smoke=False):
    started = time.perf_counter()
    job = os.environ["SLURM_JOB_ID"]
    path = root / ("prefix-smoke/" + job if smoke else "prefix") / f"group-{group}.json"
    if path.exists():
        raise FileExistsError(path)
    ref = reference_cell(group)
    checkpoint, resolved, checks = prepare(root, ref)
    params = resolved["algorithm_config"]["alg_params"]
    for target in (params, checks):
        target.update(compile=False, compile_strict=False)
    work = expected_workload(params)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print("Starting matched roots", group, job, commit, torch.cuda.get_device_name(), flush=True)
    env = _make_env(resolved)
    model = ctrl = None
    try:
        model, _ = _initialize_frozen_model(resolved, env, checkpoint, SEED, device="cuda")
        for key, value in checks.items():
            if getattr(model.cfg, key, params[key]) != value:
                raise ValueError(f"Runtime mismatch for {key}")
        before = _outer_state_digest(model)
        _seed_spaces(env, SEED)
        obs, _ = env.reset(seed=SEED)
        model._set_seed(SEED)
        model.agent.inner_engine.reset_for_evaluation(SEED, reuse_action_pool=True)
        score = TransferScore(model)
        ctrl = PrefixController(model, obs, SEED)
        roots = []
        times = []
        setup = time.perf_counter() - started
        print(f"Prefix graph ready in {setup:.2f}s", flush=True)
        for episode in range(1 if smoke else 10):
            if episode:
                obs, _ = env.reset()
            for t in range(2 if smoke else 500):
                if t not in DECISIONS:
                    action = prior_action(model, obs)
                    obs, _, ended, trunc, _ = env.step(action)
                    if ended or bool(trunc) != (t == 499):
                        raise RuntimeError("Unexpected prior boundary")
                    continue
                tic = time.perf_counter()
                seed = 200000 + episode*500 + t
                start = digest(obs)
                ctrl.reset_episode(seed)
                action = predict(model, obs)
                for k, v in work.items():
                    if float(model.agent.last_inner_metrics.get(k,-1)) != v:
                        raise RuntimeError(f"Unexpected workload {k}")
                prefixes = ctrl.prefixes()
                verify_mix(prefixes[0], None, ctrl.runner.engine, (0.,0.))
                donor = deepcopy(prefixes[8])
                obs, _, ended, trunc, _ = env.step(action)
                if ended or trunc:
                    raise RuntimeError("Unexpected donor boundary")
                arms = matched(model, ctrl, score, obs, donor, seed+1,
                               check_repeat=not roots)
                roots.append(dict(episode=episode+1, decision=t+1,
                                  donor_seed=seed, target_seed=seed+1, probe_seed=seed+100001,
                                  donor_obs_sha256=start, donor_action_sha256=digest(action),
                                  obs_sha256=digest(obs), arms=arms))
                times.append(time.perf_counter()-tic)
                print(f"Root {len(roots)} in {times[-1]:.2f}s, "
                      f"elapsed {time.perf_counter()-started:.2f}s", flush=True)
        if (len(roots) != (1 if smoke else 40)
                or ctrl.runner.calls != 1+10*len(roots)
                or _outer_state_digest(model) != before):
            raise RuntimeError("Unexpected solve count or outer mutation")
        info = {k: v for k,v in ref.items()
                if k not in {"index","actor_rho","critic_rho","J","protocol"}}
        publish(path, dict(**info, group=group, protocol=PROTOCOL, backend="eager",
                           commit=commit, cluster=cluster, job=job, gpu=torch.cuda.get_device_name(),
                           outer_sha256=before, frozen=True, smoke=smoke, seed=SEED, roots=roots,
                           setup_s=setup, graph_calls=ctrl.runner.calls, times=times,
                           elapsed_s=time.perf_counter()-started,
                           peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        print("Complete", group, flush=True)
    finally:
        if ctrl is not None:
            ctrl.close()
        _close_resources(model, env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", type=int)
    parser.add_argument("cluster", choices=("hydra", "oscar"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WANDB_MODE") != "disabled":
        raise RuntimeError("W&B must be disabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    evaluate(args.root, args.group, args.cluster, smoke=args.smoke)
