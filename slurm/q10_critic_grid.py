"""Matched Walk critic interpolation grid and locked independent validation."""
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

MATRIX = Path(__file__).resolve().parents[1] / "configs/research/ambi_q10_bernoulli.json"
PROTOCOL = "q10_walk_critic_interpolation_v1"
SEEDS = (55, 56, 57)
BUDGETS = (2, 4)
RHOS = tuple(k / 8 for k in range(9))
SCREEN = 155
HOLDOUT = 255
# Prior indices map to identical controls under the pinned seven-arm Q10 sweep.
REUSED = {27 + 9*s + k: 45 + 7*s + a
          for s in range(3) for k, a in ((0, 0), (2, 3), (4, 1), (6, 5))}
REUSED.update({69 + s: 66 + 7*s for s in range(3)})
BASE_COMMIT = "829b5d5d2d4572019bc9b394a5d1f53ee0a0cfc3"


def cell(index, selected=None):
    if type(index) is not int or index not in range(72):
        raise ValueError("Invalid critic grid index")
    if index < 54:
        group, level = divmod(index, len(RHOS))
        j, seed, rho = BUDGETS[group // 3], SEEDS[group % 3], RHOS[level]
    elif index < 63:
        j, seed, rho = (2, 4, 8)[(index - 54) // 3], SEEDS[index % 3], 0.
    elif index < 69:
        if type(selected) is not float or selected not in RHOS[1:]:
            raise ValueError("Missing or invalid selected retention")
        j, seed, rho = BUDGETS[(index - 63) // 3], SEEDS[index % 3], selected
    else:
        j, seed, rho = 8, SEEDS[index % 3], 0.
    return dict(index=index, task="humanoid-walk", training_seed=seed, checkpoint_step=300000,
                J=j, method="blend" if rho else "fresh", actor_rho=0., critic_rho=rho,
                mask_seed=None, seed=HOLDOUT if 54 <= index < 69 else SCREEN)


def select(root, commit):
    """Read only screen data, rejecting partial, stale or incorrectly paired inputs."""
    checkpoints = json.loads((MATRIX.parent / "checkpoints/q10_transfer.json").read_text())
    sources = {c["training_seed"]: c for c in checkpoints["checkpoints"]
               if c["task"] == "humanoid-walk" and c["checkpoint_step"] == 300000}
    matrix_hash = hashlib.sha256(MATRIX.read_bytes()).hexdigest()
    paired, scores = {}, {p: [] for p in RHOS[1:]}
    for i in range(54):
        d = json.loads((root / "results" / f"cell-{i:03d}.json").read_text())
        spec = cell(i)
        seed, j, p = spec["training_seed"], spec["J"], spec["critic_rho"]
        spec.update(sources[seed], index=REUSED.get(i, i), lengths=[500]*10, frozen=True,
                    backend="eager", smoke_steps=0, graph_calls=5000, matrix_sha256=matrix_hash,
                    commit=BASE_COMMIT if i in REUSED else commit,
                    protocol="q10_walk_critic_mask_comparison_v1" if i in REUSED else PROTOCOL)
        if any(d[k] != v for k, v in spec.items()) or d["retention_history"]:
            raise ValueError(f"Incompatible screen result {i}")
        if len(d["returns"]) != 10 or not all(map(math.isfinite, d["returns"])):
            raise ValueError(f"Invalid episode returns {i}")
        for key in ("initial_obs_sha256", "graph_rng_sha256", "first_action_sha256",
                    "outer_sha256", "gpu", "torch_version"):
            group = (seed, j if key in ("graph_rng_sha256", "first_action_sha256") else None, key)
            if key.endswith("_sha256") and key != "outer_sha256" and len(d[key]) != 10:
                raise ValueError(f"Missing episode hashes for {key}")
            if d[key] != paired.setdefault(group, d[key]):
                raise ValueError(f"Pairing mismatch for {key} in cell {i}")
        if p == 0:
            fresh = fmean(d["returns"])
        else:
            scores[p].append(fmean(d["returns"]) - fresh)
    gains = {p: fmean(xs) for p, xs in scores.items()}
    return max(gains, key=lambda p: (gains[p], -p)), gains


def resolve(root, index, commit):
    if 63 <= index < 69:
        selected, scores = select(root, commit)
        return dict(cell(index, selected), screen_gains=scores)
    return cell(index)
