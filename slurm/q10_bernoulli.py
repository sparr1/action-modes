"""Frozen Humanoid Walk controls for scalar Bernoulli transfer between decisions.

The actor is always fresh. For each training seed the three Bernoulli arms
threshold the same independent uniforms at the three retention probabilities.
Keep the original J2 and fresh J3 indices stable when adding budgets.
"""
import math
from pathlib import Path

import torch

from RL.tdmpc2_core.bernoulli_graph import BernoulliController


MATRIX = Path(__file__).resolve().parents[1] / "configs/research/ambi_q10_bernoulli.json"
PROTOCOL = "q10_walk_critic_mask_comparison_v1"
SEED = 155
TRAINING_SEEDS = (55, 56, 57)
ARMS = (
    (2, "fresh", 0.),
    (2, "blend", .5),
    (2, "bernoulli", .5),
    (3, "fresh", 0.),
    (2, "blend", .25),
    (2, "bernoulli", .25),
    (2, "blend", .75),
    (2, "bernoulli", .75),
)


# Preserve the original 24 file identities. Each extra budget adds three
# checkpoint groups with exactly the same seven methods as J2.
EXTRA_BUDGETS = (1, 4, 8)
GRID = tuple((seed, *arm) for seed in TRAINING_SEEDS for arm in ARMS) + tuple(
    (seed, j, method, p)
    for j in EXTRA_BUDGETS
    for seed in TRAINING_SEEDS
    for original_j, method, p in ARMS if original_j == 2
)


def cell(index):
    if type(index) is not int or not 0 <= index < len(GRID):
        raise ValueError("Invalid Bernoulli study cell")
    seed, j, method, p = GRID[index]
    return dict(index=index, task="humanoid-walk", training_seed=seed,
                checkpoint_step=300000, J=j, method=method, actor_rho=0.,
                critic_rho=p, mask_seed=810000+seed if method == "bernoulli" else None)


@torch.no_grad()
def verify_mask(snapshot, previous, worker, probability, before, after):
    """Check the captured initialization against independent draws on decision 1."""
    actor, critic = snapshot[:2]
    for name, param in actor.named_parameters():
        if not torch.equal(param, worker._actor_base.get_parameter(name)):
            raise RuntimeError("Actor retained weights across decisions")
    rng = torch.Generator(device=next(critic.parameters()).device)
    rng.set_state(before)
    for name, param in critic.named_parameters():
        prior = worker._critic_base.get_parameter(name)
        keep = torch.rand(param.shape, generator=rng, device=param.device) < probability
        expected = torch.where(keep, previous[1][name], prior)
        if not torch.equal(param, expected):
            raise RuntimeError(f"Bernoulli mask mismatch in {name}")
    if not torch.equal(after, rng.get_state()):
        raise RuntimeError("Unexpected Bernoulli RNG advancement")


def validate_history(row, count, length):
    """Audit episode resets and the realized scalar retention distribution."""
    history = row["retention_history"]
    if row["method"] != "bernoulli":
        if history:
            raise RuntimeError("Unexpected masks on a control")
        return
    if len(history) != count*length or any(history[::length]):
        raise RuntimeError("Missing retention data or transfer at reset")
    eligible = [v for i, v in enumerate(history) if i % length]
    if not all(math.isfinite(v) and 0 < v < 1 for v in eligible):
        raise RuntimeError("Invalid sampled retention")
    if len(set(eligible)) == 1 or abs(sum(eligible)/len(eligible) - row["critic_rho"]) > .005:
        raise RuntimeError("Realized retention is constant or off target")
