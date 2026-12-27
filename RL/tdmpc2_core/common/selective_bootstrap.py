"""Fixed-shape, row-selective bootstrap for the dense finite-horizon SAC solve.

For B rows, reserve H=ceil(B/2) slots per branch and one H-slot overflow.
At most one branch can overflow. Its identity stays on the device. This costs
3H Q rows instead of 2B and works even when every sample is a tail.
The padding avoids data-dependent shapes, host synchronization and resampling.
"""

import torch

from .ensemble_vmap import (
    ensemble_vmap_spec, grouped_vmap_spec, packed_forward, stack_parameters,
)
from .layers import NormedLinear


def check_selective_modules(model, actor, target):
    """Validate the supported policy pair and functional critic forwards."""
    # Checkpoint loading can change the outer policy's effective bounds.
    # Restrict this experiment to the validated matched-policy recipe.
    if (model._log_std_min_value != model.cfg.inner_log_std_min
            or model._log_std_max_value != model.cfg.inner_log_std_max
            or model._log_std_mapping != model.cfg.inner_log_std_mapping):
        raise ValueError("Selective bootstrap requires identical loaded policy bounds and mapping.")
    policies = (actor, model._pi)
    spec = ensemble_vmap_spec(policies, NormedLinear)
    if spec is None or any(isinstance(m, torch.nn.Dropout) for p in policies for m in p.modules()):
        raise ValueError("Selective bootstrap requires matching dropout-free dense policies.")
    if (len(model._Qs) != len(target)
            or grouped_vmap_spec((model._Qs, target), NormedLinear) is None
            or any(m.training for m in target.modules())):
        raise ValueError("Selective bootstrap requires matching eval-mode prior and target critics.")


def route_rows(horizon_end):
    """Map each input row to its unique slot, with no data-dependent Python."""
    tail = horizon_end.reshape(-1).bool()
    size = tail.shape[0]
    half = (size + 1) // 2
    count = tail.long().cumsum(0)
    inner_rank = torch.arange(size, device=tail.device) - count
    rank = torch.where(tail, count - 1, inner_rank)
    # Slots [0,H), [H,2H), [2H,3H) are inner, prior, and overflow respectively.
    slots = rank + half * (tail | (rank >= half)).long()
    return slots, count[-1] > half


def _select_parameters(inner, prior, overflow_prior):
    return {k: torch.where(overflow_prior, prior[k], value) for k, value in inner.items()}


def selective_bootstrap(model, target, packed_prior, next_z, next_action, prior_action,
                        horizon_end, reduction):
    """Route only Q inputs. Keep both policy forwards at their ordinary size.

    Changing the policy GEMM layout before the critic can perturb the sampled
    action after many adaptation steps, even with identical bootstrap noise.
    """
    slots, overflow_prior = route_rows(horizon_end)
    half = (next_z.shape[0] + 1) // 2
    action = torch.where(horizon_end.bool(), prior_action, next_action)
    rows = model.joint_input(next_z, action)
    padded = rows.new_zeros(3 * half, rows.shape[-1]).index_copy_(0, slots, rows)
    inner_x, prior_x, extra_x = padded.split(half, dim=0)
    prior_params, spec = packed_prior
    inner_params = stack_parameters(target.modules_list, detached=True)
    extra_params = _select_parameters(inner_params, prior_params, overflow_prior)
    logits = torch.cat((
        packed_forward((inner_params, spec), inner_x),
        packed_forward(packed_prior, prior_x),
        packed_forward((extra_params, spec), extra_x),
    ), dim=1)
    # Restore replay order before the ordinary decode, reduction and loss.
    values = model.q_backend.decode(logits.index_select(1, slots))
    return model.q_backend.reduce(values, reduction)
