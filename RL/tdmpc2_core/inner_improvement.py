"""Componentized AMBI inner-loop improvement strategies.

Inner learner state in this module is private to action selection. The optional
training-only prior-writeback ablation can mutate the outer actor and online
critic in place after action selection; outer optimizer state, target critics,
the rest of the world model, and the entropy coefficient remain untouched.
"""

from copy import deepcopy
from contextlib import nullcontext
from dataclasses import dataclass, field, fields as dataclass_fields, replace
import math
import time
import warnings

import torch

from .common import init as td_init
from .common import math as td_math
from .common.ensemble_vmap import pack_frozen_ensemble, packed_forward
from .common.selective_bootstrap import check_selective_modules, selective_bootstrap
from .common.compile_regions import CompileRegion
from .common.bernoulli_transfer import reset_critic_with_bernoulli_
from .common.entropy import policy_entropy
from .common.policy_diagnostics import (
    entropy_coefficient_diagnostics,
    policy_sample_diagnostics,
)
from .common.control_sources import (
    actor_module, actor_options, actor_owner, critic_module, critic_owner, source_metadata,
)
from .common.inner_utils import (
    InnerRNG,
    allocate_across_rounds,
    updates_for_transitions,
    rebase_clone_with_target_,
    trainable_parameter_count,
)
from .common.latent_buffer import LatentReplayBuffer
from .common.latent_trajectory_buffer import LatentTrajectoryReplayBuffer
from .inner_retrace import RetraceInnerMixin
from .common.horizon_conditioning import reset_horizon_module, widen_horizon_module
from .common.scale import percentile_range
from .common.lora import (
    LORA_EXECUTION_MODES,
    dense_lora_rl_critic,
    prepare_lora_packs_,
    update_packed_lora_target_,
    lora_rl_parameter_groups,
    make_lora_rl_critic,
    reset_lora_rl_adapters_,
    reset_lora_rl_critic_,
    trainable_parameters,
    update_lora_rl_target_,
)
from .common.parameter_noise import (
    adapt_parameter_noise_stddev,
    classify_parameter_noise_actor,
    make_perturbed_actor_parameters,
    parameter_noise_action_rms,
    population_actor_mean_raw,
    sample_parameter_deltas,
)
from .common.training_state import (
    preflight_adam_state,
    preflight_module_state,
    require_exact_keys,
    require_mapping,
    require_tensor,
)


_INNER_ALPHA_FLOOR = 1e-8
_INNER_LOG_ALPHA_FLOOR = math.log(_INNER_ALPHA_FLOOR)
_PARAMETER_NOISE_FUNCTIONAL_CHUNK_SIZE = 8


@torch.no_grad()
def polyak_update(source, target, tau):
    tau = float(tau)
    source_parameters = [parameter.detach() for parameter in source.parameters()]
    target_parameters = list(target.parameters())
    if tau == 1.0:
        torch._foreach_copy_(target_parameters, source_parameters)
    else:
        torch._foreach_lerp_(target_parameters, source_parameters, tau)
    for source_buffer, target_buffer in zip(source.buffers(), target.buffers()):
        target_buffer.copy_(source_buffer)


@dataclass
class InnerWorkspace:
    actor: torch.nn.Module | None = None
    actor_anchor: torch.nn.Module | None = None
    critic: torch.nn.Module | None = None
    critic_anchor: torch.nn.Module | None = None
    critic_target: torch.nn.Module | None = None
    actor_target: torch.nn.Module | None = None
    actor_optim: torch.optim.Optimizer | None = None
    critic_optim: torch.optim.Optimizer | None = None
    log_alpha: torch.nn.Parameter | None = None
    alpha_fixed: torch.Tensor | None = None
    # Decoded composition U + c W; independent of any later inner alpha.
    value_composition: torch.Tensor | None = None
    value_roles: tuple[str, ...] | None = None
    temperature_optim: torch.optim.Optimizer | None = None
    replay: LatentReplayBuffer | LatentTrajectoryReplayBuffer | None = None
    outer_version: int = -1
    critic_steps: int = 0
    critic_lifetime_steps: int = 0
    actor_steps: int = 0
    actor_lifetime_steps: int = 0
    temperature_steps: int = 0
    temperature_lifetime_steps: int = 0
    target_steps: int = 0
    critic_target_steps: int = 0
    actor_target_steps: int = 0
    replay_draws: int | torch.Tensor = 0
    policy_evaluations: int = 0
    q_evaluations: int = 0
    sampled_ids: list[torch.Tensor] = field(default_factory=list)
    actor_params: list[torch.nn.Parameter] = field(default_factory=list)
    critic_params: list[torch.nn.Parameter] = field(default_factory=list)
    actor_trainable_count: int = 0
    critic_trainable_count: int = 0
    # Random-explorer components are deliberately action-local.  Keeping them
    # in the same workspace/pool lets the hot allocations be reused without
    # ever turning the freshly initialized explorer into persistent state.
    explorer_actor: torch.nn.Module | None = None
    explorer_actor_optim: torch.optim.Optimizer | None = None
    explorer_actor_params: list[torch.nn.Parameter] = field(default_factory=list)
    explorer_actor_trainable_count: int = 0
    explorer_actor_steps: int = 0
    explorer_actor_lifetime_steps: int = 0
    explorer_critic: torch.nn.Module | None = None
    explorer_critic_target: torch.nn.Module | None = None
    explorer_critic_optim: torch.optim.Optimizer | None = None
    explorer_critic_params: list[torch.nn.Parameter] = field(default_factory=list)
    explorer_critic_trainable_count: int = 0
    explorer_critic_steps: int = 0
    explorer_critic_lifetime_steps: int = 0
    explorer_critic_target_steps: int = 0
    explorer_log_alpha: torch.nn.Parameter | None = None
    explorer_alpha_fixed: torch.Tensor | None = None
    explorer_temperature_optim: torch.optim.Optimizer | None = None
    explorer_temperature_steps: int = 0
    explorer_temperature_lifetime_steps: int = 0
    sampled_sources: list[torch.Tensor] = field(default_factory=list)
    tdambi_scale: torch.Tensor | None = None
    tdambi_scale_initial: torch.Tensor | None = None
    tdambi_scale_initialized: bool = False
    tdambi_calibration_samples: int = 0
    primary_rollouts: int = 0
    explorer_rollouts: int = 0
    primary_transitions: int = 0
    explorer_transitions: int = 0


class InnerImprovementEngine(RetraceInnerMixin):
    """Run none/SAC/TD3 inner improvement behind ``AMBI.agent.act``."""

    def __init__(self, agent):
        self.agent = agent
        self._whole_graph_runner = None
        self._whole_graph_resume = None
        self._whole_graph_worker = False
        self.cfg = agent.cfg
        self._critic_execution = getattr(self.cfg, "inner_critic_execution", "standard")
        self._packed_prior = None
        self.model = agent.model
        self.device = agent.device
        self.rng = self._new_rng(self.cfg.seed)
        self.state = InnerWorkspace()
        # Action-scoped state is logically expired after every action, but its
        # allocations can be reset and reused without becoming observable.
        self._action_pool = InnerWorkspace()
        self.action_index = 0
        self.episode_index = 0
        self._mppi_prev_mean = None
        self._carried_actor_loss_scale = None
        self._collect_diagnostics = True
        self._active_trace = None
        self._pending_timers = {}
        self._parameter_noise_spec = None
        self._clear_held_policy(drop_pool=True)
        self._clear_critic_transfer()
        self._clear_parameter_noise_action_state()
        self._initialize_compile_regions()

    def _new_rng(self, seed):
        # Keep legacy stream identities and exact-resume schemas unchanged.
        extra = ("tdambi_calibration",) if self.cfg.inner_operator == "tdambi" else ()
        if self._critic_bernoulli_p > 0:
            extra += ("critic_bernoulli",)
        return InnerRNG(seed, self.device, extra_streams=extra)

    @property
    def _solve_interval(self):
        return int(getattr(self.cfg, "inner_solve_interval", 1))

    @property
    def _carry_actor_loss_scale(self):
        return getattr(self.cfg, "inner_actor_loss_scale_scope", "action") == "run"

    def _initial_actor_loss_scale(self, outer_scale):
        """Own a solve-local scalar; neither source is mutated by adaptation."""
        source = (self._carried_actor_loss_scale
                  if self._carry_actor_loss_scale and self._carried_actor_loss_scale is not None
                  else outer_scale)
        return source.detach().clone()

    def _held_policy_spec(self):
        if self._solve_interval == 1:
            return None
        return {"version": 1, "solve_interval": self._solve_interval,
                "encoder": "solve_snapshot", "actor": "fixed_last_solve",
                "schedule": "episode_decisions", "first_solve": 0,
                "resume": "empty_episode_boundary"}

    def _clear_held_policy(self, *, drop_pool=False):
        self._held_actor = None
        self._held_encoder = None
        if drop_pool:
            self._encoder_pool = None
        self._episode_decision_index = 0
        self._control_eval_mode = None
        self._control_prepared = None

    def prepare_control(self, *, t0=False, eval_mode=False):
        """Prepare cadence before encoding; return whether this action is held.

        The agent snapshots the encoder on solve decisions. Preparation is
        idempotent until act consumes it, so its encoder timing survives the
        subsequent engine call. K=1 does not participate in this lifecycle.
        """
        if self._solve_interval == 1:
            return False
        request = (bool(t0), bool(eval_mode))
        if self._control_prepared is not None:
            if self._control_prepared[:2] != request:
                raise RuntimeError("Held-policy control preparation changed before execution.")
            return self._control_prepared[2]
        if t0 or self._control_eval_mode != bool(eval_mode):
            self._clear_held_policy()
            self._clear_critic_transfer()
        self._control_eval_mode = bool(eval_mode)
        held = self._episode_decision_index % self._solve_interval != 0
        if held and self._held_actor is None:
            raise RuntimeError("Held-policy action requires a successful preceding solve.")
        self._pending_timers = {}
        self._control_prepared = (*request, held)
        return held

    def abort_control(self):
        """Invalidate all cross-decision state after an unsuccessful action."""
        if self._solve_interval > 1:
            self._clear_held_policy(drop_pool=True)
            self._clear_critic_transfer()
            self._pending_timers = {}

    @torch.no_grad()
    def _snapshot_held_actor(self):
        if self.state.actor is None:
            raise RuntimeError("Held-policy cadence requires a live solved inner actor.")
        if self._held_actor is None:
            self._held_actor = deepcopy(self.state.actor)
        else:
            self._held_actor.load_state_dict(self.state.actor.state_dict())
        self._held_actor.requires_grad_(False).eval()

    @property
    def _critic_bernoulli_p(self):
        return float(getattr(self.cfg, "inner_critic_bernoulli_p", 0.0))

    def _critic_transfer_spec(self):
        if self._critic_bernoulli_p == 0:
            return None
        return {"version": 1, "probability": self._critic_bernoulli_p,
                "parameters": "all", "donor": "previous_solve", "reset": "episode",
                "replacement": "current_prior", "target": "selected_online"}

    def _clear_critic_transfer(self):
        # The successful donor lives in the existing allocation pool. A pooled
        # module alone is never proof of a donor (resets also retain that pool).
        self._critic_transfer_ready = False
        self._critic_transfer_eval_mode = None
        self._critic_transfer_metrics = {}

    def _new_replay(self):
        """Use the same replay contract for allocation and checkpoint preflight."""
        if self._retrace_enabled:
            return self._new_trajectory_replay()
        return LatentReplayBuffer(
            capacity=self.cfg.inner_replay_capacity,
            latent_dim=self.cfg.latent_dim,
            action_dim=self.cfg.action_dim,
            device=self.device,
            store_source=self._explorer_active,
            store_horizon=bool(getattr(self.cfg, "inner_finite_horizon", False)),
            horizon_conditioning_horizon=self._horizon_conditioning_horizon,
        )

    def _initialize_compile_regions(self):
        enabled = bool(getattr(self.cfg, "compile", False))
        strict = bool(getattr(self.cfg, "compile_strict", False))
        operator = str(self.cfg.inner_operator)
        critic_kernel = (
            self._td3_critic_kernel if operator == "td3" else self._sac_critic_kernel
        )
        if self._retrace_enabled:
            critic_kernel = self._retrace_critic_kernel
        rollout_kernel = (
            self._retrace_dense_rollout_kernel if self._retrace_enabled
            else self._rollout_step_kernel if self._interleaves_updates
            else self._dense_rollout_kernel
        )
        if operator == "td3":
            actor_kernel = self._td3_actor_kernel
        elif self._sac_actor_loss_scale_enabled:
            actor_kernel = self._scaled_sac_actor_kernel
        else:
            # Keep the feature-off compiled callable's input contract free of
            # an actor-loss-scale argument.
            actor_kernel = self._sac_actor_kernel
        self._compile_regions = {
            "rollout": CompileRegion(
                ("inner rollout step" if self._interleaves_updates else "fixed-shape inner rollout"),
                rollout_kernel,
                enabled=enabled,
                strict=strict,
            ),
            "critic": CompileRegion(
                "inner critic",
                critic_kernel,
                enabled=enabled,
                strict=strict,
            ),
            "actor": CompileRegion(
                "inner actor",
                actor_kernel,
                enabled=enabled,
                strict=strict,
            ),
        }
        if getattr(self.cfg, "inner_finite_horizon", False):
            self._compile_regions["prior_value"] = CompileRegion(
                "inner horizon prior value", self._prior_bootstrap,
                enabled=enabled, strict=strict,
            )

    @property
    def _horizon_conditioning_horizon(self):
        if getattr(self.cfg, "inner_horizon_conditioning", "none") == "one_hot":
            return int(self.cfg.inner_rollout_horizon)
        return None

    def _remaining_horizon(self, z, step=0):
        horizon = self._horizon_conditioning_horizon
        if horizon is None:
            return None
        return torch.full(
            (*z.shape[:-1], 1), horizon - step, device=z.device, dtype=torch.long,
        )

    def _horizon_kwargs(self, remaining_horizon):
        if self._horizon_conditioning_horizon is None:
            return {}
        if remaining_horizon is None:
            raise ValueError("Conditioned inner SAC requires remaining_horizon.")
        return {"remaining_horizon": remaining_horizon.to(dtype=torch.long)}

    @property
    def _aux_return_active(self):
        return getattr(self.cfg, "aux_return_mode", "off") != "off"

    @property
    def _actor_source(self):
        return getattr(self.cfg, "inner_actor_source", "sac")

    @property
    def _actor_base(self):
        return actor_module(self.agent, self._actor_source)

    @property
    def _actor_owner(self):
        return actor_owner(self.agent, self._actor_source)

    @property
    def _actor_options(self):
        return actor_options(self.agent, self._actor_source)

    @property
    def _critic_source(self):
        return getattr(self.cfg, "inner_critic_source", "sac")

    @property
    def _critic_base(self):
        return critic_module(self.agent, self._critic_source)

    @property
    def _critic_outer_target(self):
        return critic_module(self.agent, self._critic_source, target=True)

    @property
    def _critic_owner(self):
        return critic_owner(self.agent, self._critic_source)

    @property
    def _horizon_actor(self):
        return actor_module(self.agent, getattr(self.cfg, "inner_horizon_actor_source", "sac"))

    @property
    def _horizon_actor_options(self):
        return actor_options(self.agent, getattr(self.cfg, "inner_horizon_actor_source", "sac"))

    @property
    def _horizon_critic(self):
        return critic_module(self.agent, getattr(self.cfg, "inner_horizon_critic_source", "sac"))

    @property
    def _split_values(self):
        return getattr(self.cfg, "critic_value_mode", "single") == "return_entropy"

    @property
    def _inner_entropy_enabled(self):
        if self._aux_return_active:
            return bool(getattr(self.cfg, "inner_entropy_enabled", True))
        return not self._split_values or bool(getattr(self.cfg, "inner_entropy_enabled", False))

    @property
    def alpha(self):
        if not self._inner_entropy_enabled:
            return self._actor_owner.alpha.detach().new_zeros(())
        if self.state.log_alpha is not None:
            return self.state.log_alpha.exp().clamp_min(_INNER_ALPHA_FLOOR)
        if self.state.alpha_fixed is not None:
            if str(self.cfg.inner_temperature_mode) == "inherit_outer":
                alpha = self.state.alpha_fixed
                if getattr(self._actor_owner, "log_ent_coef", None) is not None:
                    return alpha.clamp_min(_INNER_ALPHA_FLOOR)
                return alpha
            return self.state.alpha_fixed
        alpha = self._actor_owner.alpha.detach()
        if (
            str(self.cfg.inner_operator) == "sac"
            and (
                str(self.cfg.inner_temperature_mode) == "auto"
                or (
                    str(self.cfg.inner_temperature_mode) == "inherit_outer"
                    and getattr(self._actor_owner, "log_ent_coef", None) is not None
                )
            )
        ):
            return alpha.clamp_min(_INNER_ALPHA_FLOOR)
        return alpha

    @property
    def _explorer_mode(self):
        return str(getattr(self.cfg, "inner_explorer_mode", "none"))

    def _temperature_optimizer_step(self):
        """Snapshot Adam's scalar step without transferring a CUDA value."""
        state = self.state
        if state.temperature_optim is None or state.log_alpha is None:
            return torch.zeros((), device=self.device)
        step = state.temperature_optim.state.get(state.log_alpha, {}).get("step", 0)
        return torch.as_tensor(step, device=self.device).detach().clone()

    @property
    def _explorer_active(self):
        """Whether replay contains a labelled auxiliary population."""
        return self._explorer_mode != "none"

    @property
    def _materialized_explorer_active(self):
        """Whether the auxiliary population owns a concrete actor module."""
        return self._explorer_mode in {
            "frozen_random",
            "shared_mixture",
            "separate_critics",
        }

    @property
    def _parameter_noise_active(self):
        return self._explorer_mode == "adaptive_param_noise"

    @property
    def explorer_alpha(self):
        """Entropy coefficient owned by R in the separate-critic variant."""
        state = self.state
        if state.explorer_log_alpha is not None:
            return state.explorer_log_alpha.exp().clamp_min(_INNER_ALPHA_FLOOR)
        if state.explorer_alpha_fixed is not None:
            return state.explorer_alpha_fixed
        # Shared-mixture and frozen modes intentionally have no R alpha.
        return self.alpha

    @property
    def _sac_actor_loss_scale_enabled(self):
        if self._aux_return_active:
            return self.cfg.inner_operator == "sac" and self._critic_owner.actor_loss_scale_enabled
        return (
            str(self.cfg.inner_operator) == "sac"
            and str(
                getattr(self.cfg, "sac_actor_loss_scale_mode", "none")
            )
            == "tdmpc2_percentile_range"
        )

    @property
    def _scaled_actor_entropy_enabled(self):
        return (
            getattr(self.cfg, "inner_actor_entropy_mode", "squashed")
            == "tdmpc2_scaled"
        )

    @property
    def _uses_canonical_schedule(self):
        return (
            str(getattr(self.cfg, "inner_schedule_mode", "legacy"))
            == "canonical"
        )

    @property
    def _uses_component_update_schedule(self):
        return self._uses_canonical_schedule and bool(
            getattr(self.cfg, "inner_component_update_schedule", False)
        )

    @property
    def _uses_steps_per_update(self):
        return self._uses_canonical_schedule and (
            getattr(self.cfg, "inner_steps_per_update", None) is not None
        )

    @property
    def _interleaves_updates(self):
        return getattr(self.cfg, "inner_update_timing", "round") == "step"

    @property
    def _mppi_iterations(self):
        return int(
            getattr(self.cfg, "inner_mppi_iterations", self.cfg.inner_rounds)
        )

    def _canonical_schedule_has_updates(self):
        if not self._uses_canonical_schedule:
            return False
        if self._uses_steps_per_update:
            return int(self.cfg.inner_critic_updates_per_action) > 0
        if self._uses_component_update_schedule:
            return any(
                int(getattr(self.cfg, key, 0)) > 0
                for key in (
                    "inner_critic_updates_per_round",
                    "inner_actor_updates_per_round",
                )
            )
        updates = getattr(self.cfg, "inner_updates_per_round", 0)
        return updates == "auto" or int(updates) > 0

    def _component_has_updates(self, component):
        """Whether an optimizer is needed for this action's resolved schedule."""
        cfg = self.cfg
        if component == "temperature" and not self._inner_entropy_enabled:
            return False
        if self._uses_canonical_schedule:
            if self._uses_component_update_schedule:
                if component == "temperature":
                    return (
                        int(cfg.inner_actor_updates_per_round) > 0
                        and cfg.inner_operator == "sac"
                        and str(cfg.inner_temperature_mode) == "auto"
                    )
                return int(
                    getattr(cfg, f"inner_{component}_updates_per_round")
                ) > 0
            if not self._canonical_schedule_has_updates():
                return False
            if component == "temperature":
                return (
                    cfg.inner_operator == "sac"
                    and str(cfg.inner_temperature_mode) == "auto"
                )
            return str(getattr(cfg, f"inner_{component}_adaptation")) != "frozen"
        return int(getattr(cfg, f"inner_{component}_updates_per_action")) > 0

    def _resolved_inner_target_entropy(self):
        value = getattr(self.cfg, "inner_target_entropy", "auto")
        if value == "inherit_outer":
            if hasattr(self._actor_owner, "target_entropy"):
                return float(self._actor_owner.target_entropy)
            value = getattr(self._actor_owner.cfg, "target_entropy", "auto")
        if value == "auto":
            return -float(self.cfg.action_dim)
        return float(value)

    @property
    def _temperature_grad_clip_maximum(self):
        value = self.cfg.inner_temperature_grad_clip_norm
        # An infinite maximum reports the actual norm and leaves finite
        # gradients untouched, matching the outer temperature optimizer.
        return math.inf if value is None else float(value)

    def _initial_inner_alpha(self):
        initialization = str(
            getattr(self.cfg, "inner_temperature_initialization", "fixed")
        )
        if initialization == "inherit_outer":
            initial_alpha = self._actor_owner.alpha.detach().reshape(-1)[0]
        elif initialization == "fixed":
            initial_alpha = torch.as_tensor(
                float(self.cfg.inner_temperature), device=self.device
            )
        else:
            raise ValueError(
                "inner_temperature_initialization must be 'inherit_outer' or "
                f"'fixed', got {initialization!r}."
            )
        valid = torch.isfinite(initial_alpha) & (initial_alpha >= 0)
        if not bool(valid.item()):
            raise ValueError(
                "The initial inner entropy coefficient must be finite and "
                "non-negative before flooring, "
                f"got {float(initial_alpha.detach().item())}."
            )
        return initial_alpha.clamp_min(_INNER_ALPHA_FLOOR)

    def clear_all(self):
        self._whole_graph_runner = None
        self._whole_graph_resume = None
        self._packed_prior = None
        self._carried_actor_loss_scale = None
        self._clear_held_policy(drop_pool=True)
        self.state = InnerWorkspace()
        self._action_pool = InnerWorkspace()
        self.rng = self._new_rng(self.cfg.seed)
        self.action_index = 0
        self.episode_index = 0
        self._mppi_prev_mean = None
        self._pending_timers = {}
        self._parameter_noise_spec = None
        self._clear_critic_transfer()
        self._clear_parameter_noise_action_state()
        # A checkpoint load invalidates action-local module identities. Rebuild
        # only the non-serialized compile callables; model/checkpoint keys stay
        # untouched and ordinary action/episode resets retain their cache.
        self._initialize_compile_regions()

    def reset_for_evaluation(self, seed, *, reuse_action_pool=False,
                             preserve_run_temperature=False):
        """Reset evaluation state and RNG, optionally retaining safe allocations.

        Paired controller evaluation reuses one engine that is never the live
        training engine.  Each evaluation episode must nevertheless begin from
        a fresh root-local workspace and an episode-private RNG stream. The
        default discards allocations. Opt-in reuse retains only a single-policy,
        fully action-scoped allocation pool; ordinary workspace preparation
        applies configured initialization, resets target networks, optimizer
        moments, replay and alpha
        before use. Keeping module identities also avoids recompiling Dynamo
        guards after every root. Other lifecycles still discard their pools.
        Explicit temperature-chain evaluation may preserve only run-scoped
        log-alpha and its Adam state across episode resets. It still resets
        every other workspace field and the episode-private RNG streams.
        """

        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Evaluation inner-engine seed must be non-negative.")
        if not isinstance(reuse_action_pool, bool):
            raise TypeError("reuse_action_pool must be bool.")
        if not isinstance(preserve_run_temperature, bool):
            raise TypeError("preserve_run_temperature must be bool.")
        if self.rng._action_fork_depth != 0:
            raise RuntimeError(
                "Cannot reset the evaluation inner engine during an active action."
            )
        temperature_state = None
        if preserve_run_temperature:
            cfg, state = self.cfg, self.state
            if not (
                cfg.inner_operator == "sac"
                and cfg.inner_temperature_mode == "auto"
                and self._inner_entropy_enabled
                and cfg.inner_temperature_scope == cfg.inner_temperature_optimizer_scope == "run"
                and not self._explorer_active
                and all(getattr(cfg, f"inner_{component}_scope") == "action"
                        for component in ("actor", "critic", "replay", "actor_optimizer", "critic_optimizer"))
                and cfg.inner_actor_writeback_coef == cfg.inner_critic_writeback_coef == 0
            ):
                raise ValueError("Temperature-chain reset requires only paired run-scoped automatic SAC temperature.")
            if state.log_alpha is None or state.temperature_optim is None:
                raise ValueError("Temperature-chain continuation requires an initialized alpha and Adam state.")
            owned = [p for group in state.temperature_optim.param_groups for p in group["params"]]
            if len(owned) != 1 or owned[0] is not state.log_alpha:
                raise RuntimeError("Temperature optimizer does not own the retained log-alpha parameter.")
            temperature_state = (state.log_alpha, state.temperature_optim,
                                 state.temperature_lifetime_steps)
        retain_pool = (
            reuse_action_pool
            and str(self.cfg.inner_operator) in {"sac", "td3", "tdambi"}
            and not self._explorer_active
            and all(
                str(getattr(self.cfg, f"inner_{component}_scope")) == "action"
                for component in (
                    "actor", "critic", "temperature", "replay",
                    "actor_optimizer", "critic_optimizer", "temperature_optimizer",
                )
            )
        )
        self.state = InnerWorkspace()
        if temperature_state is not None:
            (self.state.log_alpha, self.state.temperature_optim,
             self.state.temperature_lifetime_steps) = temperature_state
        if not retain_pool:
            self._action_pool = InnerWorkspace()
        self.rng = self._new_rng(seed)
        self._whole_graph_runner = None
        self._whole_graph_resume = None
        self._carried_actor_loss_scale = None
        self.action_index = 0
        self.episode_index = 0
        self._mppi_prev_mean = None
        self._collect_diagnostics = True
        self._pending_timers = {}
        self._clear_held_policy(drop_pool=True)
        self._clear_critic_transfer()
        self._clear_parameter_noise_action_state()
        return self

    def _clear_parameter_noise_action_state(self):
        """Drop action-local adaptive-noise state and metric accumulators."""
        self._parameter_noise_stddev = None
        self._parameter_noise_sigma_values = []
        self._parameter_noise_calibration_rms = []
        self._parameter_noise_calibration_hits = []
        self._parameter_noise_sigma_bound_hits = []
        self._parameter_noise_behavior_action_rms = []
        self._parameter_noise_saturation_sum = None
        self._parameter_noise_saturation_count = 0
        self._parameter_noise_calibration_probes = 0
        self._parameter_noise_calibration_policy_evaluations = 0

    def _reset_parameter_noise_action_state(self):
        self._clear_parameter_noise_action_state()
        if self._parameter_noise_active:
            initial = float(self.cfg.inner_param_noise_sigma_init)
            self._parameter_noise_stddev = initial

    def _timer_start(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def _timer_stop(self, key, start):
        if self.device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            value = (start, end)
        else:
            value = time.perf_counter() - start
        self._pending_timers.setdefault(key, []).append(value)

    def finalize_timing_metrics(self, metrics):
        """Resolve phase timers after the caller's unavoidable action sync."""
        for key, measurements in self._pending_timers.items():
            if self.device.type == "cuda":
                metrics[key] = sum(
                    start.elapsed_time(end) / 1000.0
                    for start, end in measurements
                )
            else:
                metrics[key] = sum(measurements)
        self._pending_timers = {}
        return metrics

    def reset_episode(self):
        """Clear action/episode state while preserving explicitly run-scoped state."""
        self.episode_index += 1
        self._clear_held_policy()
        self._clear_critic_transfer()
        self._clear_expired(t0=True, include_action=True)
        if str(self.cfg.inner_mppi_warm_start_scope) != "run":
            self._mppi_prev_mean = None

    def prepare_training_resume_boundary(self):
        """Canonicalize an episode boundary for exact process continuation.

        Ordinary episode resets retain action-scoped allocations as an
        unobservable performance cache. A restarted process cannot retain that
        cache, however, and constructing a replacement can consume private
        initialization RNG. Resume capture therefore drops it in the source
        process as well and clears every action-local diagnostic/counter field
        before serializing.
        """
        if self._pending_timers:
            raise RuntimeError(
                "AMBI inner timing must be finalized before preparing a resume boundary."
            )
        self.reset_episode()
        self._clear_held_policy(drop_pool=True)
        self._action_pool = InnerWorkspace()
        self._clear_action_transients()
        self._require_resume_boundary()
        return self

    _PERSISTENT_COUNTER_FIELDS = (
        "outer_version",
        "critic_lifetime_steps",
        "actor_lifetime_steps",
        "temperature_lifetime_steps",
    )

    _ACTION_TRANSIENT_COUNTER_FIELDS = (
        "critic_steps",
        "actor_steps",
        "temperature_steps",
        "target_steps",
        "critic_target_steps",
        "actor_target_steps",
        "replay_draws",
        "policy_evaluations",
        "q_evaluations",
        "explorer_actor_steps",
        "explorer_critic_steps",
        "explorer_critic_target_steps",
        "explorer_temperature_steps",
        "primary_rollouts",
        "explorer_rollouts",
        "primary_transitions",
        "explorer_transitions",
    )

    @staticmethod
    def _nondefault_workspace_fields(workspace):
        """Return populated fields without comparing tensors or modules."""
        empty = InnerWorkspace()
        populated = []
        for descriptor in dataclass_fields(InnerWorkspace):
            value = getattr(workspace, descriptor.name)
            default = getattr(empty, descriptor.name)
            if default is None:
                nondefault = value is not None
            elif isinstance(default, list):
                nondefault = bool(value)
            else:
                nondefault = value != default
            if nondefault:
                populated.append(descriptor.name)
        return populated

    def _clear_action_transients(self):
        for name in self._ACTION_TRANSIENT_COUNTER_FIELDS:
            setattr(self.state, name, 0)
        self.state.sampled_ids.clear()
        self.state.sampled_sources.clear()
        self._collect_diagnostics = True

    def _active_rl_workspace(self):
        return (
            str(self.cfg.inner_operator) in {"sac", "td3"}
            and int(self.cfg.inner_rounds) > 0
        )

    def _expected_persistent_workspace_fields(self, *, initialized):
        """Return the exact run-scoped component inventory after a boundary."""
        fields = {
            name: False
            for name in (
                "actor",
                "actor_anchor",
                "actor_target",
                "critic",
                "critic_anchor",
                "critic_target",
                "actor_optim",
                "critic_optim",
                "log_alpha",
                "alpha_fixed",
                "temperature_optim",
                "replay",
            )
        }
        if self._split_values:
            fields.update(value_composition=False, value_roles=False)
        if not initialized:
            return fields

        cfg = self.cfg
        actor_run = str(cfg.inner_actor_scope) == "run"
        critic_run = str(cfg.inner_critic_scope) == "run"
        temperature_run = str(cfg.inner_temperature_scope) == "run"
        if actor_run:
            fields["actor"] = True
            fields["actor_anchor"] = True
            fields["actor_target"] = str(cfg.inner_operator) == "td3"
        if critic_run:
            fields["critic"] = True
            fields["critic_anchor"] = True
            fields["critic_target"] = (
                str(cfg.inner_bootstrap_source) == "inner_target"
            )
        fields["actor_optim"] = (
            actor_run
            and str(cfg.inner_actor_optimizer_scope) == "run"
            and str(cfg.inner_actor_adaptation) != "frozen"
            and self._component_has_updates("actor")
        )
        fields["critic_optim"] = (
            critic_run
            and str(cfg.inner_critic_optimizer_scope) == "run"
            and str(cfg.inner_critic_adaptation) != "frozen"
            and self._component_has_updates("critic")
        )
        if temperature_run:
            if str(cfg.inner_temperature_mode) == "auto":
                fields["log_alpha"] = True
            else:
                fields["alpha_fixed"] = True
        fields["temperature_optim"] = (
            temperature_run
            and str(cfg.inner_temperature_optimizer_scope) == "run"
            and self._component_has_updates("temperature")
        )
        fields["replay"] = str(cfg.inner_replay_scope) == "run"
        return fields

    def _inventory_mismatch(self, workspace, *, initialized, serialized=False):
        expected = self._expected_persistent_workspace_fields(
            initialized=initialized
        )
        return {
            name: {"expected": present, "actual": actual}
            for name, present in expected.items()
            if (actual := (
                workspace[name] is not None
                if serialized
                else getattr(workspace, name) is not None
            ))
            is not present
        }

    @staticmethod
    def _module_training_state(module, *, outer=None):
        if module is None:
            return None
        if outer is not None and module is outer:
            return {"kind": "outer-reference"}
        return {
            "kind": "module",
            "state": module.state_dict(),
            "training": bool(module.training),
        }

    def _require_resume_boundary(self):
        """Reject snapshots that would silently discard transient inner state."""
        if (self._held_actor is not None or self._held_encoder is not None
                or self._encoder_pool is not None or self._control_prepared is not None
                or self._control_eval_mode is not None or self._episode_decision_index != 0):
            raise RuntimeError("Held-policy state must be cleared at the episode resume boundary.")
        if self._critic_transfer_ready or self._critic_transfer_eval_mode is not None or self._critic_transfer_metrics:
            raise RuntimeError("Bernoulli transfer state must be cleared at the episode resume boundary.")
        if self._pending_timers:
            raise RuntimeError(
                "AMBI inner timing must be finalized before capturing training state."
            )
        pooled = self._nondefault_workspace_fields(self._action_pool)
        if pooled:
            raise RuntimeError(
                "AMBI action allocation state must be cleared at the exact resume "
                f"boundary; pooled fields are still live: {sorted(pooled)}."
            )
        live_action_counters = {
            name: int(getattr(self.state, name))
            for name in self._ACTION_TRANSIENT_COUNTER_FIELDS
            if int(getattr(self.state, name)) != 0
        }
        if live_action_counters or self.state.sampled_ids:
            raise RuntimeError(
                "AMBI action-local counters and sampled IDs must be cleared at "
                "the exact resume boundary."
            )
        if self._collect_diagnostics is not True:
            raise RuntimeError(
                "AMBI action-local diagnostic mode must be reset at the exact "
                "resume boundary."
            )
        explorer_live = {
            name: value
            for name in (
                "explorer_actor",
                "explorer_actor_optim",
                "explorer_critic",
                "explorer_critic_target",
                "explorer_critic_optim",
                "explorer_log_alpha",
                "explorer_alpha_fixed",
                "explorer_temperature_optim",
            )
            if (value := getattr(self.state, name)) is not None
        }
        explorer_counts = {
            name: int(getattr(self.state, name))
            for name in (
                "explorer_actor_trainable_count",
                "explorer_actor_lifetime_steps",
                "explorer_critic_trainable_count",
                "explorer_critic_lifetime_steps",
                "explorer_temperature_lifetime_steps",
            )
            if int(getattr(self.state, name)) != 0
        }
        if (
            explorer_live
            or explorer_counts
            or self.state.explorer_actor_params
            or self.state.explorer_critic_params
            or self.state.sampled_sources
        ):
            raise RuntimeError(
                "Random-explorer state must be empty at the exact action/episode "
                "resume boundary."
            )
        initialized_rl = self._active_rl_workspace() and self.action_index > 0
        if initialized_rl:
            if self.state.outer_version < 0:
                raise RuntimeError(
                    "Initialized AMBI inner state lacks an outer-version anchor."
                )
        elif self.state.outer_version != -1:
            raise RuntimeError(
                "Uninitialized AMBI inner state has an unexpected outer version."
            )
        mismatched = self._inventory_mismatch(
            self.state, initialized=initialized_rl
        )
        if mismatched:
            raise RuntimeError(
                "AMBI training state requires a canonical episode boundary; "
                "persistent workspace inventory is incomplete or unexpected: "
                f"{mismatched}."
            )
        expected_mppi = (
            str(self.cfg.inner_operator) == "mppi"
            and self.action_index > 0
            and str(self.cfg.inner_mppi_warm_start_scope) == "run"
        )
        if (self._mppi_prev_mean is not None) is not expected_mppi:
            raise RuntimeError(
                "AMBI MPPI warm-start inventory does not match its configured "
                "lifetime and action history."
            )

    def _lora_rl_spec(self):
        if self.cfg.inner_critic_adaptation != "lora_rl":
            return None
        return {
            "method": "lora_rl",
            "protocol_version": 1,
            "layers": str(self.cfg.inner_critic_lora_layers),
            "rank": int(self.cfg.inner_critic_lora_rank),
            "scale": float(self.cfg.inner_critic_lora_scale),
            "weight_decay": float(self.cfg.inner_critic_lora_weight_decay),
        }

    def _random_initialization_spec(self):
        """Identify scratch solves while leaving historical payloads unchanged."""
        spec = {
            component: str(getattr(self.cfg, f"inner_{component}_initialization", "prior"))
            for component in ("actor", "critic")
        }
        if getattr(self.cfg, "inner_actor_initial_std", None) is not None:
            spec["actor_initial_std"] = float(self.cfg.inner_actor_initial_std)
        return spec if "random" in spec.values() else None

    def _split_value_spec(self):
        if not self._split_values:
            return None
        return {
            "critic_value_mode": "return_entropy",
            "inner_value_initialization": str(self.cfg.inner_value_initialization),
            "inner_entropy_enabled": self._inner_entropy_enabled,
            "outer_roles": ["return", "entropy"],
            "inner_roles": ["primary", "initialization_residual"],
            "composition": "primary + frozen_initial_coefficient * initialization_residual",
        }

    def _horizon_conditioning_spec(self):
        horizon = self._horizon_conditioning_horizon
        if horizon is None:
            return None
        return {"mode": "one_hot", "horizon": horizon, "protocol_version": 1}

    def training_state_dict(self):
        """Return persistent inner scientific state at an episode boundary."""
        self._require_resume_boundary()
        state = self.state
        payload = {
            "schema": "ambi-inner-engine-training-state",
            # Versions retain their existing method meanings. Backend execution
            # is an additive field; missing historical metadata means loop.
            # Version 2 records the active population identity; all R modules
            # are action-local and are therefore intentionally absent here.
            # Version 3 identifies the LoRA-RL solve even at an empty boundary.
            # Version 4 records random initialization and optional LoRA-RL.
            "version": (
                8 if self._retrace_enabled
                else 7 if self._horizon_conditioning_horizon is not None
                else 6 if self._aux_return_active
                else 5 if self._split_values
                else 4 if self._random_initialization_spec() is not None
                else 3 if self._lora_rl_spec() is not None
                else 2 if self._explorer_active else 1
            ),
            "critic_ensemble_backend": getattr(self.cfg, "critic_ensemble_backend", "loop"),
            "action_index": int(self.action_index),
            "episode_index": int(self.episode_index),
            "rng": self.rng.training_state_dict(),
            "workspace": {
                "actor": self._module_training_state(state.actor),
                "actor_anchor": self._module_training_state(
                    state.actor_anchor, outer=self._actor_base
                ),
                "actor_target": self._module_training_state(state.actor_target),
                "critic": self._module_training_state(state.critic),
                "critic_anchor": self._module_training_state(
                    state.critic_anchor, outer=self._critic_base
                ),
                "critic_target": self._module_training_state(state.critic_target),
                "actor_optim": (
                    None if state.actor_optim is None else state.actor_optim.state_dict()
                ),
                "critic_optim": (
                    None if state.critic_optim is None else state.critic_optim.state_dict()
                ),
                "log_alpha": (
                    None if state.log_alpha is None else state.log_alpha.detach()
                ),
                "alpha_fixed": (
                    None if state.alpha_fixed is None else state.alpha_fixed.detach()
                ),
                "temperature_optim": (
                    None
                    if state.temperature_optim is None
                    else state.temperature_optim.state_dict()
                ),
                "replay": (
                    None if state.replay is None else state.replay.training_state_dict()
                ),
                "counters": {
                    field: int(getattr(state, field))
                    for field in self._PERSISTENT_COUNTER_FIELDS
                },
            },
            "mppi_prev_mean": self._mppi_prev_mean,
        }
        if self._aux_return_active:
            payload["control_sources"] = source_metadata(self.cfg)
        if self._split_values:
            payload["split_value_spec"] = self._split_value_spec()
            payload["workspace"].update(
                value_composition=None if state.value_composition is None else state.value_composition.detach().clone(),
                value_roles=state.value_roles,
            )
        if self._explorer_active:
            payload["explorer_mode"] = self._explorer_mode
        lora_rl_spec = self._lora_rl_spec()
        if lora_rl_spec is not None:
            payload["lora_rl_spec"] = lora_rl_spec
        initialization_spec = self._random_initialization_spec()
        if initialization_spec is not None:
            payload["initialization_spec"] = initialization_spec
        horizon_spec = self._horizon_conditioning_spec()
        if horizon_spec is not None:
            payload["horizon_conditioning_spec"] = horizon_spec
        if self._retrace_enabled:
            payload["retrace_spec"] = self._retrace_spec()
        if self._critic_transfer_spec() is not None:
            payload["critic_transfer_spec"] = self._critic_transfer_spec()
        if self._held_policy_spec() is not None:
            payload["held_policy_spec"] = self._held_policy_spec()
        if getattr(self.cfg, "inner_cuda_graph", False):
            from .whole_inner_graph import training_graph_state
            payload["whole_graph"] = training_graph_state(self)
        if self._carry_actor_loss_scale:
            payload["actor_loss_scale_carry"] = (
                None if self._carried_actor_loss_scale is None
                else self._carried_actor_loss_scale.detach().clone()
            )
        return payload

    def _load_module_candidate(
        self,
        payload,
        *,
        name,
        factory,
        outer_reference=None,
    ):
        if payload is None:
            return None
        payload = require_mapping(payload, name)
        kind = payload.get("kind")
        if kind == "outer-reference":
            require_exact_keys(payload, {"kind"}, name)
            if outer_reference is None:
                raise ValueError(f"{name} cannot reference an outer module.")
            return outer_reference
        if kind != "module":
            raise ValueError(f"{name} has unknown module payload kind {kind!r}.")
        payload = require_exact_keys(
            payload, {"kind", "state", "training"}, name
        )
        if not isinstance(payload["training"], bool):
            raise TypeError(f"{name}.training must be bool.")
        module = factory()
        preflight_module_state(module, payload["state"], name)
        try:
            module.load_state_dict(payload["state"], strict=True)
        except (KeyError, TypeError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{name} is incompatible: {exc}") from exc
        module.train(payload["training"])
        return module

    @staticmethod
    def _load_optimizer_candidate(optimizer, payload, name, *, expected_steps):
        if optimizer is None:
            raise ValueError(f"{name} has no trainable parameters.")
        preflight_adam_state(
            optimizer, payload, name, expected_steps=expected_steps
        )
        try:
            optimizer.load_state_dict(payload)
        except (KeyError, TypeError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{name} is incompatible: {exc}") from exc
        return optimizer

    @staticmethod
    def _validate_index(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
        return int(value)

    def _preflight_training_state_dict(self, state):
        state = require_mapping(state, "AMBI inner-engine training state")
        configured_backend = getattr(self.cfg, "critic_ensemble_backend", "loop")
        saved_backend = state.get("critic_ensemble_backend", "loop")
        if not isinstance(saved_backend, str) or saved_backend != configured_backend:
            raise ValueError(
                "Inner critic_ensemble_backend is incompatible with exact continuation: "
                f"checkpoint={saved_backend!r}, configured={configured_backend!r}."
            )
        # Normalize a copy before exact-key validation; direct inner restoration
        # has the same historical-loop rule as full-agent exact restoration.
        state = dict(state)
        state.setdefault("critic_ensemble_backend", "loop")
        version = state.get("version")
        common_keys = {
                "schema",
                "version",
                "critic_ensemble_backend",
                "action_index",
                "episode_index",
                "rng",
                "workspace",
                "mppi_prev_mean",
        }
        from .whole_inner_graph import preflight_training_graph_state
        graph_candidate = preflight_training_graph_state(self, state.get("whole_graph"))
        if getattr(self.cfg, "inner_cuda_graph", False):
            common_keys.add("whole_graph")
        if self._carry_actor_loss_scale:
            common_keys.add("actor_loss_scale_carry")
        transfer_spec = self._critic_transfer_spec()
        if state.get("critic_transfer_spec") != transfer_spec:
            raise ValueError("Inner Bernoulli transfer specification is incompatible with exact continuation.")
        if transfer_spec is not None:
            saved_transfer = require_exact_keys(state["critic_transfer_spec"], set(transfer_spec),
                                                "Inner Bernoulli transfer specification")
            if any(type(saved_transfer[key]) is not type(value) for key, value in transfer_spec.items()):
                raise ValueError("Inner Bernoulli transfer specification is incompatible.")
            common_keys.add("critic_transfer_spec")
        held_spec = self._held_policy_spec()
        if state.get("held_policy_spec") != held_spec:
            raise ValueError("Inner held-policy specification is incompatible with exact continuation.")
        if held_spec is not None:
            saved_held = require_exact_keys(state["held_policy_spec"], set(held_spec),
                                            "Inner held-policy specification")
            if any(type(saved_held[key]) is not type(value) for key, value in held_spec.items()):
                raise ValueError("Inner held-policy specification is incompatible.")
            common_keys.add("held_policy_spec")
        lora_rl_spec = self._lora_rl_spec()
        initialization_spec = self._random_initialization_spec()
        horizon_spec = self._horizon_conditioning_spec()
        if self._retrace_enabled != (version == 8):
            raise ValueError("Retrace exact resume requires matching estimator metadata version 8.")
        if horizon_spec is not None and version not in {7, 8}:
            raise ValueError("Horizon-conditioned inner state requires metadata version 7.")
        if self._aux_return_active and version not in {6, 8}:
            raise ValueError("Auxiliary-return inner state requires source metadata version 6.")
        if version != 5 and self._split_values:
            raise ValueError("Split-value inner state requires semantic metadata version 5.")
        if version not in {4, 8} and initialization_spec is not None:
            raise ValueError(
                "Random initialization is incompatible with prior-initialized "
                "AMBI inner-engine state."
            )
        if version not in {3, 4, 5, 6, 8} and lora_rl_spec is not None:
            raise ValueError(
                "LoRA-RL exact resume is incompatible with legacy AMBI inner-engine state."
            )
        if version == 8:
            specs = {"retrace_spec": self._retrace_spec()}
            if horizon_spec is not None:
                specs["horizon_conditioning_spec"] = horizon_spec
            if self._aux_return_active:
                specs["control_sources"] = source_metadata(self.cfg)
            if initialization_spec is not None:
                specs["initialization_spec"] = initialization_spec
            if lora_rl_spec is not None:
                specs["lora_rl_spec"] = lora_rl_spec
            expected_keys = common_keys | set(specs)
            for name, spec in specs.items():
                saved_spec = require_exact_keys(state.get(name), set(spec), f"Inner {name}")
                if any(type(saved_spec[key]) is not type(value) or saved_spec[key] != value
                       for key, value in spec.items()):
                    raise ValueError(f"Inner {name} is incompatible.")
        elif version == 7:
            if horizon_spec is None:
                raise ValueError("Horizon-conditioned inner state requires one_hot conditioning.")
            expected_keys = common_keys | {"horizon_conditioning_spec"}
            saved_spec = require_exact_keys(
                state.get("horizon_conditioning_spec"), set(horizon_spec),
                "Inner horizon-conditioning specification",
            )
            if any(type(saved_spec[key]) is not type(value) or saved_spec[key] != value
                   for key, value in horizon_spec.items()):
                raise ValueError("Inner horizon-conditioning specification is incompatible.")
        elif version == 6:
            if not self._aux_return_active or self._split_values or self._explorer_active or initialization_spec is not None:
                raise ValueError("Auxiliary-return inner state is incompatible with the configured method.")
            expected_keys = common_keys | {"control_sources"}
            if state.get("control_sources") != source_metadata(self.cfg):
                raise ValueError("Inner control sources are incompatible.")
            if ("lora_rl_spec" in state) != (lora_rl_spec is not None):
                raise ValueError("LoRA-RL inner-engine protocol specification is incompatible.")
            if lora_rl_spec is not None:
                expected_keys |= {"lora_rl_spec"}
        elif version == 5:
            if not self._split_values or self._explorer_active or initialization_spec is not None:
                raise ValueError("Split-value inner state is incompatible with the configured method.")
            expected_keys = common_keys | {"split_value_spec"}
            saved_spec = require_exact_keys(state.get("split_value_spec"),
                                           set(self._split_value_spec()), "Inner split-value specification")
            if saved_spec != self._split_value_spec():
                raise ValueError("Inner split-value semantics are incompatible.")
            if ("lora_rl_spec" in state) != (lora_rl_spec is not None):
                raise ValueError("LoRA-RL inner-engine protocol specification is incompatible.")
            if lora_rl_spec is not None:
                expected_keys |= {"lora_rl_spec"}
        elif version == 1:
            if self._explorer_active:
                raise ValueError(
                    "Legacy AMBI inner-engine state can only be loaded with "
                    "inner_explorer_mode='none'."
                )
            expected_keys = common_keys
        elif version == 2:
            expected_keys = common_keys | {"explorer_mode"}
            if not self._explorer_active:
                raise ValueError(
                    "Random-explorer AMBI state cannot be loaded with "
                    "inner_explorer_mode='none'."
                )
            if state.get("explorer_mode") != self._explorer_mode:
                raise ValueError(
                    "AMBI random-explorer mode is incompatible: "
                    f"checkpoint={state.get('explorer_mode')!r}, "
                    f"configured={self._explorer_mode!r}."
                )
        elif version == 4:
            if initialization_spec is None or self._explorer_active:
                raise ValueError(
                    "Random initialization inner-engine state is incompatible "
                    "with the configured method."
                )
            expected_keys = common_keys | {"initialization_spec"}
            saved_initialization = require_exact_keys(
                state.get("initialization_spec"), set(initialization_spec),
                "Inner initialization specification",
            )
            if any(
                type(saved_initialization[key]) is not type(value)
                or saved_initialization[key] != value
                for key, value in initialization_spec.items()
            ):
                raise ValueError(
                    "Inner initialization specification is incompatible: "
                    f"checkpoint={saved_initialization!r}, configured={initialization_spec!r}."
                )
            if ("lora_rl_spec" in state) != (lora_rl_spec is not None):
                raise ValueError("LoRA-RL inner-engine protocol specification is incompatible.")
            if lora_rl_spec is not None:
                expected_keys |= {"lora_rl_spec"}
        elif version == 3:
            expected_keys = common_keys | {"lora_rl_spec"}
            if lora_rl_spec is None or self._explorer_active:
                raise ValueError(
                    "LoRA-RL inner-engine state is incompatible with the configured method."
                )
        else:
            raise ValueError("Unsupported AMBI inner-engine training-state version.")
        if version in {3, 4, 5, 6} and lora_rl_spec is not None:
            saved_spec = require_exact_keys(
                state.get("lora_rl_spec"), set(lora_rl_spec), "LoRA-RL protocol specification"
            )
            if any(
                type(saved_spec[key]) is not type(value) or saved_spec[key] != value
                for key, value in lora_rl_spec.items()
            ):
                raise ValueError(
                    "LoRA-RL inner-engine protocol specification is incompatible: "
                    f"checkpoint={saved_spec!r}, configured={lora_rl_spec!r}."
                )
        state = require_exact_keys(
            state,
            expected_keys,
            "AMBI inner-engine training state",
        )
        if (
            state["schema"] != "ambi-inner-engine-training-state"
            or state["version"] not in {1, 2, 3, 4, 5, 6, 7, 8}
        ):
            raise ValueError("Unsupported AMBI inner-engine training-state version.")
        action_index = self._validate_index(state["action_index"], "action_index")
        episode_index = self._validate_index(state["episode_index"], "episode_index")
        workspace = require_exact_keys(
            state["workspace"],
            {
                "actor",
                "actor_anchor",
                "actor_target",
                "critic",
                "critic_anchor",
                "critic_target",
                "actor_optim",
                "critic_optim",
                "log_alpha",
                "alpha_fixed",
                "temperature_optim",
                "replay",
                "counters",
            } | ({"value_composition", "value_roles"} if self._split_values else set()),
            "AMBI inner workspace training state",
        )
        counters = require_exact_keys(
            workspace["counters"],
            self._PERSISTENT_COUNTER_FIELDS,
            "inner workspace counters",
        )
        normalized_counters = {}
        for field in self._PERSISTENT_COUNTER_FIELDS:
            value = counters[field]
            if field == "outer_version":
                if isinstance(value, bool) or not isinstance(value, int) or value < -1:
                    raise ValueError("outer_version must be an integer greater than -2.")
                normalized_counters[field] = int(value)
            else:
                normalized_counters[field] = self._validate_index(value, field)
        initialized_rl = self._active_rl_workspace() and action_index > 0
        outer_version = normalized_counters["outer_version"]
        if initialized_rl:
            if outer_version < 0:
                raise ValueError(
                    "Initialized AMBI inner checkpoint lacks an outer-version anchor."
                )
        elif outer_version != -1:
            raise ValueError(
                "Uninitialized AMBI inner checkpoint has an unexpected outer version."
            )

        mismatched_inventory = self._inventory_mismatch(
            workspace, initialized=initialized_rl, serialized=True
        )
        if mismatched_inventory:
            raise ValueError(
                "AMBI checkpoint persistent workspace inventory is incomplete or "
                f"unexpected: {mismatched_inventory}."
            )
        # Build the complete destination off to the side. Failures below do
        # not mutate the current engine or its RNG streams.
        probe_rng = self._new_rng(self.cfg.seed)
        with probe_rng.action_fork():
            with probe_rng.fork("initialization"):
                candidate = InnerWorkspace()
                module_specs = (
                    (
                        "actor",
                        lambda: self._adapt_module(self._actor_base, "actor"),
                        None,
                    ),
                    (
                        "critic",
                        lambda: self._adapt_module(self._critic_base, "critic"),
                        None,
                    ),
                    (
                        "actor_anchor",
                        lambda: deepcopy(self._actor_base)
                        .to(self.device)
                        .requires_grad_(False),
                        self._actor_base,
                    ),
                    (
                        "critic_anchor",
                        lambda: deepcopy(self._critic_base)
                        .to(self.device)
                        .requires_grad_(False),
                        self._critic_base,
                    ),
                    (
                        "actor_target",
                        lambda: deepcopy(candidate.actor)
                        .to(self.device)
                        .requires_grad_(False),
                        None,
                    ),
                    (
                        "critic_target",
                        lambda: self._new_critic_target(candidate.critic),
                        None,
                    ),
                )
                for name, factory, outer_reference in module_specs:
                    setattr(
                        candidate,
                        name,
                        self._load_module_candidate(
                            workspace[name],
                            name=f"inner {name.replace('_', ' ')}",
                            factory=factory,
                            outer_reference=outer_reference,
                        ),
                    )

        candidate.actor_params = (
            [] if candidate.actor is None else trainable_parameters(candidate.actor)
        )
        candidate.critic_params = (
            [] if candidate.critic is None else trainable_parameters(candidate.critic)
        )
        candidate.actor_trainable_count = sum(
            parameter.numel() for parameter in candidate.actor_params
        )
        candidate.critic_trainable_count = sum(
            parameter.numel() for parameter in candidate.critic_params
        )
        if workspace["actor_optim"] is not None:
            if candidate.actor is None:
                raise ValueError("Inner actor optimizer exists without an actor.")
            candidate.actor_optim = self._load_optimizer_candidate(
                self._new_optimizer(candidate.actor, "actor"),
                workspace["actor_optim"],
                "Inner actor optimizer",
                expected_steps=normalized_counters["actor_lifetime_steps"],
            )
        if workspace["critic_optim"] is not None:
            if candidate.critic is None:
                raise ValueError("Inner critic optimizer exists without a critic.")
            candidate.critic_optim = self._load_optimizer_candidate(
                self._new_optimizer(candidate.critic, "critic"),
                workspace["critic_optim"],
                "Inner critic optimizer",
                expected_steps=normalized_counters["critic_lifetime_steps"],
            )

        log_alpha, alpha_fixed = workspace["log_alpha"], workspace["alpha_fixed"]
        if log_alpha is not None and alpha_fixed is not None:
            raise ValueError("Inner temperature cannot be both learned and fixed.")
        if log_alpha is not None:
            log_alpha = require_tensor(
                log_alpha,
                "inner log_alpha",
                shape=(),
                dtype=self._actor_owner.alpha.dtype,
            )
            if not bool(torch.isfinite(log_alpha).all().item()):
                raise ValueError("inner log_alpha must be finite.")
            candidate.log_alpha = torch.nn.Parameter(
                log_alpha.detach()
                .to(self.device)
                .clamp_min(_INNER_LOG_ALPHA_FLOOR)
                .clone()
            )
        if alpha_fixed is not None:
            temperature_mode = str(self.cfg.inner_temperature_mode)
            expected_shape = (
                self._actor_owner.alpha.shape
                if temperature_mode == "inherit_outer"
                else torch.Size([])
            )
            alpha_fixed = require_tensor(
                alpha_fixed,
                "inner alpha_fixed",
                shape=expected_shape,
                dtype=self._actor_owner.alpha.dtype,
            )
            if not bool(torch.isfinite(alpha_fixed).all().item()):
                raise ValueError("inner alpha_fixed must be finite.")
            if temperature_mode == "inherit_outer" and bool(
                (alpha_fixed < 0).any().item()
            ):
                raise ValueError("inherited inner alpha_fixed must be non-negative.")
            candidate.alpha_fixed = alpha_fixed.detach().to(self.device).clone()
            if temperature_mode == "inherit_outer" and (
                getattr(self._actor_owner, "log_ent_coef", None) is not None
                or bool((candidate.alpha_fixed <= 0).any().item())
            ):
                candidate.alpha_fixed.clamp_min_(_INNER_ALPHA_FLOOR)
        if workspace["temperature_optim"] is not None:
            if candidate.log_alpha is None:
                raise ValueError(
                    "Inner temperature optimizer exists without learned log_alpha."
                )
            candidate.temperature_optim = torch.optim.Adam(
                [candidate.log_alpha],
                lr=float(self.cfg.inner_temperature_lr),
                eps=float(self.cfg.inner_adam_eps),
                capturable=False,
                foreach=self.device.type == "cuda",
            )
            self._load_optimizer_candidate(
                candidate.temperature_optim,
                workspace["temperature_optim"],
                "Inner temperature optimizer",
                expected_steps=normalized_counters["temperature_lifetime_steps"],
            )

        if workspace["replay"] is not None:
            candidate.replay = self._new_replay()
            candidate.replay.load_training_state_dict(workspace["replay"])

        for field, value in normalized_counters.items():
            setattr(candidate, field, value)
        candidate.sampled_ids = []

        previous_mean = state["mppi_prev_mean"]
        expected_mppi = (
            str(self.cfg.inner_operator) == "mppi"
            and action_index > 0
            and str(self.cfg.inner_mppi_warm_start_scope) == "run"
        )
        if (previous_mean is not None) is not expected_mppi:
            raise ValueError(
                "AMBI checkpoint MPPI warm-start inventory does not match its "
                "configured lifetime and action history."
            )
        if previous_mean is not None:
            previous_mean = require_tensor(
                previous_mean,
                "inner MPPI previous mean",
                shape=(self.cfg.inner_rollout_horizon, self.cfg.action_dim),
                dtype=next(self.model.parameters()).dtype,
            )
            if not previous_mean.is_floating_point():
                raise ValueError("Inner MPPI previous mean must be floating point.")
            previous_mean = previous_mean.detach().to(self.device).clone()

        candidate_rng = self._new_rng(self.cfg.seed)
        candidate_rng.load_training_state_dict(state["rng"])
        carried_scale = state.get("actor_loss_scale_carry")
        if self._carry_actor_loss_scale and action_index > 0 and carried_scale is None:
            raise ValueError("An initialized carried actor loss scale is required after the first solve.")
        if carried_scale is not None:
            reference = self._critic_owner.actor_loss_scale
            require_tensor(carried_scale, "inner carried actor loss scale",
                           shape=tuple(reference.shape), dtype=reference.dtype)
            if not bool(torch.isfinite(carried_scale).all()) or not bool((carried_scale >= 1).all()):
                raise ValueError("Inner carried actor loss scale must be finite and at least one.")
            carried_scale = carried_scale.detach().to(self.device).clone()
        return {
            "state": candidate,
            "whole_graph": graph_candidate,
            "rng": candidate_rng,
            "action_index": action_index,
            "episode_index": episode_index,
            "mppi_prev_mean": previous_mean,
            "actor_loss_scale_carry": carried_scale,
        }

    def load_training_state_dict(self, state):
        """Transactionally restore validated persistent inner state."""
        candidate = self._preflight_training_state_dict(state)
        return self._commit_training_state_candidate(candidate)

    def _commit_training_state_candidate(self, candidate):
        """Install a candidate returned by strict preflight."""
        self._clear_held_policy(drop_pool=True)
        self._whole_graph_runner = None
        self._whole_graph_resume = candidate["whole_graph"]
        self.state = candidate["state"]
        self._action_pool = InnerWorkspace()
        self.rng = candidate["rng"]
        self.action_index = candidate["action_index"]
        self.episode_index = candidate["episode_index"]
        self._mppi_prev_mean = candidate["mppi_prev_mean"]
        self._carried_actor_loss_scale = candidate["actor_loss_scale_carry"]
        self._collect_diagnostics = True
        self._pending_timers = {}
        self._parameter_noise_spec = None
        self._clear_critic_transfer()
        self._clear_parameter_noise_action_state()
        self._initialize_compile_regions()
        return self

    def mark_outer_update(self, version):
        # Workspaces are refreshed lazily at the next action, after all outer
        # updates in the current real environment step have completed.
        del version

    def _scope_expires(self, scope, *, t0, include_action=True):
        scope = str(scope)
        return (include_action and scope == "action") or (t0 and scope == "episode")

    def _clear_expired(self, *, t0, include_action=True):
        state, cfg = self.state, self.cfg
        if self._scope_expires(cfg.inner_actor_scope, t0=t0, include_action=include_action):
            if str(cfg.inner_actor_scope) == "action" and state.actor is not None:
                self._action_pool.actor = state.actor
                self._action_pool.actor_anchor = state.actor_anchor
                self._action_pool.actor_target = state.actor_target
                self._action_pool.actor_optim = state.actor_optim
                self._action_pool.actor_params = state.actor_params
                self._action_pool.actor_trainable_count = (
                    state.actor_trainable_count
                )
            elif str(cfg.inner_actor_scope) != "action":
                # An optimizer may have a shorter lifetime than its owning
                # module (for example, episode parameters with action Adam).
                # Once the module expires, a pooled optimizer still references
                # those dead parameters and must never be attached to its
                # replacement.
                self._action_pool.actor_optim = None
            state.actor = state.actor_anchor = state.actor_target = None
            state.actor_optim = None
            state.actor_params = []
            state.actor_trainable_count = 0
            state.actor_lifetime_steps = 0
        elif self._scope_expires(
            cfg.inner_actor_optimizer_scope, t0=t0, include_action=include_action
        ):
            if (
                str(cfg.inner_actor_optimizer_scope) == "action"
                and state.actor_optim is not None
            ):
                self._action_pool.actor_optim = state.actor_optim
            state.actor_optim = None

        if self._scope_expires(cfg.inner_critic_scope, t0=t0, include_action=include_action):
            if str(cfg.inner_critic_scope) == "action" and state.critic is not None:
                self._action_pool.critic = state.critic
                self._action_pool.critic_anchor = state.critic_anchor
                self._action_pool.critic_target = state.critic_target
                self._action_pool.critic_optim = state.critic_optim
                self._action_pool.critic_params = state.critic_params
                self._action_pool.critic_trainable_count = (
                    state.critic_trainable_count
                )
            elif str(cfg.inner_critic_scope) != "action":
                self._action_pool.critic_optim = None
            state.critic = state.critic_anchor = state.critic_target = None
            state.critic_optim = None
            state.critic_params = []
            state.critic_trainable_count = 0
            state.critic_lifetime_steps = 0
            state.value_composition = state.value_roles = None
        elif self._scope_expires(
            cfg.inner_critic_optimizer_scope, t0=t0, include_action=include_action
        ):
            if (
                str(cfg.inner_critic_optimizer_scope) == "action"
                and state.critic_optim is not None
            ):
                self._action_pool.critic_optim = state.critic_optim
            state.critic_optim = None

        if self._scope_expires(
            cfg.inner_temperature_scope, t0=t0, include_action=include_action
        ):
            if (
                str(cfg.inner_temperature_scope) == "action"
                and (state.log_alpha is not None or state.alpha_fixed is not None)
            ):
                self._action_pool.log_alpha = state.log_alpha
                self._action_pool.alpha_fixed = state.alpha_fixed
                self._action_pool.temperature_optim = state.temperature_optim
            elif str(cfg.inner_temperature_scope) != "action":
                # Repeated expiration can find an already pooled action-local
                # alpha. Its optimizer still owns that same parameter; retain
                # its allocations until workspace preparation resets moments.
                self._action_pool.temperature_optim = None
            state.log_alpha = state.alpha_fixed = state.temperature_optim = None
            state.temperature_lifetime_steps = 0
        elif self._scope_expires(
            cfg.inner_temperature_optimizer_scope,
            t0=t0,
            include_action=include_action,
        ):
            if (
                str(cfg.inner_temperature_optimizer_scope) == "action"
                and state.temperature_optim is not None
            ):
                self._action_pool.temperature_optim = state.temperature_optim
            state.temperature_optim = None
            state.temperature_lifetime_steps = 0

        if self._scope_expires(cfg.inner_replay_scope, t0=t0, include_action=include_action):
            if str(cfg.inner_replay_scope) == "action" and state.replay is not None:
                self._action_pool.replay = state.replay
            state.replay = None

        # Active explorer configurations are validated as action-local.  Pool
        # the allocations, but reset every scientific value at the next root.
        if self._materialized_explorer_active and include_action:
            pool = self._action_pool
            if state.explorer_actor is not None:
                pool.explorer_actor = state.explorer_actor
                pool.explorer_actor_optim = state.explorer_actor_optim
                pool.explorer_actor_params = state.explorer_actor_params
                pool.explorer_actor_trainable_count = (
                    state.explorer_actor_trainable_count
                )
            if state.explorer_critic is not None:
                pool.explorer_critic = state.explorer_critic
                pool.explorer_critic_target = state.explorer_critic_target
                pool.explorer_critic_optim = state.explorer_critic_optim
                pool.explorer_critic_params = state.explorer_critic_params
                pool.explorer_critic_trainable_count = (
                    state.explorer_critic_trainable_count
                )
            if (
                state.explorer_log_alpha is not None
                or state.explorer_alpha_fixed is not None
            ):
                pool.explorer_log_alpha = state.explorer_log_alpha
                pool.explorer_alpha_fixed = state.explorer_alpha_fixed
                pool.explorer_temperature_optim = state.explorer_temperature_optim

            state.explorer_actor = state.explorer_actor_optim = None
            state.explorer_actor_params = []
            state.explorer_actor_trainable_count = 0
            state.explorer_actor_lifetime_steps = 0
            state.explorer_critic = state.explorer_critic_target = None
            state.explorer_critic_optim = None
            state.explorer_critic_params = []
            state.explorer_critic_trainable_count = 0
            state.explorer_critic_lifetime_steps = 0
            state.explorer_log_alpha = state.explorer_alpha_fixed = None
            state.explorer_temperature_optim = None
            state.explorer_temperature_lifetime_steps = 0

        if include_action:
            if state.tdambi_scale is not None:
                self._action_pool.tdambi_scale = state.tdambi_scale
                state.tdambi_scale = None
            state.tdambi_scale_initialized = False
            state.tdambi_scale_initial = None
            self._clear_parameter_noise_action_state()

    @staticmethod
    def _reset_optimizer(optimizer):
        """Reset Adam state in-place while preserving allocated moment tensors."""
        if optimizer is None:
            return
        optimizer.zero_grad(set_to_none=True)
        for parameter_state in optimizer.state.values():
            for key, value in parameter_state.items():
                if torch.is_tensor(value):
                    value.zero_()
                elif isinstance(value, (int, float)):
                    parameter_state[key] = type(value)(0)

    @torch.no_grad()
    def _reset_random_component(self, component, module):
        """Reset dense parameters in construction order, including LoRA bases.

        The critic retains Linear constructor initialization rather than the
        actor's TD-MPC initializer. Traversal reaches wrapped Linear bases but
        never samples adapter factors; those are reset after the entire base.
        """
        if component == "actor":
            module.apply(td_init.weight_init)
            initial_std = getattr(self.cfg, "inner_actor_initial_std", None)
            if initial_std is not None:
                # Keep the sampled mean network. A constant std head makes
                # the requested pre-tanh exploration scale exact at all roots,
                # while leaving its weights trainable after initialization.
                head = module[-1]
                action_dim = int(self.cfg.action_dim)
                if not isinstance(head, torch.nn.Linear) or head.out_features != 2 * action_dim:
                    raise ValueError("Explicit inner actor std requires a Gaussian Linear output head.")
                raw_std = math.log(initial_std)
                if self.cfg.inner_log_std_mapping == "tdmpc2_tanh":
                    lower, upper = self.cfg.inner_log_std_min, self.cfg.inner_log_std_max
                    raw_std = math.atanh(2.0 * (raw_std - lower) / (upper - lower) - 1.0)
                head.weight[action_dim:].zero_()
                head.bias[action_dim:].fill_(raw_std)
        elif component == "critic":
            for layer in module.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.reset_parameters()
            for head in module:
                head[-1].weight.zero_()
        else:
            raise ValueError(f"Unknown inner component: {component!r}")
        for layer in module.modules():
            if isinstance(layer, torch.nn.LayerNorm):
                layer.reset_parameters()

    def _reset_action_component(self, component, module, outer):
        mode = str(getattr(self.cfg, f"inner_{component}_adaptation"))
        initialization = getattr(self.cfg, f"inner_{component}_initialization", "prior")
        if component == "critic" and self._critic_bernoulli_p > 0 and self._critic_transfer_ready:
            retained = reset_critic_with_bernoulli_(
                module, outer, self._critic_bernoulli_p,
                generator=self.rng.generator("critic_bernoulli"), measure=self._collect_diagnostics,
            )
            self._critic_transfer_metrics.update(
                inner_critic_bernoulli_applied=1.0,
                inner_critic_transfer_outer_updates=float(self.agent.outer_version - self.state.outer_version),
            )
            if retained is not None:
                self._critic_transfer_metrics["inner_critic_bernoulli_retained_fraction"] = retained
            module.requires_grad_(True)
        elif initialization == "random":
            self._reset_random_component(component, module)
            if mode == "lora_rl":
                reset_lora_rl_adapters_(module)
            else:
                module.requires_grad_(mode != "frozen")
        elif mode == "lora_rl":
            reset_lora_rl_critic_(module, outer)
        else:
            if self._horizon_conditioning_horizon is not None:
                reset_horizon_module(module, outer)
            else:
                module.load_state_dict(outer.state_dict())
            module.requires_grad_(mode != "frozen")

    def _restore_action_component(self, component, outer):
        state, pool = self.state, self._action_pool
        module = getattr(pool, component)
        if module is None:
            return False
        setattr(state, component, module)
        setattr(pool, component, None)
        setattr(pool, f"{component}_anchor", None)
        params_name = f"{component}_params"
        count_name = f"{component}_trainable_count"
        setattr(state, params_name, getattr(pool, params_name))
        setattr(pool, params_name, [])
        setattr(state, count_name, getattr(pool, count_name))
        setattr(pool, count_name, 0)
        self._reset_action_component(component, module, outer)

        optimizer_name = f"{component}_optim"
        optimizer = getattr(pool, optimizer_name)
        setattr(state, optimizer_name, optimizer)
        setattr(pool, optimizer_name, None)
        self._reset_optimizer(optimizer)

        target_name = f"{component}_target"
        target = getattr(pool, target_name)
        setattr(state, target_name, target)
        setattr(pool, target_name, None)
        if target is not None:
            mode = str(getattr(self.cfg, f"inner_{component}_adaptation"))
            if mode == "lora_rl":
                # Packed targets reset directly from this decision's prior below.
                if self._critic_execution not in LORA_EXECUTION_MODES:
                    update_lora_rl_target_(module, target, tau=1.0)
            else:
                target_base = (
                    self._critic_outer_target
                    if component == "critic" and self._initialize_critic_from_outer_target
                    else module
                )
                if self._horizon_conditioning_horizon is not None and target_base is not module:
                    reset_horizon_module(target, target_base)
                else:
                    target.load_state_dict(target_base.state_dict())
            target.requires_grad_(False)
        return True

    def _adapt_module(self, base, component):
        mode = str(getattr(self.cfg, f"inner_{component}_adaptation"))
        random = getattr(self.cfg, f"inner_{component}_initialization", "prior") == "random"
        if mode in {"frozen", "clone"}:
            module = deepcopy(base).to(self.device)
            if random:
                self._reset_random_component(component, module)
            if self._horizon_conditioning_horizon is not None:
                widen_horizon_module(module, self._horizon_conditioning_horizon)
            module.requires_grad_(mode != "frozen")
        elif mode == "lora_rl" and component == "critic":
            if random:
                base = deepcopy(base).to(self.device)
                self._reset_random_component(component, base)
            module = make_lora_rl_critic(
                base,
                rank=self.cfg.inner_critic_lora_rank,
                scale=self.cfg.inner_critic_lora_scale,
                placement=self.cfg.inner_critic_lora_layers,
            ).to(self.device)
        else:
            raise ValueError(f"Unknown {component} adaptation mode: {mode!r}")
        return module

    def _new_optimizer(self, module, component):
        params = trainable_parameters(module)
        if not params:
            return None
        lora_rl = component == "critic" and self.cfg.inner_critic_adaptation == "lora_rl"
        optimizer_type = torch.optim.AdamW if lora_rl else torch.optim.Adam
        if lora_rl:
            params = lora_rl_parameter_groups(
                module, self.cfg.inner_critic_lora_weight_decay
            )
        actor_eps = getattr(self.cfg, "inner_actor_adam_eps", None)
        if actor_eps is None:
            actor_eps = (
                1e-5 if self.cfg.inner_operator == "tdambi" else self.cfg.inner_adam_eps
            )
        return optimizer_type(
            params,
            lr=float(getattr(self.cfg, f"inner_{component}_lr")),
            eps=float(
                actor_eps
                if component == "actor"
                else self.cfg.inner_adam_eps
            ),
            # Inner lifecycle orchestration remains eager; capturable Adam is
            # measurably slower unless an optimizer is actually graphed.
            capturable=False,
            foreach=self.device.type == "cuda",
        )

    def _refresh_persistent_component(self, component, outer):
        state = self.state
        adapted = getattr(state, component)
        anchor = getattr(state, f"{component}_anchor")
        target = getattr(state, f"{component}_target", None)
        mode = str(getattr(self.cfg, f"inner_{component}_adaptation"))
        if adapted is None:
            return
        if anchor is None:
            return
        if mode == "clone":
            rebase_clone_with_target_(adapted, target, anchor, outer)
        else:
            adapted.load_state_dict(outer.state_dict())
            anchor.load_state_dict(outer.state_dict())
            if target is not None:
                target.load_state_dict(outer.state_dict())

    def _prepare_explorer_workspace(self):
        """Create/reset the action-local randomly initialized policy R."""
        if not self._materialized_explorer_active:
            return
        state, pool, cfg = self.state, self._action_pool, self.cfg
        mode = self._explorer_mode
        train_actor = mode in {"shared_mixture", "separate_critics"}

        explorer_actor = pool.explorer_actor
        if explorer_actor is None:
            # Deepcopy supplies only the architecture and device placement; the
            # next line overwrites every initialized TD-MPC parameter.
            explorer_actor = deepcopy(self._actor_base).to(self.device)
        else:
            pool.explorer_actor = None
        explorer_actor.apply(td_init.weight_init)
        # ``weight_init`` mirrors model construction for linear layers; the
        # LayerNorm defaults are supplied by their constructors and therefore
        # need an explicit reset when reusing/deep-copying an actor.
        for module in explorer_actor.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.reset_parameters()
        explorer_actor.requires_grad_(train_actor)
        explorer_actor.train(train_actor)
        state.explorer_actor = explorer_actor
        state.explorer_actor_params = (
            trainable_parameters(explorer_actor) if train_actor else []
        )
        state.explorer_actor_trainable_count = sum(
            parameter.numel() for parameter in state.explorer_actor_params
        )
        state.explorer_actor_lifetime_steps = 0

        explorer_actor_optim = pool.explorer_actor_optim
        pool.explorer_actor_optim = None
        if train_actor and int(
            getattr(cfg, "inner_explorer_actor_updates_per_action", 0)
        ) > 0:
            if explorer_actor_optim is None:
                explorer_actor_optim = self._new_optimizer(explorer_actor, "actor")
            else:
                self._reset_optimizer(explorer_actor_optim)
        else:
            explorer_actor_optim = None
        state.explorer_actor_optim = explorer_actor_optim

        if mode == "separate_critics":
            explorer_critic = pool.explorer_critic
            pool.explorer_critic = None
            if explorer_critic is None:
                explorer_critic = deepcopy(self._critic_base).to(self.device)
            else:
                explorer_critic.load_state_dict(self._critic_base.state_dict())
            explorer_critic.requires_grad_(True)
            explorer_critic.train(bool(cfg.inner_critic_dropout_enabled))
            state.explorer_critic = explorer_critic
            state.explorer_critic_params = trainable_parameters(explorer_critic)
            state.explorer_critic_trainable_count = sum(
                parameter.numel() for parameter in state.explorer_critic_params
            )
            state.explorer_critic_lifetime_steps = 0

            explorer_target = pool.explorer_critic_target
            pool.explorer_critic_target = None
            if explorer_target is None:
                explorer_target = deepcopy(explorer_critic).to(self.device)
            else:
                explorer_target.load_state_dict(explorer_critic.state_dict())
            explorer_target.requires_grad_(False).eval()
            state.explorer_critic_target = explorer_target
            if bool(getattr(cfg, "compile", False)):
                for critic in (explorer_critic, explorer_target):
                    if hasattr(critic, "enable_compile"):
                        critic.enable_compile(
                            strict=bool(getattr(cfg, "compile_strict", False))
                        )

            explorer_critic_optim = pool.explorer_critic_optim
            pool.explorer_critic_optim = None
            if int(getattr(cfg, "inner_explorer_critic_updates_per_action", 0)) > 0:
                if explorer_critic_optim is None:
                    explorer_critic_optim = self._new_optimizer(
                        explorer_critic, "critic"
                    )
                else:
                    self._reset_optimizer(explorer_critic_optim)
            else:
                explorer_critic_optim = None
            state.explorer_critic_optim = explorer_critic_optim

            temperature_mode = str(cfg.inner_temperature_mode)
            explorer_log_alpha = pool.explorer_log_alpha
            explorer_alpha_fixed = pool.explorer_alpha_fixed
            explorer_temperature_optim = pool.explorer_temperature_optim
            pool.explorer_log_alpha = pool.explorer_alpha_fixed = None
            pool.explorer_temperature_optim = None
            if temperature_mode == "auto":
                initial_log_alpha = self._initial_inner_alpha().log()
                if explorer_log_alpha is None:
                    explorer_log_alpha = torch.nn.Parameter(
                        initial_log_alpha.clone()
                    )
                else:
                    with torch.no_grad():
                        explorer_log_alpha.copy_(initial_log_alpha)
                explorer_alpha_fixed = None
                if int(
                    getattr(cfg, "inner_explorer_temperature_updates_per_action", 0)
                ) > 0:
                    if explorer_temperature_optim is None:
                        explorer_temperature_optim = torch.optim.Adam(
                            [explorer_log_alpha],
                            lr=float(cfg.inner_temperature_lr),
                            eps=float(cfg.inner_adam_eps),
                            capturable=False,
                            foreach=self.device.type == "cuda",
                        )
                    else:
                        self._reset_optimizer(explorer_temperature_optim)
                else:
                    explorer_temperature_optim = None
            else:
                explorer_log_alpha = explorer_temperature_optim = None
                inherited = (
                    self._actor_owner.alpha.detach().clone()
                    if temperature_mode == "inherit_outer"
                    else torch.tensor(float(cfg.inner_temperature), device=self.device)
                )
                if explorer_alpha_fixed is None:
                    explorer_alpha_fixed = inherited
                else:
                    explorer_alpha_fixed.copy_(inherited)
            state.explorer_log_alpha = explorer_log_alpha
            state.explorer_alpha_fixed = explorer_alpha_fixed
            state.explorer_temperature_optim = explorer_temperature_optim
            state.explorer_temperature_lifetime_steps = 0
        else:
            state.explorer_critic = state.explorer_critic_target = None
            state.explorer_critic_optim = None
            state.explorer_critic_params = []
            state.explorer_critic_trainable_count = 0
            state.explorer_log_alpha = state.explorer_alpha_fixed = None
            state.explorer_temperature_optim = None

    def _prepare_workspace(self, *, t0):
        state, cfg = self.state, self.cfg
        if t0:
            self._critic_transfer_ready = False
        if self._critic_bernoulli_p > 0:
            self._critic_transfer_metrics = {
                "inner_critic_bernoulli_p": self._critic_bernoulli_p,
                "inner_critic_bernoulli_applied": 0.0,
                "inner_critic_transfer_outer_updates": 0.0,
            }
            if self._collect_diagnostics:
                self._critic_transfer_metrics["inner_critic_bernoulli_retained_fraction"] = 0.0
        self._clear_expired(t0=t0, include_action=True)

        actor_was_missing = state.actor is None
        critic_was_missing = state.critic is None
        actor_restored = False
        critic_restored = False
        if actor_was_missing:
            actor_restored = (
                str(cfg.inner_actor_scope) == "action"
                and self._restore_action_component("actor", self._actor_base)
            )
            if not actor_restored:
                state.actor = self._adapt_module(self._actor_base, "actor")
            needs_actor_anchor = (
                float(cfg.inner_outer_policy_kl_coef) > 0.0
                or float(cfg.inner_outer_action_l2_coef) > 0.0
            )
            if str(cfg.inner_actor_scope) == "action":
                # The immutable outer policy is the exact action-local anchor.
                state.actor_anchor = self._actor_base if needs_actor_anchor else None
            elif not actor_restored or state.actor_anchor is None:
                state.actor_anchor = (
                    deepcopy(self._actor_base).to(self.device).requires_grad_(False)
                )
            state.actor_lifetime_steps = 0
        if critic_was_missing:
            critic_restored = (
                str(cfg.inner_critic_scope) == "action"
                and self._restore_action_component("critic", self._critic_base)
            )
            if not critic_restored:
                state.critic = self._adapt_module(self._critic_base, "critic")
            if str(cfg.inner_critic_scope) == "action":
                state.critic_anchor = None
            elif not critic_restored or state.critic_anchor is None:
                state.critic_anchor = (
                    deepcopy(self._critic_base).to(self.device).requires_grad_(False)
                )
            state.critic_lifetime_steps = 0

        # Only a subsequent successfully completed act() can provide a donor.
        self._critic_transfer_ready = False

        if bool(getattr(cfg, "compile", False)) and hasattr(
            state.critic, "enable_compile"
        ):
            state.critic.enable_compile(
                strict=bool(getattr(cfg, "compile_strict", False))
            )

        outer_changed = state.outer_version >= 0 and state.outer_version != self.agent.outer_version
        if outer_changed and bool(cfg.inner_rebase_persistent):
            if not actor_was_missing:
                self._refresh_persistent_component("actor", self._actor_base)
            if not critic_was_missing:
                self._refresh_persistent_component("critic", self._critic_base)

        if (
            cfg.inner_bootstrap_source == "inner_target"
            and state.critic_target is None
        ):
            state.critic_target = self._new_critic_target(state.critic)
        if self._critic_execution != "standard":
            # Only the online critic contains adapters. Its target tracks a
            # dense EMA of the effective weights, even for a LoRA solve.
            if cfg.inner_critic_adaptation == "lora_rl":
                state.critic.enable_lora_vmap()
            else:
                state.critic.enable_dense_vmap()
            state.critic_target.enable_dense_vmap()
        elif (cfg.inner_critic_adaptation == "lora_rl" and getattr(cfg, "inner_cuda_graph", False)
              and cfg.critic_ensemble_backend == "vmap"):
            # Legacy frozen evaluation batches only the online LoRA critic.
            state.critic.enable_lora_vmap()
        if self._critic_execution in ("packed", "selective", *LORA_EXECUTION_MODES):
            # Inside the captured solve: every replay reads the *current*
            # outer weights. Only the pack is shared across updates; prior
            # actions and predictions must be sampled anew for each batch.
            # Sharing prior tensors with the online module lets Torch 2.3
            # capture them as static attributes. Refill the same tensors on
            # every decision, including during whole-graph capture.
            reuse = (self._packed_prior[0] if self._packed_prior is not None
                     and self._critic_execution in ("lora_cached", "lora_merged") else None)
            self._packed_prior = pack_frozen_ensemble(self._critic_base, out=reuse)
            if self._critic_execution in LORA_EXECUTION_MODES:
                prepare_lora_packs_(
                    state.critic, state.critic_target, self._packed_prior, self._critic_execution,
                )
        if (
            state.critic_target is not None
            and bool(getattr(cfg, "compile", False))
            and hasattr(state.critic_target, "enable_compile")
        ):
            state.critic_target.enable_compile(
                strict=bool(getattr(cfg, "compile_strict", False))
            )
        if cfg.inner_operator == "td3" and state.actor_target is None:
            state.actor_target = deepcopy(state.actor).to(self.device).requires_grad_(False)

        if (
            state.actor_optim is None
            and str(cfg.inner_actor_optimizer_scope) == "action"
            and self._action_pool.actor_optim is not None
        ):
            state.actor_optim = self._action_pool.actor_optim
            self._action_pool.actor_optim = None
            self._reset_optimizer(state.actor_optim)
        if (
            state.critic_optim is None
            and str(cfg.inner_critic_optimizer_scope) == "action"
            and self._action_pool.critic_optim is not None
        ):
            state.critic_optim = self._action_pool.critic_optim
            self._action_pool.critic_optim = None
            self._reset_optimizer(state.critic_optim)

        if (
            state.actor_optim is None
            and cfg.inner_actor_adaptation != "frozen"
            and self._component_has_updates("actor")
        ):
            state.actor_optim = self._new_optimizer(state.actor, "actor")
        if (
            state.critic_optim is None
            and cfg.inner_critic_adaptation != "frozen"
            and self._component_has_updates("critic")
        ):
            state.critic_optim = self._new_optimizer(state.critic, "critic")

        if self._split_values and critic_was_missing:
            coefficient = self._actor_owner.alpha.detach().reshape(())
            if self._critic_owner.actor_loss_scale_enabled:
                coefficient = coefficient * self._critic_owner.actor_loss_scale.detach().reshape(())
            if getattr(cfg, "inner_value_initialization", "return") == "return":
                coefficient = torch.zeros_like(coefficient)
            state.value_composition = torch.stack((torch.ones_like(coefficient), coefficient)).clone()
            state.value_roles = ("primary", "initialization_residual")

        mode = str(cfg.inner_temperature_mode)
        if not self._inner_entropy_enabled:
            state.log_alpha = state.alpha_fixed = state.temperature_optim = None
        elif cfg.inner_operator == "tdambi":
            state.log_alpha = state.alpha_fixed = state.temperature_optim = None
            state.tdambi_scale = self._action_pool.tdambi_scale
            self._action_pool.tdambi_scale = None
            if state.tdambi_scale is None:
                state.tdambi_scale = torch.ones(1, device=self.device)
            else:
                state.tdambi_scale.fill_(1.0)
            state.tdambi_scale_initialized = False
            state.tdambi_scale_initial = None
            state.tdambi_calibration_samples = 0
            saved_scale = getattr(self.agent, "tdambi_checkpoint_scale", None)
            initialization = getattr(cfg, "tdambi_scale_initialization", "checkpoint_or_calibrate")
            if saved_scale is not None and initialization != "calibrate":
                state.tdambi_scale.copy_(saved_scale)
                state.tdambi_scale_initial = saved_scale.detach().clone()
                state.tdambi_scale_initialized = True
            elif initialization == "checkpoint":
                raise RuntimeError("TDAMBI requires a loaded checkpoint Q scale before acting.")
        elif mode == "inherit_outer":
            state.log_alpha = state.temperature_optim = None
            inherited_alpha = self._actor_owner.alpha.detach()
            if getattr(self._actor_owner, "log_ent_coef", None) is not None:
                inherited_alpha = inherited_alpha.clamp_min(_INNER_ALPHA_FLOOR)
            if (
                str(cfg.inner_temperature_scope) == "action"
                and self._action_pool.alpha_fixed is not None
            ):
                state.alpha_fixed = self._action_pool.alpha_fixed
                self._action_pool.alpha_fixed = None
                state.alpha_fixed.copy_(inherited_alpha)
            else:
                state.alpha_fixed = inherited_alpha.clone()
        elif mode == "fixed":
            state.log_alpha = state.temperature_optim = None
            if (
                str(cfg.inner_temperature_scope) == "action"
                and self._action_pool.alpha_fixed is not None
            ):
                state.alpha_fixed = self._action_pool.alpha_fixed
                self._action_pool.alpha_fixed = None
                state.alpha_fixed.fill_(float(cfg.inner_temperature))
            else:
                state.alpha_fixed = torch.tensor(
                    float(cfg.inner_temperature), device=self.device
                )
        elif cfg.inner_operator == "sac":
            if state.log_alpha is None:
                initial_alpha = self._initial_inner_alpha()
                if (
                    str(cfg.inner_temperature_scope) == "action"
                    and self._action_pool.log_alpha is not None
                ):
                    state.log_alpha = self._action_pool.log_alpha
                    self._action_pool.log_alpha = None
                    with torch.no_grad():
                        state.log_alpha.copy_(initial_alpha.log())
                    state.temperature_optim = self._action_pool.temperature_optim
                    self._action_pool.temperature_optim = None
                    self._reset_optimizer(state.temperature_optim)
                else:
                    state.log_alpha = torch.nn.Parameter(
                        initial_alpha.log().clone()
                    )
            state.alpha_fixed = None
            if (
                state.temperature_optim is None
                and self._component_has_updates("temperature")
            ):
                state.temperature_optim = torch.optim.Adam(
                    [state.log_alpha],
                    lr=float(cfg.inner_temperature_lr),
                    eps=float(cfg.inner_adam_eps),
                    capturable=False,
                    foreach=self.device.type == "cuda",
                )

        if state.replay is None:
            if (
                str(cfg.inner_replay_scope) == "action"
                and self._action_pool.replay is not None
            ):
                state.replay = self._action_pool.replay
                self._action_pool.replay = None
                state.replay.clear()
            else:
                state.replay = self._new_replay()
        elif outer_changed:
            # Latents are coordinates of the current encoder/dynamics and may
            # never survive a representation update.
            state.replay.clear()

        state.outer_version = self.agent.outer_version
        state.critic_steps = state.actor_steps = state.temperature_steps = 0
        state.target_steps = state.critic_target_steps = state.actor_target_steps = 0
        state.replay_draws = 0
        state.policy_evaluations = state.q_evaluations = 0
        state.sampled_ids.clear()
        state.sampled_sources.clear()
        state.explorer_actor_steps = state.explorer_critic_steps = 0
        state.explorer_critic_target_steps = 0
        state.explorer_temperature_steps = 0
        state.primary_rollouts = state.explorer_rollouts = 0
        state.primary_transitions = state.explorer_transitions = 0
        if actor_was_missing and not actor_restored:
            state.actor_params = trainable_parameters(state.actor)
            state.actor_trainable_count = sum(
                parameter.numel() for parameter in state.actor_params
            )
        if critic_was_missing and not critic_restored:
            state.critic_params = trainable_parameters(state.critic)
            state.critic_trainable_count = sum(
                parameter.numel() for parameter in state.critic_params
            )
        state.actor.train(cfg.inner_actor_adaptation != "frozen")
        # The critic uses LayerNorm rather than BatchNorm, so eval mode only
        # suppresses its inherited/adapter dropout; parameters and gradients
        # remain active for inner critic and actor updates.
        state.critic.train(
            cfg.inner_critic_adaptation != "frozen"
            and cfg.inner_critic_dropout_enabled
        )
        if state.critic_target is not None:
            state.critic_target.eval()
        if self._critic_execution == "selective":
            check_selective_modules(
                self.model, state.actor, state.critic_target,
            )
        if state.actor_target is not None:
            state.actor_target.eval()
        self._prepare_explorer_workspace()
        self._reset_parameter_noise_action_state()

    @property
    def _initialize_critic_from_outer_target(self):
        return (
            getattr(self.cfg, "inner_critic_target_initialization", "online")
            == "outer_target"
        )

    def _new_critic_target(self, critic):
        if self.cfg.inner_critic_adaptation == "lora_rl":
            return dense_lora_rl_critic(critic).to(self.device)
        target_base = (
            self._critic_outer_target if self._initialize_critic_from_outer_target else critic
        )
        target = deepcopy(target_base).to(self.device)
        if self._horizon_conditioning_horizon is not None and self._initialize_critic_from_outer_target:
            widen_horizon_module(target, self._horizon_conditioning_horizon)
        return target.requires_grad_(False)

    def make_modules_for_compatibility(self):
        """Legacy test/debug hook returning freshly created inner modules."""
        context = (
            self.rng.fork("initialization")
            if self._random_initialization_spec() is not None else nullcontext()
        )
        with context:
            actor = self._adapt_module(self._actor_base, "actor")
            critic = self._adapt_module(self._critic_base, "critic")
        target = self._new_critic_target(critic)
        actor_optim = self._new_optimizer(actor, "actor")
        critic_optim = self._new_optimizer(critic, "critic")
        return (
            actor,
            critic,
            target,
            actor_optim,
            critic_optim,
            trainable_parameters(actor),
            trainable_parameters(critic),
        )

    def _policy_action(
        self,
        z,
        policy,
        *,
        mode,
        generator,
        noise=None,
        std_scale=1.0,
        noise_std=0.0,
        inner_bounds=True,
        return_info=False,
        remaining_horizon=None,
    ):
        kwargs = {} if inner_bounds else self._actor_options
        if inner_bounds:
            kwargs = {
                "log_std_mapping": self.cfg.inner_log_std_mapping,
                "log_std_min": self.cfg.inner_log_std_min,
                "log_std_max": self.cfg.inner_log_std_max,
            }
        if remaining_horizon is not None:
            kwargs["remaining_horizon"] = remaining_horizon
        if mode == "policy_sample":
            if hasattr(self.model, "pi_action") and not return_info:
                return self.model.pi_action(
                    z,
                    policy=policy,
                    generator=generator,
                    noise=noise,
                    std_scale=std_scale,
                    **kwargs,
                ), None
            return self.model.pi(
                z,
                policy=policy,
                generator=generator,
                noise=noise,
                std_scale=std_scale,
                **kwargs,
            )
        if hasattr(self.model, "pi_action") and not return_info:
            mean = self.model.pi_action(
                z,
                policy=policy,
                deterministic=True,
                **kwargs,
            )
            info = None
        else:
            mean, info = self.model.pi(z, policy=policy, deterministic=True, **kwargs)
        if mode == "mean":
            return mean, info
        if mode != "mean_plus_gaussian":
            raise ValueError(f"Unknown action sampling mode: {mode!r}")
        if noise is None:
            noise = torch.randn(
                mean.shape,
                device=mean.device,
                dtype=mean.dtype,
                generator=generator,
            )
        return (mean + noise * float(noise_std)).clamp(-1.0, 1.0), info

    @torch.no_grad()
    def _collect_policy_population(
        self,
        root_z,
        policy,
        *,
        count,
        horizon,
        source,
        generator,
    ):
        """Collect one rollout population while preserving actor identity."""
        cfg, state = self.cfg, self.state
        z = root_z.expand(count, -1).clone()
        alive = torch.ones(count, dtype=torch.bool, device=self.device)
        lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        reward_sums = torch.zeros(count, device=self.device)
        discounted_rewards = torch.zeros(count, device=self.device)
        terminated_rollout = torch.zeros(count, dtype=torch.bool, device=self.device)
        discounts = torch.ones(count, device=self.device)
        transition_fields = ([], [], [], [], [])
        horizon_flags = []
        transition_count = 0
        std_scale = float(cfg.inner_behavior_std_scale)
        behavior_mode = str(cfg.inner_behavior_action)
        if behavior_mode == "policy_sample" and std_scale == 0.0:
            behavior_mode = "mean"

        for step in range(horizon):
            active = (
                torch.nonzero(alive, as_tuple=False).squeeze(-1)
                if cfg.episodic
                else torch.arange(count, device=self.device)
            )
            if active.numel() == 0:
                break
            active_z = z.index_select(0, active)
            action, _ = self._policy_action(
                active_z,
                policy,
                mode=behavior_mode,
                generator=generator,
                std_scale=max(std_scale, 1e-12),
                noise_std=cfg.inner_behavior_noise_std,
            )
            active_count = int(active.numel())
            state.policy_evaluations += active_count
            transition_count += active_count
            joint = self.model.joint_input(active_z, action)
            reward = self.model.decode_reward(self.model.reward_from_joint(joint))
            next_z = self.model.next_from_joint(joint)
            terminated = (
                (
                    self.model.termination(next_z)
                    > float(cfg.inner_termination_threshold)
                ).float()
                if cfg.episodic
                else reward.new_zeros(active_count, 1)
            )
            for field, value in zip(
                transition_fields,
                (active_z, action, reward, next_z, terminated),
            ):
                field.append(value)
            if getattr(cfg, "inner_finite_horizon", False):
                horizon_flags.append(torch.full_like(terminated, float(step == horizon - 1)))
            reward_vector = reward.squeeze(-1)
            lengths[active] += 1
            reward_sums[active] += reward_vector
            discounted_rewards[active] += discounts[active] * reward_vector
            discounts[active] *= float(self.agent.discount)
            z[active] = next_z
            if cfg.episodic:
                just_terminated = terminated.squeeze(-1) >= 0.5
                terminated_rollout[active] |= just_terminated
                alive[active] = ~just_terminated

        if transition_fields[0]:
            flattened_fields = tuple(
                torch.cat(values, dim=0) for values in transition_fields
            )
            state.replay.add_batch(
                *flattened_fields,
                source=int(source),
                **({"horizon_end": torch.cat(horizon_flags, dim=0)} if horizon_flags else {}),
            )
            transition_rewards = flattened_fields[2].reshape(-1)
            transition_terminated = flattened_fields[4].reshape(-1).to(
                dtype=torch.bool
            )
        else:
            transition_rewards = root_z.new_empty(0)
            transition_terminated = torch.empty(
                0, dtype=torch.bool, device=self.device
            )
        return {
            "lengths": lengths,
            "reward_sums": reward_sums,
            "discounted_rewards": discounted_rewards,
            "terminated": terminated_rollout,
            "transition_count": transition_count,
            "sources": torch.full(
                (count,), int(source), dtype=torch.uint8, device=self.device
            ),
            "transition_rewards": transition_rewards,
            "transition_terminated": transition_terminated,
            "transition_sources": torch.full(
                (transition_count,),
                int(source),
                dtype=torch.uint8,
                device=self.device,
            ),
        }

    def _parameter_noise_actor_spec(self):
        if self._parameter_noise_spec is None:
            self._parameter_noise_spec = classify_parameter_noise_actor(
                self.state.actor,
                action_dim=int(self.cfg.action_dim),
            )
        return self._parameter_noise_spec

    @torch.no_grad()
    def _calibrate_parameter_noise(self, root_z, generator):
        """Fit sigma at a round boundary using only previously known states."""
        cfg, state = self.cfg, self.state
        spec = self._parameter_noise_actor_spec()
        directions = int(cfg.inner_param_noise_calibration_directions)
        batch_size = int(cfg.inner_param_noise_calibration_batch_size)
        if int(root_z.shape[0]) != 1:
            raise ValueError(
                "Adaptive parameter-noise calibration expects one root latent."
            )
        calibration_rows = [root_z.detach()]
        replay_rows = min(max(0, batch_size - 1), int(state.replay.size))
        if replay_rows:
            # Uniform without replacement. Round one has an empty replay and
            # therefore calibrates on the root alone; later rounds can use at
            # most B-1 states that existed before the current collection.
            indices = torch.randperm(
                int(state.replay.size),
                device=self.device,
                generator=generator,
            )[:replay_rows]
            calibration_rows.append(
                state.replay.z[: state.replay.size]
                .index_select(0, indices)
                .detach()
            )
        sampled = torch.cat(calibration_rows, dim=0)
        calibration_latents = sampled.unsqueeze(0).expand(directions, -1, -1)
        deltas = sample_parameter_deltas(
            state.actor,
            spec,
            directions,
            generator=generator,
        )

        sigma = float(self._parameter_noise_stddev)
        target = float(cfg.inner_param_noise_target_action_rms)
        target_hit = False
        evaluations_per_probe = 2 * directions * int(sampled.shape[0])
        for _ in range(int(cfg.inner_param_noise_calibration_max_probes)):
            parameters = make_perturbed_actor_parameters(
                state.actor,
                spec,
                deltas,
                sigma,
            )
            measured = parameter_noise_action_rms(
                state.actor,
                spec,
                parameters,
                calibration_latents,
                chunk_size=_PARAMETER_NOISE_FUNCTIONAL_CHUNK_SIZE,
            )
            if not bool(torch.isfinite(measured).item()):
                raise RuntimeError(
                    "Adaptive parameter-noise calibration produced a non-finite "
                    "post-tanh action RMS."
                )
            self._parameter_noise_calibration_rms.append(measured.detach())
            self._parameter_noise_calibration_probes += 1
            self._parameter_noise_calibration_policy_evaluations += (
                evaluations_per_probe
            )
            state.policy_evaluations += evaluations_per_probe

            measured_value = float(measured.item())
            target_hit = abs(measured_value - target) <= 0.10 * target
            if target_hit:
                self._parameter_noise_sigma_bound_hits.append(0.0)
                break
            sigma = adapt_parameter_noise_stddev(
                sigma,
                measured_value,
                target,
                adaptation_rate=0.5,
                min_stddev=float(cfg.inner_param_noise_sigma_min),
                max_stddev=float(cfg.inner_param_noise_sigma_max),
                max_update_ratio=2.0,
            )
            at_bound = sigma in {
                float(cfg.inner_param_noise_sigma_min),
                float(cfg.inner_param_noise_sigma_max),
            }
            self._parameter_noise_sigma_bound_hits.append(float(at_bound))
            if at_bound:
                break

        self._parameter_noise_stddev = float(sigma)
        self._parameter_noise_sigma_values.append(float(sigma))
        self._parameter_noise_calibration_hits.append(float(target_hit))
        return spec

    @torch.no_grad()
    def _collect_parameter_noise_population(
        self,
        root_z,
        *,
        spec,
        batched_parameters,
        actor_count,
        rollouts_per_actor,
        horizon,
        generator,
    ):
        """Roll out K fixed perturbed actors with equal actor-major groups."""
        cfg, state = self.cfg, self.state
        count = actor_count * rollouts_per_actor
        z = (
            root_z.expand(actor_count, rollouts_per_actor, -1)
            .clone()
            .contiguous()
        )
        alive = torch.ones(count, dtype=torch.bool, device=self.device)
        lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        reward_sums = torch.zeros(count, device=self.device)
        discounted_rewards = torch.zeros(count, device=self.device)
        terminated_rollout = torch.zeros(
            count, dtype=torch.bool, device=self.device
        )
        discounts = torch.ones(count, device=self.device)
        transition_fields = ([], [], [], [], [])
        horizon_flags = []
        transition_count = 0
        action_dim = int(cfg.action_dim)
        std_scale = max(float(cfg.inner_behavior_std_scale), 1e-12)

        for step in range(horizon):
            active = (
                torch.nonzero(alive, as_tuple=False).squeeze(-1)
                if cfg.episodic
                else torch.arange(count, device=self.device)
            )
            if active.numel() == 0:
                break
            flat_z = z.reshape(count, -1)
            noisy_mean_raw = population_actor_mean_raw(
                state.actor,
                spec,
                batched_parameters,
                z,
                chunk_size=_PARAMETER_NOISE_FUNCTIONAL_CHUNK_SIZE,
            )
            clean_stats = self.model.policy_stats(
                flat_z,
                policy=state.actor,
                std_scale=std_scale,
                **self._inner_policy_kwargs(),
            )
            if noisy_mean_raw.shape != (
                actor_count,
                rollouts_per_actor,
                action_dim,
            ):
                raise RuntimeError(
                    "Perturbed actor population returned an unexpected action shape: "
                    f"{tuple(noisy_mean_raw.shape)}."
                )
            torch._assert_async(
                torch.isfinite(noisy_mean_raw).all(),
                "Adaptive parameter-noise behavior produced non-finite means.",
            )
            noise = torch.randn(
                noisy_mean_raw.shape,
                dtype=noisy_mean_raw.dtype,
                device=noisy_mean_raw.device,
                generator=generator,
            )
            clean_log_std = clean_stats["log_std"].reshape(
                actor_count, rollouts_per_actor, action_dim
            )
            action_population = torch.tanh(
                noisy_mean_raw + noise * clean_log_std.exp()
            )
            noisy_mean = torch.tanh(noisy_mean_raw).reshape(count, action_dim)
            clean_mean = clean_stats["mean"].reshape(count, action_dim)

            active_count = int(active.numel())
            active_z = flat_z.index_select(0, active)
            action = action_population.reshape(count, action_dim).index_select(
                0, active
            )
            torch._assert_async(
                torch.isfinite(action).all(),
                "Adaptive parameter-noise behavior produced non-finite actions.",
            )

            row_rms = (
                (noisy_mean - clean_mean).square().mean(dim=-1).sqrt()
            ).index_select(0, active)
            self._parameter_noise_behavior_action_rms.append(row_rms.detach())
            active_noisy_mean = noisy_mean.index_select(0, active)
            saturation = (active_noisy_mean.abs() >= 0.99).sum()
            if self._parameter_noise_saturation_sum is None:
                self._parameter_noise_saturation_sum = saturation
            else:
                self._parameter_noise_saturation_sum = (
                    self._parameter_noise_saturation_sum + saturation
                )
            self._parameter_noise_saturation_count += active_count * action_dim

            # Both the functional noisy actor and the clean actor statistics
            # execute for every fixed-shape group row at each horizon step.
            state.policy_evaluations += 2 * count
            transition_count += active_count
            joint = self.model.joint_input(active_z, action)
            reward = self.model.decode_reward(self.model.reward_from_joint(joint))
            next_z = self.model.next_from_joint(joint)
            terminated = (
                (
                    self.model.termination(next_z)
                    > float(cfg.inner_termination_threshold)
                ).float()
                if cfg.episodic
                else reward.new_zeros(active_count, 1)
            )
            for field, value in zip(
                transition_fields,
                (active_z, action, reward, next_z, terminated),
            ):
                field.append(value)
            if getattr(cfg, "inner_finite_horizon", False):
                horizon_flags.append(torch.full_like(terminated, float(step == horizon - 1)))
            reward_vector = reward.squeeze(-1)
            lengths[active] += 1
            reward_sums[active] += reward_vector
            discounted_rewards[active] += discounts[active] * reward_vector
            discounts[active] *= float(self.agent.discount)
            flat_z[active] = next_z
            if cfg.episodic:
                just_terminated = terminated.squeeze(-1) >= 0.5
                terminated_rollout[active] |= just_terminated
                alive[active] = ~just_terminated

        if transition_fields[0]:
            flattened_fields = tuple(
                torch.cat(values, dim=0) for values in transition_fields
            )
            state.replay.add_batch(
                *flattened_fields, source=1,
                **({"horizon_end": torch.cat(horizon_flags, dim=0)} if horizon_flags else {}),
            )
            transition_rewards = flattened_fields[2].reshape(-1)
            transition_terminated = flattened_fields[4].reshape(-1).to(
                dtype=torch.bool
            )
        else:
            transition_rewards = root_z.new_empty(0)
            transition_terminated = torch.empty(
                0, dtype=torch.bool, device=self.device
            )
        return {
            "lengths": lengths,
            "reward_sums": reward_sums,
            "discounted_rewards": discounted_rewards,
            "terminated": terminated_rollout,
            "transition_count": transition_count,
            "sources": torch.ones(count, dtype=torch.uint8, device=self.device),
            "transition_rewards": transition_rewards,
            "transition_terminated": transition_terminated,
            "transition_sources": torch.ones(
                transition_count, dtype=torch.uint8, device=self.device
            ),
        }

    @torch.no_grad()
    def _collect_parameter_noise_round(self, root_z):
        """Collect clean P and grouped parameter-noise populations."""
        cfg, state = self.cfg, self.state
        primary_count = int(cfg.inner_primary_rollouts_per_round)
        explorer_count = int(cfg.inner_explorer_rollouts_per_round)
        actor_count = int(cfg.inner_param_noise_actor_count)
        rollouts_per_actor = int(cfg.inner_param_noise_rollouts_per_actor)
        if explorer_count != actor_count * rollouts_per_actor:
            raise RuntimeError(
                "Adaptive parameter-noise rollout allocation is not exactly grouped."
            )
        if primary_count <= 0 or explorer_count <= 0:
            raise RuntimeError(
                "Adaptive parameter-noise rounds require non-empty populations."
            )

        training_modes = tuple(
            (module, bool(module.training))
            for root in (state.actor, self.model)
            for module in root.modules()
        )
        state.actor.eval()
        self.model.eval()
        try:
            # Calibration is logically part of round initialization. It sees
            # the root plus replay states from completed rounds only, and its
            # random draws cannot perturb behavior collection's RNG sequence.
            calibration_start = self._timer_start()
            with self.rng.fork("initialization") as calibration_generator:
                spec = self._calibrate_parameter_noise(
                    root_z,
                    calibration_generator,
                )
            self._timer_stop(
                "inner_param_noise_calibration_seconds", calibration_start
            )
            with self.rng.fork("collection") as generator:
                primary = self._collect_policy_population(
                    root_z,
                    state.actor,
                    count=primary_count,
                    horizon=int(cfg.inner_rollout_horizon),
                    source=0,
                    generator=generator,
                )
                deltas = sample_parameter_deltas(
                    state.actor,
                    spec,
                    actor_count,
                    generator=generator,
                )
                parameters = make_perturbed_actor_parameters(
                    state.actor,
                    spec,
                    deltas,
                    float(self._parameter_noise_stddev),
                )
                explorer = self._collect_parameter_noise_population(
                    root_z,
                    spec=spec,
                    batched_parameters=parameters,
                    actor_count=actor_count,
                    rollouts_per_actor=rollouts_per_actor,
                    horizon=int(cfg.inner_rollout_horizon),
                    generator=generator,
                )
        finally:
            for module, was_training in training_modes:
                module.training = was_training

        state.primary_rollouts += primary_count
        state.explorer_rollouts += explorer_count
        state.primary_transitions += int(primary["transition_count"])
        state.explorer_transitions += int(explorer["transition_count"])
        return {
            key: torch.cat((primary[key], explorer[key]), dim=0)
            for key in (
                "lengths",
                "reward_sums",
                "discounted_rewards",
                "terminated",
                "sources",
                "transition_rewards",
                "transition_terminated",
                "transition_sources",
            )
        } | {
            "transition_count": int(primary["transition_count"])
            + int(explorer["transition_count"])
        }

    @torch.no_grad()
    def _collect_explorer_round(self, root_z):
        """Collect exact P/R populations into one source-labelled replay."""
        cfg, state = self.cfg, self.state
        total = int(cfg.inner_rollouts_per_round)
        horizon = int(cfg.inner_rollout_horizon)
        primary_exact = total * float(cfg.inner_prior_rollout_weight)
        primary_count = int(round(primary_exact))
        if not math.isclose(primary_exact, primary_count, abs_tol=1e-9):
            raise RuntimeError(
                "inner_rollouts_per_round * inner_prior_rollout_weight must "
                "resolve to an integer population."
            )
        explorer_count = total - primary_count
        if primary_count <= 0 or explorer_count <= 0:
            raise RuntimeError("Active explorer rounds require non-empty P and R populations.")

        training_modes = tuple(
            (module, bool(module.training))
            for root in (state.actor, state.explorer_actor, self.model)
            for module in root.modules()
        )
        state.actor.eval()
        state.explorer_actor.eval()
        self.model.eval()
        try:
            with self.rng.fork("collection") as generator:
                # Fixed order is part of the reproducibility contract.
                primary = self._collect_policy_population(
                    root_z,
                    state.actor,
                    count=primary_count,
                    horizon=horizon,
                    source=0,
                    generator=generator,
                )
                explorer = self._collect_policy_population(
                    root_z,
                    state.explorer_actor,
                    count=explorer_count,
                    horizon=horizon,
                    source=1,
                    generator=generator,
                )
        finally:
            # Restore exact per-module modes; calling model.train(...) here
            # would incorrectly switch frozen target critics back to training.
            for module, was_training in training_modes:
                module.training = was_training

        state.primary_rollouts += primary_count
        state.explorer_rollouts += explorer_count
        state.primary_transitions += int(primary["transition_count"])
        state.explorer_transitions += int(explorer["transition_count"])
        return {
            key: torch.cat((primary[key], explorer[key]), dim=0)
            for key in (
                "lengths",
                "reward_sums",
                "discounted_rewards",
                "terminated",
                "sources",
                "transition_rewards",
                "transition_terminated",
                "transition_sources",
            )
        } | {
            "transition_count": int(primary["transition_count"])
            + int(explorer["transition_count"])
        }

    def _collection_chunks(self, root_z):
        """Yield only after replay contains the next eligible collection chunk.

        Step timing suspends the collector while the caller optimizes, keeping
        branch states alive until their next actions use the updated actor.
        The last chunk carries the complete round's rollout statistics.
        """
        if self._interleaves_updates:
            yield from self._collect_stepwise_round(root_z)
        else:
            start = self._timer_start()
            rollout = self._collect_round(root_z)
            self._timer_stop("inner_rollout_seconds", start)
            yield rollout

    def _rollout_step_kernel(self, z, policy_noise, reward_support, remaining_horizon=None):
        """One pure parallel model step; replay and optimization stay outside."""
        cfg = self.cfg
        std_scale = float(cfg.inner_behavior_std_scale)
        behavior_mode = str(cfg.inner_behavior_action)
        if behavior_mode == "policy_sample" and std_scale == 0.0:
            behavior_mode = "mean"
        action, _ = self._policy_action(
            z, self.state.actor, mode=behavior_mode, generator=None,
            noise=policy_noise if policy_noise.numel() else None,
            std_scale=max(std_scale, 1e-12),
            noise_std=cfg.inner_behavior_noise_std,
            remaining_horizon=remaining_horizon,
        )
        joint = self.model.joint_input(z, action)
        reward_prediction = self.model.reward_from_joint(joint)
        if bool(getattr(cfg, "compile", False)):
            reward = self.model.decode_reward(reward_prediction, support=reward_support)
        else:
            reward = self.model.decode_reward(reward_prediction)
        return action, reward, self.model.next_from_joint(joint)

    @torch.no_grad()
    def _collect_stepwise_round(self, root_z):
        cfg, state = self.cfg, self.state
        count = int(cfg.inner_rollouts_per_round)
        horizon = int(cfg.inner_rollout_horizon)
        if count == 0:
            yield self._collect_round(root_z)
            return

        start = self._timer_start()
        z = root_z.expand(count, -1).clone()
        lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        reward_sums = root_z.new_zeros(count)
        discounted_rewards = root_z.new_zeros(count)
        terminated_rollout = torch.zeros(count, dtype=torch.bool, device=self.device)
        reward_support = td_math.categorical_support(root_z, cfg)
        behavior_mode = str(cfg.inner_behavior_action)
        if behavior_mode == "policy_sample" and float(cfg.inner_behavior_std_scale) == 0.0:
            behavior_mode = "mean"
        needs_noise = behavior_mode in {"policy_sample", "mean_plus_gaussian"}
        for step in range(horizon):
            if step:
                start = self._timer_start()
            active = (
                torch.nonzero(~terminated_rollout, as_tuple=False).squeeze(-1)
                if cfg.episodic else None
            )
            active_z = z[active] if active is not None else z
            active_count = int(active_z.shape[0])
            if active_count == 0:
                self._timer_stop("inner_rollout_seconds", start)
                break
            state.actor.eval()
            self.model.eval()
            # Close this RNG fork before yielding to the optimizer. No global
            # RNG or module-mode context spans a collection/update boundary.
            with self.rng.fork("collection") as generator:
                noise = (
                    torch.randn(
                        (active_count, int(cfg.action_dim)), device=self.device,
                        dtype=root_z.dtype, generator=generator,
                    ) if needs_noise else root_z.new_empty(0)
                )
                # Episodic populations compact as trajectories terminate, as
                # in the existing eager episodic collector.
                kernel = (
                    self._rollout_step_kernel if cfg.episodic
                    else self._compile_regions["rollout"]
                )
                remaining_horizon = self._remaining_horizon(active_z, step)
                action, reward, next_z = kernel(
                    active_z, noise, reward_support,
                    **self._horizon_kwargs(remaining_horizon),
                )
                done = (
                    (self.model.termination(next_z) > float(cfg.inner_termination_threshold)).float()
                    if cfg.episodic else reward.new_zeros(active_count, 1)
                )
            state.replay.add_batch(
                active_z, action, reward, next_z, done,
                **({"horizon_end": torch.full_like(done, float(step == horizon - 1))}
                   if getattr(cfg, "inner_finite_horizon", False) else {}),
                **({"remaining_horizon": remaining_horizon, "validate": False}
                   if remaining_horizon is not None else {}),
            )
            state.policy_evaluations += active_count
            rows = active if active is not None else slice(None)
            lengths[rows] += 1
            reward_sums[rows] += reward.squeeze(-1)
            discounted_rewards[rows] += reward.squeeze(-1) * (float(self.agent.discount) ** step)
            terminated_rollout[rows] |= done.squeeze(-1) >= 0.5
            z[rows] = next_z
            state.actor.train()
            self._timer_stop("inner_rollout_seconds", start)
            yield {
                "lengths": lengths,
                "reward_sums": reward_sums,
                "discounted_rewards": discounted_rewards,
                "terminated": terminated_rollout,
                "transition_count": active_count,
                "rollout_step": step + 1,
            }

    @torch.no_grad()
    def _collect_round(self, root_z):
        cfg, state = self.cfg, self.state
        if self._parameter_noise_active:
            return self._collect_parameter_noise_round(root_z)
        if self._materialized_explorer_active:
            return self._collect_explorer_round(root_z)
        count = int(cfg.inner_rollouts_per_round)
        horizon = int(cfg.inner_rollout_horizon)
        if count == 0:
            empty = root_z.new_empty((0,))
            return {
                "lengths": empty.to(dtype=torch.long),
                "reward_sums": empty,
                "discounted_rewards": empty,
                "terminated": empty.to(dtype=torch.bool),
                "transition_count": 0,
            }

        if self._retrace_enabled:
            return self._collect_retrace_round(root_z)
        if not cfg.episodic:
            return self._collect_dense_round(root_z, count=count, horizon=horizon)

        z = root_z.expand(count, -1).clone()
        alive = torch.ones(count, dtype=torch.bool, device=self.device)
        lengths = torch.zeros(count, dtype=torch.long, device=self.device)
        reward_sums = torch.zeros(count, device=self.device)
        discounted_rewards = torch.zeros(count, device=self.device)
        terminated_rollout = torch.zeros(count, dtype=torch.bool, device=self.device)
        discounts = torch.ones(count, device=self.device)

        state.actor.eval()
        self.model.eval()
        transition_fields = ([], [], [], [], [])
        horizon_flags = []
        remaining_horizons = []
        transition_count = 0
        with self.rng.fork("collection") as generator:
            for step in range(horizon):
                active = torch.nonzero(alive, as_tuple=False).squeeze(-1)
                if active.numel() == 0:
                    break
                transition_count += int(active.numel())
                active_z = z[active]
                std_scale = float(cfg.inner_behavior_std_scale)
                behavior_mode = str(cfg.inner_behavior_action)
                if behavior_mode == "policy_sample" and std_scale == 0.0:
                    behavior_mode = "mean"
                action, _ = self._policy_action(
                    active_z,
                    state.actor,
                    mode=behavior_mode,
                    generator=generator,
                    std_scale=max(std_scale, 1e-12),
                    noise_std=cfg.inner_behavior_noise_std,
                    remaining_horizon=self._remaining_horizon(active_z, step),
                )
                state.policy_evaluations += int(active.numel())
                joint = self.model.joint_input(active_z, action)
                reward = self.model.decode_reward(self.model.reward_from_joint(joint))
                next_z = self.model.next_from_joint(joint)
                if cfg.episodic:
                    terminated = (
                        self.model.termination(next_z)
                        > float(cfg.inner_termination_threshold)
                    ).float()
                transition_fields[0].append(active_z)
                transition_fields[1].append(action)
                transition_fields[2].append(reward)
                transition_fields[3].append(next_z)
                transition_fields[4].append(terminated)
                if getattr(cfg, "inner_finite_horizon", False):
                    horizon_flags.append(torch.full_like(terminated, float(step == horizon - 1)))
                if self._horizon_conditioning_horizon is not None:
                    remaining_horizons.append(self._remaining_horizon(active_z, step))
                reward_vector = reward.squeeze(-1)
                lengths[active] += 1
                reward_sums[active] += reward_vector
                discounted_rewards[active] += discounts[active] * reward_vector
                discounts[active] *= float(self.agent.discount)
                z[active] = next_z
                just_terminated = terminated.squeeze(-1) >= 0.5
                terminated_rollout[active] |= just_terminated
                alive[active] = ~just_terminated

        if transition_fields[0]:
            state.replay.add_batch(
                *(torch.cat(values, dim=0) for values in transition_fields),
                **({"horizon_end": torch.cat(horizon_flags, dim=0)} if horizon_flags else {}),
                **({"remaining_horizon": torch.cat(remaining_horizons, dim=0), "validate": False}
                   if remaining_horizons else {}),
            )

        if cfg.inner_actor_adaptation != "frozen":
            state.actor.train()
        return {
            "lengths": lengths,
            "reward_sums": reward_sums,
            "discounted_rewards": discounted_rewards,
            "terminated": terminated_rollout,
            "transition_count": transition_count,
        }

    def _dense_rollout_kernel(self, root_z, policy_noise, reward_support):
        """Pure rollout; the collector owns no_grad, replay and counters.

        Keep this compile entrypoint undecorated: the locked PyTorch version
        cannot capture a no_grad-decorated bound method with fullgraph=True.
        """
        cfg, state = self.cfg, self.state
        count = int(cfg.inner_rollouts_per_round)
        horizon = int(cfg.inner_rollout_horizon)
        z = root_z.expand(count, -1)
        reward_sums = root_z.new_zeros(count)
        discounted_rewards = root_z.new_zeros(count)
        transitions = []
        std_scale = float(cfg.inner_behavior_std_scale)
        behavior_mode = str(cfg.inner_behavior_action)
        if behavior_mode == "policy_sample" and std_scale == 0.0:
            behavior_mode = "mean"

        for step in range(horizon):
            action, _ = self._policy_action(
                z,
                state.actor,
                mode=behavior_mode,
                generator=None,
                noise=(policy_noise[step] if policy_noise.numel() else None),
                std_scale=max(std_scale, 1e-12),
                noise_std=cfg.inner_behavior_noise_std,
                remaining_horizon=self._remaining_horizon(z, step),
            )
            joint = self.model.joint_input(z, action)
            reward_prediction = self.model.reward_from_joint(joint)
            if bool(getattr(cfg, "compile", False)):
                reward = self.model.decode_reward(reward_prediction, support=reward_support)
            else:
                reward = self.model.decode_reward(reward_prediction)
            next_z = self.model.next_from_joint(joint)
            terminated = reward.new_zeros(count, 1)
            fields = (z, action, reward, next_z, terminated)
            if getattr(cfg, "inner_finite_horizon", False):
                fields += (torch.full_like(terminated, float(step == horizon - 1)),)
            if self._horizon_conditioning_horizon is not None:
                fields += (self._remaining_horizon(z, step),)
            transitions.append(torch.cat(fields, dim=-1))
            reward_vector = reward.squeeze(-1)
            reward_sums = reward_sums + reward_vector
            discounted_rewards = discounted_rewards + (
                reward_vector * (float(self.agent.discount) ** step)
            )
            z = next_z

        return (
            torch.cat(transitions, dim=0),
            reward_sums,
            discounted_rewards,
        )

    @torch.no_grad()
    def _collect_dense_round(self, root_z, *, count, horizon):
        """Fixed-shape rollout for non-episodic world models."""
        cfg, state = self.cfg, self.state
        std_scale = float(cfg.inner_behavior_std_scale)
        behavior_mode = str(cfg.inner_behavior_action)
        if behavior_mode == "policy_sample" and std_scale == 0.0:
            behavior_mode = "mean"

        state.actor.eval()
        self.model.eval()
        needs_noise = behavior_mode in {"policy_sample", "mean_plus_gaussian"}
        with self.rng.fork("collection") as generator:
            if needs_noise:
                # Draw once per horizon step, exactly matching eager RNG
                # progression, then pass tensors (not Generators) into Dynamo.
                policy_noise = torch.stack(
                    [
                        torch.randn(
                            (count, int(cfg.action_dim)),
                            device=self.device,
                            dtype=root_z.dtype,
                            generator=generator,
                        )
                        for _ in range(horizon)
                    ],
                    dim=0,
                )
            else:
                policy_noise = root_z.new_empty((0, count, int(cfg.action_dim)))
            reward_support = td_math.categorical_support(root_z, cfg)
            rollout = self._compile_regions["rollout"](
                root_z,
                policy_noise,
                reward_support,
            )

        state.replay.add_packed(
            rollout[0],
            **({"validate": False} if self._horizon_conditioning_horizon is not None else {}),
        )
        state.policy_evaluations += count * horizon
        if cfg.inner_actor_adaptation != "frozen":
            state.actor.train()
        return {
            "lengths": torch.full(
                (count,), horizon, dtype=torch.long, device=self.device
            ),
            "reward_sums": rollout[1],
            "discounted_rewards": rollout[2],
            "terminated": torch.zeros(count, dtype=torch.bool, device=self.device),
            "transition_count": count * horizon,
        }

    def _sample_batch(self, indices=None):
        replacement = self.cfg.inner_replay_sampling == "with_replacement"
        kwargs = {
            "replacement": replacement,
            "generator": self.rng.generator("replay"),
        }
        if indices is not None:
            kwargs["indices"] = indices
        try:
            batch = self.state.replay.sample(
                self.cfg.inner_batch_size,
                include_ids=self._collect_diagnostics,
                **kwargs,
            )
        except TypeError:
            # Backward-compatible bridge for custom replay implementations.
            batch = self.state.replay.sample(self.cfg.inner_batch_size, **kwargs)
        self.state.replay_draws += int(batch["z"].shape[0])
        if self._collect_diagnostics and "sample_ids" in batch:
            self.state.sampled_ids.append(batch["sample_ids"].detach())
        if "source" in batch:
            self.state.sampled_sources.append(batch["source"].detach())
        return batch

    @torch.no_grad()
    def _mix_outer_critic_batch(self, batch):
        """Replace critic rows with real transitions, retaining actor replay.

        The original imagined minibatch is never mutated. Real observations
        are encoded anew with the frozen current representation, and real
        transitions always use the ordinary inner Bellman continuation.
        """
        fraction = float(getattr(self.cfg, "inner_outer_replay_fraction", 0.0))
        if fraction == 0.0:
            return batch, {}
        batch_size = int(batch["z"].shape[0])
        count = int(math.floor(fraction * batch_size + 0.5))
        replay = getattr(self, "outer_replay_buffer", None)
        available = (
            replay is not None and replay.num_sampleable_transitions > 0
        )
        metrics = {
            "outer_replay_available": float(available),
            "outer_replay_samples": 0.0,
            "outer_replay_fraction": 0.0,
        }
        if not available or count == 0:
            if not available and not getattr(self, "_warned_empty_outer_replay", False):
                warnings.warn(
                    "inner_outer_replay_fraction requested real critic data, but no "
                    "usable outer replay is available; using imagined data until "
                    "replay is populated (realized fraction=0).",
                    RuntimeWarning, stacklevel=2,
                )
                self._warned_empty_outer_replay = True
            return batch, metrics
        obs, action, reward, next_obs, terminated, task = replay.sample_transitions(
            count, generator=self.rng.generator("replay")
        )
        with self.rng.fork("observation"):
            encoded = self.model.encode(
                torch.cat((obs, next_obs), dim=0),
                None if task is None else torch.cat((task, task), dim=0),
            )
            real_z, real_next_z = encoded.split(count, dim=0)
        real = {
            "z": real_z,
            "action": action,
            "reward": reward,
            "next_z": real_next_z,
            "terminated": terminated,
        }
        mixed = {}
        imagined_count = batch_size - count
        for name, value in batch.items():
            if name in real:
                rows = real[name].to(device=value.device, dtype=value.dtype)
            elif name == "horizon_end":
                rows = value.new_zeros((count, *value.shape[1:]))
            elif name == "source":
                # Primary/explorer source summaries describe imagined data;
                # label real rows separately so neither inherits their errors.
                rows = value.new_full((count, *value.shape[1:]), 2)
            else:
                # Sample IDs refer to imagined replay and cannot describe real
                # rows. Critic kernels need neither index metadata field.
                continue
            mixed[name] = torch.cat((value[:imagined_count], rows), dim=0)
        metrics["outer_replay_samples"] = float(count)
        metrics["outer_replay_fraction"] = float(count) / float(batch_size)
        return mixed, metrics

    def _bootstrap_q(
        self,
        z,
        action,
        *,
        pair_indices=None,
        trusted_pair_indices=False,
        remaining_horizon=None,
    ):
        source = str(self.cfg.inner_bootstrap_source)
        kwargs = {"reduction": self.cfg.inner_q_target_reduction}
        kwargs.update(self._horizon_kwargs(remaining_horizon))
        if source == "inner_target":
            kwargs["qs"] = self.state.critic_target
        elif source == "outer_target":
            if self._aux_return_active:
                kwargs["qs"] = self._critic_outer_target
            else:
                kwargs["target"] = True
        elif source == "outer_online":
            if self._aux_return_active:
                kwargs["qs"] = self._critic_base
        else:
            raise ValueError(f"Unknown inner bootstrap source: {source!r}")
        return self.model.Q(
            z,
            action,
            pair_indices=pair_indices,
            trusted_pair_indices=trusted_pair_indices,
            **kwargs,
        )

    def _sample_pair_indices(self, generator):
        return self.model.q_backend.sample_pair_indices(
            self.device,
            generator=generator,
        )

    def _prior_noise(self, next_z):
        count = int(next_z.shape[0])
        self.state.policy_evaluations += count
        self.state.q_evaluations += count
        return torch.randn(
            (*next_z.shape[:-1], int(self.cfg.action_dim)),
            device=next_z.device, dtype=next_z.dtype,
            generator=self.rng.generator("bootstrap"),
        )

    def _prior_bootstrap(self, next_z, noise):
        """The MPPI tail: outer distribution, online Q, no extra entropy."""
        with torch.no_grad():
            if self._aux_return_active:
                action, _ = self.model.pi(
                    next_z, policy=self._horizon_actor, noise=noise,
                    **self._horizon_actor_options,
                )
                return self.model.Q(
                    next_z, action, qs=self._horizon_critic,
                    reduction=self.cfg.mppi_terminal_q_reduction,
                )
            action, _ = self.model.pi(next_z, noise=noise)
            if self._packed_prior is not None:
                logits = packed_forward(self._packed_prior, self.model.joint_input(next_z, action))
                return self.model.q_backend.reduce(
                    self.model.q_backend.decode(logits), self.cfg.mppi_terminal_q_reduction,
                )
            kwargs = {"projection": "return"} if self._split_values else {}
            reduction = "min_pair" if self._split_values else self.cfg.mppi_terminal_q_reduction
            return self.model.Q(next_z, action, reduction=reduction, **kwargs)

    def _sac_target(self, reward, terminated, bootstrap):
        if (getattr(self.cfg, "inner_finite_horizon", False)
                or getattr(self.cfg, "inner_outer_replay_fraction", 0.0) > 0):
            # Multiplication by zero does not mask NaN/Inf. Select first so
            # a truly terminal row cannot inherit an unused continuation.
            bootstrap = torch.where(terminated == 1, 0.0, bootstrap)
        return reward + float(self.agent.discount) * (1.0 - terminated) * bootstrap

    def _sac_critic_kernel(
        self,
        z,
        action,
        reward,
        next_z,
        terminated,
        alpha,
        policy_noise,
        pair_indices,
        horizon_end=None,
        prior_noise=None,
        *,
        actor_loss_scale=None,
        remaining_horizon=None,
    ):
        """Pure SAC critic loss region; the optimizer step stays eager."""
        if self._split_values:
            return self._split_sac_critic_kernel(
                z, action, reward, next_z, terminated, alpha, policy_noise,
                pair_indices, horizon_end, prior_noise, actor_loss_scale=actor_loss_scale,
            )
        state, cfg = self.state, self.cfg
        current_horizon_kwargs = self._horizon_kwargs(remaining_horizon)
        # Boundary rows use only the frozen prior. Keep their unused inner
        # continuation index valid without introducing a learned h=0 slot.
        next_horizon_kwargs = self._horizon_kwargs(
            None if remaining_horizon is None else (remaining_horizon - 1).clamp_min(1)
        )
        target_q = self._sac_bootstrap_target(
            next_z, policy_noise, pair_indices, alpha, actor_loss_scale,
            horizon_end, prior_noise, reward, terminated, next_horizon_kwargs,
        )

        predictions = self.model.q_predictions(
            z, action, qs=state.critic, **current_horizon_kwargs,
        )
        critic_loss = self.model.critic_loss(predictions, target_q)
        loss_coef = float(getattr(cfg, "inner_critic_loss_coef", 1.0))
        if loss_coef != 1.0:
            critic_loss = loss_coef * critic_loss
        values = self.model.q_backend.decode(predictions.detach())
        clip_fraction = values.new_zeros(())
        if cfg.q_representation == "distributional":
            symlog_target = td_math.symlog(target_q.detach())
            clip_fraction = (
                (symlog_target <= float(cfg.q_vmin))
                | (symlog_target >= float(cfg.q_vmax))
            ).float().mean()
        return critic_loss, values, target_q, clip_fraction

    def _sac_bootstrap_target(self, next_z, policy_noise, pair_indices, alpha, actor_loss_scale,
                              horizon_end, prior_noise, reward, terminated, next_horizon_kwargs):
        state, cfg = self.state, self.cfg
        with torch.no_grad():
            next_action, next_info = self.model.pi(
                next_z,
                policy=state.actor,
                noise=policy_noise,
                log_std_mapping=cfg.inner_log_std_mapping,
                log_std_min=cfg.inner_log_std_min,
                log_std_max=cfg.inner_log_std_max,
                **self.agent._inner_critic_entropy_kwargs(),
                **next_horizon_kwargs,
            )
            if self._critic_execution == "selective":
                if horizon_end is None or prior_noise is None or pair_indices is not None:
                    raise ValueError("Selective bootstrap needs a finite horizon and full ensemble.")
                prior_action, _ = self.model.pi(next_z, noise=prior_noise)
                bootstrap = selective_bootstrap(
                    self.model, state.critic_target, self._packed_prior, next_z,
                    next_action, prior_action, horizon_end, cfg.inner_q_target_reduction,
                )
                return self._sac_target(reward, terminated, bootstrap)
            if pair_indices is None:
                next_q = self._bootstrap_q(next_z, next_action, **next_horizon_kwargs)
            else:
                next_q = self._bootstrap_q(
                    next_z,
                    next_action,
                    pair_indices=pair_indices,
                    trusted_pair_indices=True,
                    **next_horizon_kwargs,
                )
            bootstrap = next_q
            if cfg.inner_sac_critic_target == "entropy_augmented":
                coefficient = alpha
                if self._sac_actor_loss_scale_enabled:
                    if actor_loss_scale is None:
                        raise RuntimeError(
                            "Scaled inner entropy target requires the action-local "
                            "actor_loss_scale tensor."
                        )
                    coefficient = coefficient * actor_loss_scale.detach().reshape(())
                bootstrap = bootstrap + coefficient * policy_entropy(
                    next_info, cfg.inner_actor_entropy_mode
                )
            if horizon_end is not None:
                prior_value = self._prior_bootstrap(next_z, prior_noise)
                bootstrap = torch.where(horizon_end.bool(), prior_value, bootstrap)
            return self._sac_target(reward, terminated, bootstrap)

    def _split_sac_targets(self, reward, terminated, next_components, next_entropy,
                           alpha, horizon_end=None, prior_value=None, *, actor_loss_scale=None):
        """Targets for a primary value and homogeneous initialization residual.

        Their weighted sum obeys the scalar inner SAC Bellman equation. A
        frozen-prior boundary replaces the entire continuation, including the
        residual and the immediate next-action entropy bonus.
        """
        primary = next_components[..., 0, :]
        residual = next_components[..., 1, :]
        if self._inner_entropy_enabled:
            coefficient = alpha.detach()
            if self._sac_actor_loss_scale_enabled:
                if actor_loss_scale is None:
                    raise RuntimeError("Split inner SAC requires its frozen action scale.")
                coefficient = coefficient * actor_loss_scale.detach().reshape(())
            primary = primary + coefficient * next_entropy
        if horizon_end is not None:
            primary = torch.where(horizon_end.bool(), prior_value, primary)
            residual = torch.where(horizon_end.bool(), 0.0, residual)
        return torch.stack((
            self._sac_target(reward, terminated, primary),
            self._sac_target(torch.zeros_like(reward), terminated, residual),
        ), dim=-2)

    def _split_sac_critic_kernel(
        self, z, action, reward, next_z, terminated, alpha, policy_noise,
        pair_indices, horizon_end=None, prior_noise=None, *, actor_loss_scale=None,
    ):
        state, cfg = self.state, self.cfg
        weights = state.value_composition
        with torch.no_grad():
            next_action, next_info = self.model.pi(
                next_z, policy=state.actor, noise=policy_noise,
                log_std_mapping=cfg.inner_log_std_mapping,
                log_std_min=cfg.inner_log_std_min, log_std_max=cfg.inner_log_std_max,
            )
            next_values = self.model.q_values(next_z, next_action, qs=state.critic_target)
            next_components = self.model.reduce_components(
                next_values, cfg.inner_q_target_reduction, weights=weights,
                pair_indices=pair_indices, trusted_pair_indices=pair_indices is not None,
            )
            prior_value = None if horizon_end is None else self._prior_bootstrap(next_z, prior_noise)
            targets = self._split_sac_targets(
                reward, terminated, next_components, -next_info["log_prob"],
                alpha, horizon_end, prior_value, actor_loss_scale=actor_loss_scale,
            )
        predictions = self.model.q_predictions(z, action, qs=state.critic)
        component_losses = self.model.critic_loss(predictions, targets, reduction="none")
        # c=0 trains only the primary head at the legacy full coefficient.
        # A nonzero residual receives equal CE weight, independent of c's size.
        has_residual = weights[1] != 0
        primary_weight = torch.where(has_residual, 0.5, 1.0)
        residual_weight = torch.where(has_residual, 0.5, 0.0)
        loss = (primary_weight * component_losses[..., 0, :]
                + residual_weight * component_losses[..., 1, :]).mean()
        loss = float(getattr(cfg, "inner_critic_loss_coef", 1.0)) * loss
        components = self.model.q_backend.decode(predictions.detach())
        values = self.model.project_values(components, weights=weights)
        target_q = self.model.project_values(targets, weights=weights)
        support = self.model.q_backend.value_codec.support(targets)
        clipped = ((targets < support[0]) | (targets > support[-1])).float()
        metrics = {}
        for index, role in enumerate(state.value_roles):
            metrics[f"{role}_critic_loss"] = component_losses[..., index, :].detach().mean()
            metrics[f"{role}_q_mean"] = components[..., index, :].mean()
            metrics[f"{role}_target_mean"] = targets[..., index, :].mean()
            metrics[f"{role}_target_clip_fraction"] = clipped[..., index, :].mean()
        metrics["value_composition_coefficient"] = weights[1].detach()
        alpha_used = alpha.detach() if self._inner_entropy_enabled else alpha.new_zeros(())
        metrics["alpha_used"] = alpha_used.reshape(())
        metrics["effective_entropy_coefficient"] = (
            alpha_used if actor_loss_scale is None else alpha_used * actor_loss_scale.detach().reshape(())
        ).reshape(())
        return loss, values, target_q, clipped.mean(), metrics

    def _sac_critic_step(self, batch, alpha, *, actor_loss_scale=None):
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        generator = self.rng.generator("bootstrap")
        policy_noise = torch.randn(
            (*batch["next_z"].shape[:-1], int(cfg.action_dim)),
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        # Keep pair selection inside Q with generator=None. It must follow any
        # forked-default dropout draws exactly as it did in eager execution.
        pair_indices = None
        horizon_args = ()
        if getattr(cfg, "inner_finite_horizon", False):
            horizon_args = (batch["horizon_end"], self._prior_noise(batch["next_z"]))
        scale_kwargs = (
            {"actor_loss_scale": actor_loss_scale}
            if self._sac_actor_loss_scale_enabled
            and (self._split_values or cfg.inner_sac_critic_target == "entropy_augmented")
            else {}
        )
        outputs = self._compile_regions["critic"](
            batch["z"],
            batch["action"],
            batch["reward"],
            batch["next_z"],
            batch["terminated"],
            alpha,
            policy_noise,
            pair_indices,
            *horizon_args,
            **scale_kwargs,
            **self._horizon_kwargs(batch.get("remaining_horizon")),
        )
        critic_loss, values, target_q, clip_fraction = outputs[:4]
        state.policy_evaluations += batch_size
        state.q_evaluations += batch_size

        state.q_evaluations += batch_size
        state.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.critic_params, float(cfg.inner_critic_grad_clip_norm)
        )
        state.critic_optim.step()
        if self._critic_execution == "lora_merged":
            # Paired slots may query the online Q before their target update.
            state.critic._merged_weights = None
        state.critic_steps += 1
        state.critic_lifetime_steps += 1

        metrics = {
            "critic_loss": critic_loss.detach(),
            "critic_grad_norm": torch.as_tensor(grad_norm).detach(),
            "q_mean": values.mean(),
            "q_abs_mean": values.abs().mean(),
            "q_target_mean": target_q.mean(),
            "q_target_clip_fraction": clip_fraction.detach(),
            "td_error_abs_mean": (values - target_q.unsqueeze(0)).abs().mean(),
        }
        if self._split_values:
            metrics.update(outputs[4])
        metrics.update(self._source_td_metrics(batch, values, target_q))
        return metrics

    @staticmethod
    def _source_td_metrics(batch, values, target_q, *, prefix=""):
        if "source" not in batch:
            return {}
        row_error = (values - target_q.unsqueeze(0)).abs().mean(dim=0).reshape(-1)
        source = batch["source"].reshape(-1).to(dtype=torch.long)
        result = {}
        for value, label in ((0, "primary"), (1, "explorer")):
            selected = row_error[source == value]
            if selected.numel():
                stem = f"{prefix}{label}_td_error_abs"
                result[f"{stem}_mean"] = selected.mean()
                result[f"{stem}_sum"] = selected.sum()
                result[f"{stem}_count"] = selected.new_tensor(selected.numel())
        return result

    def _inner_policy_kwargs(self):
        return {
            "log_std_mapping": self.cfg.inner_log_std_mapping,
            "log_std_min": self.cfg.inner_log_std_min,
            "log_std_max": self.cfg.inner_log_std_max,
        }

    def _q_with(self, z, action, critic, *, reduction=None):
        return self.model.Q(
            z,
            action,
            qs=critic,
            reduction=(reduction or self.cfg.inner_q_target_reduction),
        )

    def _q_target_clip_fraction(self, target_q):
        if self.cfg.q_representation != "distributional":
            return target_q.new_zeros(())
        symlog_target = td_math.symlog(target_q.detach())
        return (
            (symlog_target <= float(self.cfg.q_vmin))
            | (symlog_target >= float(self.cfg.q_vmax))
        ).float().mean()

    def _shared_mixture_critic_step(self, batch, alpha):
        """One Q^mu update with a source-independent continuation mixture."""
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        generator = self.rng.generator("bootstrap")
        shape = (*batch["next_z"].shape[:-1], int(cfg.action_dim))
        primary_noise = torch.randn(
            shape,
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        explorer_noise = torch.randn(
            shape,
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        weight = float(cfg.inner_prior_rollout_weight)
        with torch.no_grad():
            primary_action, primary_info = self.model.pi(
                batch["next_z"],
                policy=state.actor,
                noise=primary_noise,
                **self._inner_policy_kwargs(),
            )
            explorer_action, explorer_info = self.model.pi(
                batch["next_z"],
                policy=state.explorer_actor,
                noise=explorer_noise,
                **self._inner_policy_kwargs(),
            )
            estimator = str(cfg.inner_mixture_target_estimator)
            if estimator == "stratified":
                primary_exact = batch_size * weight
                primary_count = int(round(primary_exact))
                if not math.isclose(primary_exact, primary_count, abs_tol=1e-9):
                    raise RuntimeError(
                        "inner_batch_size * inner_prior_rollout_weight must be "
                        "integral for stratified mixture targets."
                    )
                permutation = torch.randperm(
                    batch_size, device=self.device, generator=generator
                )
                choose_primary = torch.zeros(
                    batch_size, 1, dtype=torch.bool, device=self.device
                )
                choose_primary[permutation[:primary_count]] = True
                next_action = torch.where(
                    choose_primary, primary_action, explorer_action
                )
                pre_tanh_action = torch.where(
                    choose_primary,
                    primary_info["pre_tanh_action"],
                    explorer_info["pre_tanh_action"],
                )
                log_mu = self.model.mixture_log_prob(
                    pre_tanh_action,
                    primary_info,
                    explorer_info,
                    weight,
                )
                bootstrap = self._bootstrap_q(batch["next_z"], next_action)
                state.q_evaluations += batch_size
                if cfg.inner_sac_critic_target == "entropy_augmented":
                    bootstrap = bootstrap - alpha * log_mu
            elif estimator == "weighted":
                primary_log_mu = self.model.mixture_log_prob(
                    primary_info["pre_tanh_action"],
                    primary_info,
                    explorer_info,
                    weight,
                )
                explorer_log_mu = self.model.mixture_log_prob(
                    explorer_info["pre_tanh_action"],
                    primary_info,
                    explorer_info,
                    weight,
                )
                # One critic call makes the randomly selected Q pair common to
                # both mixture components instead of injecting component-wise
                # evaluator noise into the weighted expectation.
                both_value = self._bootstrap_q(
                    torch.cat((batch["next_z"], batch["next_z"]), dim=0),
                    torch.cat((primary_action, explorer_action), dim=0),
                )
                primary_value, explorer_value = both_value.split(batch_size, dim=0)
                state.q_evaluations += 2 * batch_size
                if cfg.inner_sac_critic_target == "entropy_augmented":
                    primary_value = primary_value - alpha * primary_log_mu
                    explorer_value = explorer_value - alpha * explorer_log_mu
                bootstrap = weight * primary_value + (1.0 - weight) * explorer_value
            else:
                raise ValueError(
                    f"Unknown inner mixture target estimator: {estimator!r}"
                )
            if getattr(cfg, "inner_finite_horizon", False):
                prior_value = self._compile_regions["prior_value"](
                    batch["next_z"], self._prior_noise(batch["next_z"])
                )
                bootstrap = torch.where(batch["horizon_end"].bool(), prior_value, bootstrap)
            target_q = self._sac_target(batch["reward"], batch["terminated"], bootstrap)

        state.policy_evaluations += 2 * batch_size
        predictions = self.model.q_predictions(
            batch["z"], batch["action"], qs=state.critic
        )
        critic_loss = self.model.critic_loss(predictions, target_q)
        values = self.model.q_backend.decode(predictions.detach())
        state.q_evaluations += batch_size
        state.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.critic_params, float(cfg.inner_critic_grad_clip_norm)
        )
        state.critic_optim.step()
        state.critic_steps += 1
        state.critic_lifetime_steps += 1
        metrics = {
            "critic_loss": critic_loss.detach(),
            "critic_grad_norm": torch.as_tensor(grad_norm).detach(),
            "q_mean": values.mean(),
            "q_abs_mean": values.abs().mean(),
            "q_target_mean": target_q.mean(),
            "q_target_clip_fraction": self._q_target_clip_fraction(target_q),
            "td_error_abs_mean": (values - target_q.unsqueeze(0)).abs().mean(),
        }
        metrics.update(self._source_td_metrics(batch, values, target_q))
        return metrics

    def _separate_critics_step(
        self,
        batch,
        *,
        update_primary,
        update_explorer,
    ):
        """Paired Q_P/Q_R updates from the same replay minibatch."""
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        generator = self.rng.generator("bootstrap")
        shape = (*batch["next_z"].shape[:-1], int(cfg.action_dim))
        policy_kwargs = {
            **self._inner_policy_kwargs(), **self.agent._inner_critic_entropy_kwargs(),
        }
        primary_noise = torch.randn(
            shape,
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        explorer_noise = torch.randn(
            shape,
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        with torch.no_grad():
            primary_action, primary_info = self.model.pi(
                batch["next_z"],
                policy=state.actor,
                noise=primary_noise,
                **policy_kwargs,
            )
            explorer_action, explorer_info = self.model.pi(
                batch["next_z"],
                policy=state.explorer_actor,
                noise=explorer_noise,
                **policy_kwargs,
            )
            primary_bootstrap = self._q_with(
                batch["next_z"], primary_action, state.critic_target
            )
            explorer_bootstrap = self._q_with(
                batch["next_z"], explorer_action, state.explorer_critic_target
            )
            if cfg.inner_sac_critic_target == "entropy_augmented":
                primary_bootstrap = (
                    primary_bootstrap + self.alpha.detach() * policy_entropy(
                        primary_info, cfg.inner_actor_entropy_mode
                    )
                )
                explorer_bootstrap = (
                    explorer_bootstrap
                    + self.explorer_alpha.detach() * policy_entropy(
                        explorer_info, cfg.inner_actor_entropy_mode
                    )
                )
            if getattr(cfg, "inner_finite_horizon", False):
                prior_value = self._compile_regions["prior_value"](
                    batch["next_z"], self._prior_noise(batch["next_z"])
                )
                boundary = batch["horizon_end"].bool()
                primary_bootstrap = torch.where(boundary, prior_value, primary_bootstrap)
                explorer_bootstrap = torch.where(boundary, prior_value, explorer_bootstrap)
            primary_target = self._sac_target(batch["reward"], batch["terminated"], primary_bootstrap)
            explorer_target = self._sac_target(batch["reward"], batch["terminated"], explorer_bootstrap)
        state.policy_evaluations += 2 * batch_size
        state.q_evaluations += 2 * batch_size
        metrics = {}

        # Build both disjoint online-critic graphs before mutating either
        # critic.  A single autograd traversal can then schedule the paired
        # branches together while the two optimizers retain fully independent
        # parameters and Adam state.  Keeping the forward order P then R also
        # preserves the private dropout/RNG contract of the former sequential
        # implementation.
        primary_update = None
        if update_primary:
            primary_predictions = self.model.q_predictions(
                batch["z"], batch["action"], qs=state.critic
            )
            primary_loss = self.model.critic_loss(
                primary_predictions, primary_target
            )
            primary_update = (
                primary_loss,
                self.model.q_backend.decode(primary_predictions.detach()),
            )

        explorer_update = None
        if update_explorer:
            explorer_predictions = self.model.q_predictions(
                batch["z"], batch["action"], qs=state.explorer_critic
            )
            explorer_loss = self.model.critic_loss(
                explorer_predictions, explorer_target
            )
            explorer_update = (
                explorer_loss,
                self.model.q_backend.decode(explorer_predictions.detach()),
            )

        # Clear both extant optimizers even in an asymmetric update slot so a
        # component whose dose is already exhausted never retains stale grads
        # from the preceding paired slot.
        if state.critic_optim is not None:
            state.critic_optim.zero_grad(set_to_none=True)
        if state.explorer_critic_optim is not None:
            state.explorer_critic_optim.zero_grad(set_to_none=True)
        losses = tuple(
            update[0]
            for update in (primary_update, explorer_update)
            if update is not None
        )
        if losses:
            torch.autograd.backward(losses)

        if primary_update is not None:
            primary_loss, primary_values = primary_update
            primary_grad_norm = torch.nn.utils.clip_grad_norm_(
                state.critic_params, float(cfg.inner_critic_grad_clip_norm)
            )
            state.critic_optim.step()
            state.critic_steps += 1
            state.critic_lifetime_steps += 1
            state.q_evaluations += batch_size
            metrics.update(
                critic_loss=primary_loss.detach(),
                critic_grad_norm=torch.as_tensor(primary_grad_norm).detach(),
                q_mean=primary_values.mean(),
                q_abs_mean=primary_values.abs().mean(),
                q_target_mean=primary_target.mean(),
                q_target_clip_fraction=self._q_target_clip_fraction(
                    primary_target
                ),
                td_error_abs_mean=(
                    primary_values - primary_target.unsqueeze(0)
                ).abs().mean(),
            )
            metrics.update(
                self._source_td_metrics(
                    batch, primary_values, primary_target
                )
            )
        if explorer_update is not None:
            explorer_loss, explorer_values = explorer_update
            explorer_grad_norm = torch.nn.utils.clip_grad_norm_(
                state.explorer_critic_params,
                float(cfg.inner_critic_grad_clip_norm),
            )
            state.explorer_critic_optim.step()
            state.explorer_critic_steps += 1
            state.explorer_critic_lifetime_steps += 1
            state.q_evaluations += batch_size
            metrics.update(
                explorer_critic_loss=explorer_loss.detach(),
                explorer_critic_grad_norm=torch.as_tensor(
                    explorer_grad_norm
                ).detach(),
                explorer_q_mean=explorer_values.mean(),
                explorer_q_abs_mean=explorer_values.abs().mean(),
                explorer_q_target_mean=explorer_target.mean(),
                explorer_q_target_clip_fraction=self._q_target_clip_fraction(
                    explorer_target
                ),
                explorer_critic_td_error_abs_mean=(
                    explorer_values - explorer_target.unsqueeze(0)
                ).abs().mean(),
            )
            metrics.update(
                self._source_td_metrics(
                    batch,
                    explorer_values,
                    explorer_target,
                    prefix="explorer_critic_",
                )
            )
        return metrics

    @staticmethod
    def _gaussian_kl(inner_info, outer_info):
        inner_log_std = inner_info["log_std"]
        outer_log_std = outer_info["log_std"]
        mean_delta = inner_info["pre_tanh_mean"] - outer_info["pre_tanh_mean"]
        ratio = (
            inner_log_std.mul(2).exp() + mean_delta.square()
        ) / outer_log_std.mul(2).exp().clamp_min(1e-12)
        return (outer_log_std - inner_log_std + 0.5 * ratio - 0.5).sum(
            dim=-1, keepdim=True
        )

    @staticmethod
    def _tanh_saturation_metrics(pre_tanh_action, action, *, prefix):
        (
            pre_tanh_abs_mean,
            pre_tanh_abs_max,
            pre_tanh_abs_ge_7p6_fraction,
            action_exact_saturation_fraction,
        ) = td_math.tanh_saturation_statistics(pre_tanh_action, action)
        return {
            f"{prefix}pre_tanh_abs_mean": pre_tanh_abs_mean,
            f"{prefix}pre_tanh_abs_max": pre_tanh_abs_max,
            f"{prefix}pre_tanh_abs_ge_7p6_fraction": (
                pre_tanh_abs_ge_7p6_fraction
            ),
            f"{prefix}action_exact_saturation_fraction": (
                action_exact_saturation_fraction
            ),
        }

    def _sac_actor_kernel(
        self,
        z,
        alpha,
        policy_noise,
        pair_indices,
        update_actor,
        *,
        q_scale=None,
        remaining_horizon=None,
    ):
        """Pure SAC policy/loss region; optimizer mutation stays eager."""
        state, cfg = self.state, self.cfg
        if not self._inner_entropy_enabled:
            alpha = alpha.new_zeros(())
        scaled_entropy_enabled = self._scaled_actor_entropy_enabled
        action, info = self.model.pi(
            z,
            policy=state.actor,
            noise=policy_noise,
            log_std_mapping=cfg.inner_log_std_mapping,
            log_std_min=cfg.inner_log_std_min,
            log_std_max=cfg.inner_log_std_max,
            **({"include_scaled_entropy": True} if scaled_entropy_enabled else {}),
            **self._horizon_kwargs(remaining_horizon),
        )
        # Keep the feature-off tuple contract unchanged. The optional statistic
        # remains connected for the actor objective and is detached only by the
        # temperature update; it comes from this same policy sample.
        entropy_payload = (info["scaled_entropy"],) if scaled_entropy_enabled else ()
        # Surface the exact sample and distribution already used by the compiled
        # actor update. Eager diagnostics need no extra forward or RNG draws.
        # Keep a two-item payload; lightweight policy stubs without sample
        # information retain the historical 8-tuple seam.
        actor_sample = (
            ({name: info[name].detach() for name in (
                "pre_tanh_action", "mean", "log_std", "log_prob"
            ) if name in info}, action.detach())
            if "pre_tanh_action" in info
            else ()
        )
        zero = info["log_prob"].new_zeros(())
        if not update_actor:
            return (
                info["log_prob"],
                info["entropy"],
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                *entropy_payload,
                *actor_sample,
            )

        # Reuse one decoded all-head evaluation for both the configured actor
        # objective and diagnostics. This keeps dropout and pair-sampling RNG
        # identical to the pre-diagnostic actor update.
        q_pi_all = self.model.Q(
            z,
            action,
            qs=state.critic,
            detach=True,
            reduction="all",
            **({"weights": state.value_composition} if self._split_values else {}),
            **self._horizon_kwargs(remaining_horizon),
        )
        q_pi = self.model.q_backend.reduce(
            q_pi_all,
            cfg.inner_q_actor_reduction,
            pair_indices=pair_indices,
            trusted_pair_indices=pair_indices is not None,
        )
        q_pi_all_detached = q_pi_all.detach()
        q_pi_mean_all = self.model.q_backend.reduce(
            q_pi_all_detached,
            "mean_all",
        )
        q_pi_min_all = self.model.q_backend.reduce(
            q_pi_all_detached,
            "min_all",
        )
        # Match TD-MPC2's Q-only normalization. Entropy and the optional
        # outer-policy KL retain their configured coefficients.
        scale_payload = ()
        if q_scale is not None:
            with torch.no_grad():
                levels = getattr(self, "_graph_scale_levels", None)
                if levels is None:
                    levels = q_pi.new_tensor([5.0, 95.0])
                robust_range = percentile_range(q_pi.detach(), levels)
            if actor_sample:
                actor_sample[0]["q_percentile_range"] = robust_range
        if q_scale is not None and not self._split_values and (
            getattr(cfg, "inner_actor_loss_scale_update", "per_action") == "per_update"
        ):
            # Propose the update from this sample without mutating the input.
            # CompileRegion may retry eagerly after a lazy backend failure; the
            # caller commits only a successful proposal, exactly once.
            with torch.no_grad():
                proposed_scale = q_scale.detach().lerp(
                    robust_range, float(self._critic_owner.cfg.sac_actor_loss_scale_tau)
                )
            actor_divisor = proposed_scale.reshape(())
            scale_payload = (proposed_scale,)
        else:
            actor_divisor = None if q_scale is None else q_scale.detach().reshape(())
        actor_q = q_pi if actor_divisor is None else q_pi / actor_divisor
        if not self._inner_entropy_enabled:
            actor_loss_values = -actor_q
        else:
            actor_loss_values = (
                -actor_q - alpha * info["scaled_entropy"]
                if scaled_entropy_enabled
                else alpha * info["log_prob"] - actor_q
            )
        kl = torch.zeros_like(actor_loss_values)
        if float(cfg.inner_outer_policy_kl_coef) > 0.0:
            with torch.no_grad():
                _, outer_info = self.model.pi(
                    z,
                    policy=state.actor_anchor,
                    deterministic=True,
                    **self._actor_options,
                )
            kl = self._gaussian_kl(info, outer_info)
            actor_loss_values = actor_loss_values + float(
                cfg.inner_outer_policy_kl_coef
            ) * kl
        return (
            info["log_prob"],
            info["entropy"],
            actor_loss_values.mean(),
            q_pi.mean(),
            kl.mean(),
            q_pi_mean_all.mean(),
            q_pi_min_all.mean(),
            (q_pi_mean_all - q_pi_min_all).mean(),
            *entropy_payload,
            *actor_sample,
            *scale_payload,
        )

    def _scaled_sac_actor_kernel(
        self,
        z,
        alpha,
        actor_loss_scale,
        policy_noise,
        pair_indices,
        update_actor,
        *,
        remaining_horizon=None,
    ):
        """SAC policy region with an explicit action-local Q scale."""
        return self._sac_actor_kernel(
            z,
            alpha,
            policy_noise,
            pair_indices,
            update_actor,
            q_scale=actor_loss_scale,
            **self._horizon_kwargs(remaining_horizon),
        )

    def _sac_policy_step(
        self,
        batch,
        *,
        update_temperature,
        update_actor,
        alpha,
        actor_loss_scale=None,
    ):
        state, cfg = self.state, self.cfg
        update_temperature = update_temperature and self._inner_entropy_enabled
        if not self._inner_entropy_enabled:
            alpha = alpha.new_zeros(())
        scale_enabled = self._sac_actor_loss_scale_enabled
        if scale_enabled and actor_loss_scale is None:
            scale_scope = (
                "action-local"
                if getattr(cfg, "inner_actor_loss_scale_update", "per_action") == "per_update"
                else "action-frozen"
            )
            raise RuntimeError(
                f"Scaled inner SAC actor update requires an {scale_scope} actor_loss_scale tensor."
            )
        if not scale_enabled and actor_loss_scale is not None:
            raise RuntimeError(
                "Inner SAC actor_loss_scale was supplied while "
                "sac_actor_loss_scale_mode='none'."
            )
        batch_size = int(batch["z"].shape[0])
        with self.rng.fork("gradient_policy") as generator:
            policy_noise = torch.randn(
                (*batch["z"].shape[:-1], int(cfg.action_dim)),
                device=self.device,
                dtype=batch["z"].dtype,
                generator=generator,
            )
            # SAC pair selection remains inside Q on the forked default RNG so
            # it follows policy/critic dropout in the legacy order.
            pair_indices = None
            if not scale_enabled:
                actor_outputs = self._compile_regions["actor"](
                    batch["z"],
                    alpha,
                    policy_noise,
                    pair_indices,
                    update_actor,
                    **self._horizon_kwargs(batch.get("remaining_horizon")),
                )
            else:
                actor_outputs = self._compile_regions["actor"](
                    batch["z"],
                    alpha,
                    actor_loss_scale,
                    policy_noise,
                    pair_indices,
                    update_actor,
                    **self._horizon_kwargs(batch.get("remaining_horizon")),
                )
            update_scale = (
                scale_enabled
                and not self._split_values
                and update_actor
                and getattr(cfg, "inner_actor_loss_scale_update", "per_action") == "per_update"
            )
            if update_scale:
                proposed_scale = actor_outputs[-1]
                actor_outputs = actor_outputs[:-1]
            (
                log_prob,
                entropy,
                actor_loss,
                q_mean,
                kl_mean,
                q_mean_all,
                q_min_all,
                q_mean_all_minus_min_all,
            ) = actor_outputs[:8]
            if self._scaled_actor_entropy_enabled:
                selected_entropy = actor_outputs[8]
                actor_sample = actor_outputs[9:]
            else:
                selected_entropy = entropy
                actor_sample = actor_outputs[8:]
            if len(actor_sample) not in {0, 2}:
                raise RuntimeError(
                    "Inner SAC actor kernel returned an invalid diagnostic "
                    "sample payload."
                )
            if update_scale:
                with torch.no_grad():
                    actor_loss_scale.copy_(proposed_scale)
            state.policy_evaluations += batch_size

            metrics = {}
            if self._split_values:
                metrics.update(
                    actor_alpha_used=alpha.detach().reshape(()),
                    actor_effective_entropy_coefficient=(
                        alpha.detach() if actor_loss_scale is None
                        else alpha.detach() * actor_loss_scale.detach().reshape(())
                    ).reshape(()),
                    actor_value_composition_coefficient=state.value_composition[1].detach(),
                )
            if self._scaled_actor_entropy_enabled:
                metrics.update(
                    actor_scaled_entropy=selected_entropy.detach().mean(),
                    actor_entropy_bonus=(
                        alpha.detach() * selected_entropy.detach()
                    ).mean(),
                )
            if update_actor:
                state.q_evaluations += batch_size
                if float(cfg.inner_outer_policy_kl_coef) > 0.0:
                    state.policy_evaluations += batch_size

                state.actor_optim.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                    state.actor_params, float(cfg.inner_actor_grad_clip_norm)
                )
                state.actor_optim.step()
                state.actor_steps += 1
                state.actor_lifetime_steps += 1
                metrics.update(
                    actor_loss=actor_loss.detach(),
                    actor_grad_norm=torch.as_tensor(actor_grad_norm).detach(),
                    actor_q_mean=q_mean.detach(),
                    actor_q_mean_all=q_mean_all.detach(),
                    actor_q_min_all=q_min_all.detach(),
                    actor_q_mean_all_minus_min_all=(
                        q_mean_all_minus_min_all.detach()
                    ),
                    actor_entropy=entropy.detach().mean(),
                )
                # Snapshot the divisor actually used by this update: the local
                # EMA mutates again in later updates retained in this history.
                scale_used = (
                    alpha.new_ones(()) if actor_loss_scale is None
                    else actor_loss_scale.detach().clone().reshape(())
                )
                metrics["actor_q_scale_used"] = scale_used
                metrics.update(entropy_coefficient_diagnostics(
                    alpha, scale_used, cfg.inner_actor_entropy_mode,
                    int(cfg.action_dim),
                ))
                if actor_sample:
                    metrics.update(policy_sample_diagnostics(
                        actor_sample[1], actor_sample[0],
                    ))
                if actor_sample and "q_percentile_range" in actor_sample[0]:
                    metrics["actor_q_percentile_range"] = actor_sample[0]["q_percentile_range"].reshape(())
                    metrics["actor_q_percentile_range_over_scale"] = (
                        metrics["actor_q_percentile_range"] / scale_used
                    )
                if self._collect_diagnostics and actor_sample:
                    metrics.update(
                        self._tanh_saturation_metrics(
                            actor_sample[0]["pre_tanh_action"],
                            actor_sample[1],
                            prefix="actor_",
                        )
                    )
                if float(cfg.inner_outer_policy_kl_coef) > 0.0:
                    # This is the update-time regularizer statistic. When the
                    # regularizer is disabled, omit it instead of publishing a
                    # zero that could be mistaken for an evaluated KL.
                    metrics["outer_policy_kl"] = kl_mean.detach()
            if update_temperature:
                target_entropy = self._resolved_inner_target_entropy()
                repeats = int(getattr(cfg, "inner_temperature_updates_per_actor", 1))
                # Keep the original sample and loss reduction order. No new
                # actor forward, replay draw, or RNG draw occurs in this loop.
                # The next actor update observes the newly adapted alpha.
                residual = (
                    (selected_entropy - target_entropy).detach()
                    if self._scaled_actor_entropy_enabled
                    else -(log_prob + target_entropy).detach()
                )
                temperature_losses = []
                for _ in range(repeats):
                    if self._scaled_actor_entropy_enabled:
                        temperature_loss = (
                            state.log_alpha * residual
                        ).mean()
                    else:
                        temperature_loss = -(
                            state.log_alpha * (-residual)
                        ).mean()
                    state.temperature_optim.zero_grad(set_to_none=True)
                    temperature_loss.backward()
                    temperature_grad_norm = torch.nn.utils.clip_grad_norm_(
                        [state.log_alpha], self._temperature_grad_clip_maximum
                    )
                    state.temperature_optim.step()
                    with torch.no_grad():
                        state.log_alpha.clamp_(min=_INNER_LOG_ALPHA_FLOOR)
                    state.temperature_steps += 1
                    state.temperature_lifetime_steps += 1
                    temperature_losses.append(temperature_loss.detach())
                metrics.update(
                    temperature_loss=torch.stack(temperature_losses).mean(),
                    temperature_grad_norm=torch.as_tensor(
                        temperature_grad_norm
                    ).detach(),
                    temperature_entropy_residual=residual.mean(),
                    temperature_updates=float(repeats),
                )
            return metrics

    def _shared_mixture_policy_step(
        self,
        batch,
        *,
        update_actor,
        update_temperature,
        actor_loss_scale=None,
    ):
        """Joint exact-mixture actor/temperature update.

        Both component optimizers step from the same backward pass.  The
        cross-density terms in log(mu) intentionally connect P and R; critic
        parameters are detached while action gradients remain live.
        """
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        weight = float(cfg.inner_prior_rollout_weight)
        with self.rng.fork("gradient_policy") as generator:
            shape = (*batch["z"].shape[:-1], int(cfg.action_dim))
            primary_noise = torch.randn(
                shape,
                device=self.device,
                dtype=batch["z"].dtype,
                generator=generator,
            )
            explorer_noise = torch.randn(
                shape,
                device=self.device,
                dtype=batch["z"].dtype,
                generator=generator,
            )
            primary_action, primary_info = self.model.pi(
                batch["z"],
                policy=state.actor,
                noise=primary_noise,
                **self._inner_policy_kwargs(),
            )
            explorer_action, explorer_info = self.model.pi(
                batch["z"],
                policy=state.explorer_actor,
                noise=explorer_noise,
                **self._inner_policy_kwargs(),
            )
            primary_log_mu = self.model.mixture_log_prob(
                primary_info["pre_tanh_action"],
                primary_info,
                explorer_info,
                weight,
            )
            explorer_log_mu = self.model.mixture_log_prob(
                explorer_info["pre_tanh_action"],
                primary_info,
                explorer_info,
                weight,
            )
            state.policy_evaluations += 2 * batch_size
            metrics = {}
            if update_actor:
                both_q_all = self.model.Q(
                    torch.cat((batch["z"], batch["z"]), dim=0),
                    torch.cat((primary_action, explorer_action), dim=0),
                    qs=state.critic,
                    detach=True,
                    reduction="all",
                )
                both_q = self.model.q_backend.reduce(
                    both_q_all, cfg.inner_q_actor_reduction
                )
                primary_q, explorer_q = both_q.split(batch_size, dim=0)
                alpha = self.alpha.detach()
                actor_q = (
                    both_q if actor_loss_scale is None
                    else both_q / actor_loss_scale.detach().reshape(())
                )
                primary_actor_q, explorer_actor_q = actor_q.split(batch_size, dim=0)
                primary_objective = alpha * primary_log_mu - primary_actor_q
                explorer_objective = alpha * explorer_log_mu - explorer_actor_q
                actor_loss = (
                    weight * primary_objective.mean()
                    + (1.0 - weight) * explorer_objective.mean()
                )
                state.actor_optim.zero_grad(set_to_none=True)
                state.explorer_actor_optim.zero_grad(set_to_none=True)
                actor_loss.backward()
                primary_grad_norm = torch.nn.utils.clip_grad_norm_(
                    state.actor_params, float(cfg.inner_actor_grad_clip_norm)
                )
                explorer_grad_norm = torch.nn.utils.clip_grad_norm_(
                    state.explorer_actor_params,
                    float(cfg.inner_actor_grad_clip_norm),
                )
                state.actor_optim.step()
                state.explorer_actor_optim.step()
                state.actor_steps += 1
                state.actor_lifetime_steps += 1
                state.explorer_actor_steps += 1
                state.explorer_actor_lifetime_steps += 1
                state.q_evaluations += 2 * batch_size
                metrics.update(
                    actor_loss=actor_loss.detach(),
                    actor_grad_norm=torch.as_tensor(primary_grad_norm).detach(),
                    explorer_actor_grad_norm=torch.as_tensor(
                        explorer_grad_norm
                    ).detach(),
                    actor_q_mean=primary_q.detach().mean(),
                    explorer_actor_q_mean=explorer_q.detach().mean(),
                    mixture_log_prob=(
                        weight * primary_log_mu.detach().mean()
                        + (1.0 - weight) * explorer_log_mu.detach().mean()
                    ),
                    actor_entropy=-primary_log_mu.detach().mean(),
                    explorer_actor_entropy=-explorer_log_mu.detach().mean(),
                )
                if self._collect_diagnostics:
                    if "pre_tanh_action" in primary_info:
                        metrics.update(
                            self._tanh_saturation_metrics(
                                primary_info["pre_tanh_action"],
                                primary_action,
                                prefix="actor_",
                            )
                        )
                    if "pre_tanh_action" in explorer_info:
                        metrics.update(
                            self._tanh_saturation_metrics(
                                explorer_info["pre_tanh_action"],
                                explorer_action,
                                prefix="explorer_actor_",
                            )
                        )
            if update_temperature:
                expected_log_mu = (
                    weight * primary_log_mu
                    + (1.0 - weight) * explorer_log_mu
                )
                temperature_loss = -(
                    state.log_alpha
                    * (
                        expected_log_mu
                        + self._resolved_inner_target_entropy()
                    ).detach()
                ).mean()
                state.temperature_optim.zero_grad(set_to_none=True)
                temperature_loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [state.log_alpha], self._temperature_grad_clip_maximum
                )
                state.temperature_optim.step()
                with torch.no_grad():
                    state.log_alpha.clamp_(min=_INNER_LOG_ALPHA_FLOOR)
                state.temperature_steps += 1
                state.temperature_lifetime_steps += 1
                metrics.update(
                    temperature_loss=temperature_loss.detach(),
                    temperature_grad_norm=torch.as_tensor(grad_norm).detach(),
                )
            return metrics

    def _separate_policy_step(
        self,
        batch,
        *,
        update_primary_actor,
        update_explorer_actor,
        update_primary_temperature,
        update_explorer_temperature,
        actor_loss_scale=None,
    ):
        """Disjoint P/R actor and alpha updates on a paired minibatch."""
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        scaled_entropy_enabled = self._scaled_actor_entropy_enabled
        actor_policy_kwargs = self._inner_policy_kwargs()
        if scaled_entropy_enabled:
            actor_policy_kwargs["include_scaled_entropy"] = True
        with self.rng.fork("gradient_policy") as generator:
            shape = (*batch["z"].shape[:-1], int(cfg.action_dim))
            primary_noise = torch.randn(
                shape,
                device=self.device,
                dtype=batch["z"].dtype,
                generator=generator,
            )
            explorer_noise = torch.randn(
                shape,
                device=self.device,
                dtype=batch["z"].dtype,
                generator=generator,
            )
            primary_action, primary_info = self.model.pi(
                batch["z"],
                policy=state.actor,
                noise=primary_noise,
                **actor_policy_kwargs,
            )
            explorer_action, explorer_info = self.model.pi(
                batch["z"],
                policy=state.explorer_actor,
                noise=explorer_noise,
                **actor_policy_kwargs,
            )
            state.policy_evaluations += 2 * batch_size
            metrics = {}
            if scaled_entropy_enabled:
                for prefix, info, alpha in (
                    ("", primary_info, self.alpha),
                    ("explorer_", explorer_info, self.explorer_alpha),
                ):
                    metrics[f"{prefix}actor_scaled_entropy"] = (
                        info["scaled_entropy"].detach().mean()
                    )
                    metrics[f"{prefix}actor_entropy_bonus"] = (
                        alpha.detach() * info["scaled_entropy"].detach()
                    ).mean()

            def actor_update(
                *,
                enabled,
                action,
                info,
                critic,
                alpha,
                optimizer,
                params,
                explorer,
            ):
                if not enabled:
                    return
                q_all = self.model.Q(
                    batch["z"],
                    action,
                    qs=critic,
                    detach=True,
                    reduction="all",
                )
                q_value = self.model.q_backend.reduce(
                    q_all, cfg.inner_q_actor_reduction
                )
                actor_q = (
                    q_value if actor_loss_scale is None
                    else q_value / actor_loss_scale.detach().reshape(())
                )
                loss = (
                    -actor_q - alpha.detach() * info["scaled_entropy"]
                    if scaled_entropy_enabled
                    else alpha.detach() * info["log_prob"] - actor_q
                ).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    params, float(cfg.inner_actor_grad_clip_norm)
                )
                optimizer.step()
                state.q_evaluations += batch_size
                prefix = "explorer_" if explorer else ""
                metrics.update(
                    {
                        f"{prefix}actor_loss": loss.detach(),
                        f"{prefix}actor_grad_norm": torch.as_tensor(
                            grad_norm
                        ).detach(),
                        f"{prefix}actor_q_mean": q_value.detach().mean(),
                        f"{prefix}actor_entropy": info["entropy"].detach().mean(),
                    }
                )
                scale_used = (
                    alpha.new_ones(()) if actor_loss_scale is None
                    else actor_loss_scale.detach().clone().reshape(())
                )
                metrics[f"{prefix}actor_q_scale_used"] = scale_used
                metrics.update(policy_sample_diagnostics(
                    action, info, prefix=f"{prefix}actor_",
                ))
                metrics.update(entropy_coefficient_diagnostics(
                    alpha, scale_used, cfg.inner_actor_entropy_mode,
                    int(cfg.action_dim), prefix=f"{prefix}actor_",
                ))
                if self._collect_diagnostics and "pre_tanh_action" in info:
                    metrics.update(
                        self._tanh_saturation_metrics(
                            info["pre_tanh_action"],
                            action,
                            prefix=f"{prefix}actor_",
                        )
                    )
                if explorer:
                    state.explorer_actor_steps += 1
                    state.explorer_actor_lifetime_steps += 1
                else:
                    state.actor_steps += 1
                    state.actor_lifetime_steps += 1

            actor_update(
                enabled=update_primary_actor,
                action=primary_action,
                info=primary_info,
                critic=state.critic,
                alpha=self.alpha,
                optimizer=state.actor_optim,
                params=state.actor_params,
                explorer=False,
            )
            actor_update(
                enabled=update_explorer_actor,
                action=explorer_action,
                info=explorer_info,
                critic=state.explorer_critic,
                alpha=self.explorer_alpha,
                optimizer=state.explorer_actor_optim,
                params=state.explorer_actor_params,
                explorer=True,
            )

            def temperature_update(*, enabled, info, parameter, optimizer, explorer):
                if not enabled:
                    return
                if scaled_entropy_enabled:
                    loss = (
                        parameter
                        * (
                            info["scaled_entropy"]
                            - self._resolved_inner_target_entropy()
                        ).detach()
                    ).mean()
                else:
                    loss = -(
                        parameter
                        * (
                            info["log_prob"]
                            + self._resolved_inner_target_entropy()
                        ).detach()
                    ).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [parameter], self._temperature_grad_clip_maximum
                )
                optimizer.step()
                with torch.no_grad():
                    parameter.clamp_(min=_INNER_LOG_ALPHA_FLOOR)
                prefix = "explorer_" if explorer else ""
                metrics[f"{prefix}temperature_loss"] = loss.detach()
                metrics[f"{prefix}temperature_grad_norm"] = torch.as_tensor(
                    grad_norm
                ).detach()
                if explorer:
                    state.explorer_temperature_steps += 1
                    state.explorer_temperature_lifetime_steps += 1
                else:
                    state.temperature_steps += 1
                    state.temperature_lifetime_steps += 1

            temperature_update(
                enabled=update_primary_temperature,
                info=primary_info,
                parameter=state.log_alpha,
                optimizer=state.temperature_optim,
                explorer=False,
            )
            temperature_update(
                enabled=update_explorer_temperature,
                info=explorer_info,
                parameter=state.explorer_log_alpha,
                optimizer=state.explorer_temperature_optim,
                explorer=True,
            )
            return metrics

    @torch.no_grad()
    def _calibrate_tdambi_scale(self):
        """Calibrate once from first collection; do not consume optimizer RNG."""
        state, cfg = self.state, self.cfg
        if state.tdambi_scale_initialized:
            return
        started = self._timer_start()
        with self.rng.fork("tdambi_calibration") as generator:
            batch = state.replay.sample(
                cfg.inner_batch_size,
                replacement=cfg.inner_replay_sampling == "with_replacement",
                generator=generator,
                include_ids=False,
            )
            modes = tuple(
                (module, module.training)
                for root in (self._actor_base, self._critic_base)
                for module in root.modules()
            )
            try:
                self._actor_base.eval()
                self._critic_base.eval()
                action = self.model.pi_action(batch["z"], generator=generator)
                all_values = self.model.q_values(batch["z"], action)
                pair = torch.randperm(cfg.num_q, device=self.device, generator=generator)[:2]
                values = self.model.q_backend.reduce(
                    all_values, "mean_pair", pair_indices=pair, trusted_pair_indices=True,
                )
                percentiles = values.new_tensor([5.0, 95.0])
                state.tdambi_scale.copy_(percentile_range(values, percentiles))
            finally:
                for module, mode in modes:
                    module.training = mode
        count = int(batch["z"].shape[0])
        state.tdambi_calibration_samples = count
        state.policy_evaluations += count
        state.q_evaluations += count
        state.tdambi_scale_initialized = True
        state.tdambi_scale_initial = state.tdambi_scale.detach().clone()
        self._timer_stop("inner_tdambi_calibration_seconds", started)
        if self._active_trace is not None:
            self._active_trace.record(
                "calibration", state,
                {"tdambi_calibration_scale": state.tdambi_scale.detach().clone(),
                 "tdambi_calibration_samples": count},
                measurement="before_first_optimizer_update",
            )

    def _tdambi_critic_step(self, batch):
        """Native reward-only distributional critic update on detached replay."""
        state, cfg = self.state, self.cfg
        z, action = batch["z"].detach(), batch["action"].detach()
        with torch.no_grad():
            next_action = self.model.pi_action(
                batch["next_z"], policy=state.actor,
                generator=self.rng.generator("bootstrap"),
            )
            target_values = self.model.q_values(
                batch["next_z"], next_action, qs=state.critic_target,
            )
            pair = torch.randperm(cfg.num_q, device=self.device)[:2]
            next_q = self.model.q_backend.reduce(
                target_values, "min_pair", pair_indices=pair, trusted_pair_indices=True,
            )
            # Imagined cutoff is not terminal: replay's terminated flag stays
            # zero for this continuing-task controller, including final depth.
            target_q = batch["reward"] + float(self.agent.discount) * (
                1.0 - batch["terminated"]
            ) * next_q
        predictions = self.model.q_predictions(z, action, qs=state.critic)
        # Preserve the native head-by-head soft CE calculation and averaging.
        value_loss = torch.stack([
            td_math.soft_ce(head, target_q, cfg).mean()
            for head in predictions.unbind(0)
        ]).mean()
        critic_loss = float(cfg.tdambi_value_coef) * value_loss
        values = td_math.two_hot_inv(predictions.detach(), cfg)
        state.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.critic_params, float(cfg.inner_critic_grad_clip_norm),
        )
        state.critic_optim.step()
        state.critic_optim.zero_grad(set_to_none=True)
        state.critic_steps += 1
        state.critic_lifetime_steps += 1
        count = int(z.shape[0])
        state.policy_evaluations += count
        state.q_evaluations += 2 * count
        return {
            "critic_loss": critic_loss.detach(),
            "critic_value_loss": value_loss.detach(),
            "critic_grad_norm": grad_norm.detach(),
            "q_mean": values.mean(), "q_abs_mean": values.abs().mean(),
            "q_target_mean": target_q.mean(),
            "q_target_clip_fraction": self._q_target_clip_fraction(target_q),
            "td_error_abs_mean": (values - target_q.unsqueeze(0)).abs().mean(),
        }

    def _tdambi_actor_step(self, batch):
        """Native fixed-entropy actor update after its same-batch critic step."""
        state, cfg = self.state, self.cfg
        z = batch["z"].detach()
        action, info = self.model.pi_tdmpc2(
            z, policy=state.actor, generator=self.rng.generator("gradient_policy"),
        )
        values = self.model.q_values(z, action, qs=state.critic, detach=True)
        pair = torch.randperm(cfg.num_q, device=self.device)[:2]
        q = self.model.q_backend.reduce(
            values, "mean_pair", pair_indices=pair, trusted_pair_indices=True,
        )
        before = state.tdambi_scale.detach().clone()
        with torch.no_grad():
            robust_range = percentile_range(q.detach(), q.new_tensor([5.0, 95.0]))
            state.tdambi_scale.lerp_(robust_range, float(cfg.tdambi_scale_tau))
        scaled_q = q / state.tdambi_scale
        entropy_contribution = float(cfg.tdambi_entropy_coef) * info["scaled_entropy"]
        actor_loss = -(scaled_q + entropy_contribution).mean()
        state.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.actor_params, float(cfg.inner_actor_grad_clip_norm),
        )
        state.actor_optim.step()
        state.actor_optim.zero_grad(set_to_none=True)
        state.actor_steps += 1
        state.actor_lifetime_steps += 1
        count = int(z.shape[0])
        state.policy_evaluations += count
        state.q_evaluations += count
        all_q = values.detach()
        mean_q, min_q = all_q.mean(0), all_q.min(0).values
        metrics = {
            "actor_loss": actor_loss.detach(), "actor_grad_norm": grad_norm.detach(),
            "actor_q_mean": q.detach().mean(),
            "actor_q_scaled_mean": scaled_q.detach().mean(),
            "actor_q_mean_all": mean_q.mean(), "actor_q_min_all": min_q.mean(),
            "actor_q_mean_all_minus_min_all": (mean_q - min_q).mean(),
            "actor_native_entropy": info["entropy"].detach().mean(),
            "actor_native_scaled_entropy": info["scaled_entropy"].detach().mean(),
            "actor_native_entropy_contribution": entropy_contribution.detach().mean(),
            "actor_q_scale_before": before.reshape(()),
            "actor_q_scale_after": state.tdambi_scale.detach().clone().reshape(()),
            "actor_q_percentile_range": robust_range.reshape(()),
        }
        metrics.update(self._tanh_saturation_metrics(
            info["pre_tanh_action"].detach(), action.detach(), prefix="actor",
        ))
        metrics.update(policy_sample_diagnostics(action, info))
        metrics["actor_q_scale_used"] = state.tdambi_scale.detach().clone().reshape(())
        metrics["actor_q_percentile_range_over_scale"] = (
            metrics["actor_q_percentile_range"] / metrics["actor_q_scale_used"]
        )
        metrics.update(entropy_coefficient_diagnostics(
            action.new_tensor(float(cfg.tdambi_entropy_coef)),
            metrics["actor_q_scale_used"], "tdmpc2_scaled", int(cfg.action_dim),
        ))
        return metrics

    def _td3_critic_kernel(
        self,
        z,
        action,
        reward,
        next_z,
        terminated,
        alpha,
        policy_noise,
        pair_indices,
    ):
        """Pure TD3 critic loss region; ``alpha`` only normalizes the API."""
        del alpha
        state, cfg = self.state, self.cfg
        with torch.no_grad():
            next_action, _ = self.model.pi(
                next_z, policy=state.actor_target, deterministic=True
            )
            noise = policy_noise * float(cfg.inner_td3_target_noise_std)
            noise = noise.clamp(
                -float(cfg.inner_td3_target_noise_clip),
                float(cfg.inner_td3_target_noise_clip),
            )
            next_action = (next_action + noise).clamp(-1.0, 1.0)
            if pair_indices is None:
                next_q = self._bootstrap_q(next_z, next_action)
            else:
                next_q = self._bootstrap_q(
                    next_z,
                    next_action,
                    pair_indices=pair_indices,
                    trusted_pair_indices=True,
                )
            target_q = reward + float(self.agent.discount) * (
                1.0 - terminated
            ) * next_q

        predictions = self.model.q_predictions(z, action, qs=state.critic)
        critic_loss = self.model.critic_loss(predictions, target_q)
        values = self.model.q_backend.decode(predictions.detach())
        clip_fraction = values.new_zeros(())
        if cfg.q_representation == "distributional":
            symlog_target = td_math.symlog(target_q.detach())
            clip_fraction = (
                (symlog_target <= float(cfg.q_vmin))
                | (symlog_target >= float(cfg.q_vmax))
            ).float().mean()
        return critic_loss, values, target_q, clip_fraction

    def _td3_critic_step(self, batch):
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        generator = self.rng.generator("bootstrap")
        policy_noise = torch.randn(
            (*batch["next_z"].shape[:-1], int(cfg.action_dim)),
            device=self.device,
            dtype=batch["next_z"].dtype,
            generator=generator,
        )
        # Legacy TD3 critic pairs are selected inside Q from the forked default
        # RNG. Target noise alone advances the explicit bootstrap generator.
        pair_indices = None
        critic_loss, values, target_q, clip_fraction = self._compile_regions[
            "critic"
        ](
            batch["z"],
            batch["action"],
            batch["reward"],
            batch["next_z"],
            batch["terminated"],
            self.alpha.detach(),
            policy_noise,
            pair_indices,
        )
        state.policy_evaluations += batch_size
        state.q_evaluations += batch_size

        state.q_evaluations += batch_size
        state.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.critic_params, float(cfg.inner_critic_grad_clip_norm)
        )
        state.critic_optim.step()
        state.critic_steps += 1
        state.critic_lifetime_steps += 1
        return {
            "critic_loss": critic_loss.detach(),
            "critic_grad_norm": torch.as_tensor(grad_norm).detach(),
            "q_mean": values.mean(),
            "q_abs_mean": values.abs().mean(),
            "q_target_mean": target_q.mean(),
            "q_target_clip_fraction": clip_fraction.detach(),
            "td_error_abs_mean": (values - target_q.unsqueeze(0)).abs().mean(),
        }

    def _td3_actor_kernel(self, z, pair_indices):
        """Pure TD3 actor loss region; the optimizer step stays eager."""
        state, cfg = self.state, self.cfg
        action, _ = self.model.pi(z, policy=state.actor, deterministic=True)
        q_pi_all = self.model.Q(
            z,
            action,
            qs=state.critic,
            detach=True,
            reduction="all",
        )
        q_pi = self.model.q_backend.reduce(
            q_pi_all,
            cfg.inner_q_actor_reduction,
            pair_indices=pair_indices,
            trusted_pair_indices=pair_indices is not None,
        )
        q_pi_all_detached = q_pi_all.detach()
        q_pi_mean_all = self.model.q_backend.reduce(
            q_pi_all_detached,
            "mean_all",
        )
        q_pi_min_all = self.model.q_backend.reduce(
            q_pi_all_detached,
            "min_all",
        )
        anchor_l2 = torch.zeros_like(q_pi)
        if float(cfg.inner_outer_action_l2_coef) > 0.0:
            with torch.no_grad():
                outer_action, _ = self.model.pi(
                    z, policy=state.actor_anchor, deterministic=True
                )
            anchor_l2 = (action - outer_action).square().sum(dim=-1, keepdim=True)
        actor_loss = (
            -q_pi + float(cfg.inner_outer_action_l2_coef) * anchor_l2
        ).mean()
        return (
            actor_loss,
            q_pi.mean(),
            anchor_l2.mean(),
            q_pi_mean_all.mean(),
            q_pi_min_all.mean(),
            (q_pi_mean_all - q_pi_min_all).mean(),
        )

    def _td3_actor_step(self, batch):
        state, cfg = self.state, self.cfg
        batch_size = int(batch["z"].shape[0])
        pair_indices = self._sample_pair_indices(
            self.rng.generator("gradient_policy")
        )
        (
            actor_loss,
            q_mean,
            anchor_l2_mean,
            q_mean_all,
            q_min_all,
            q_mean_all_minus_min_all,
        ) = self._compile_regions["actor"](batch["z"], pair_indices)
        state.policy_evaluations += batch_size
        state.q_evaluations += batch_size
        if float(cfg.inner_outer_action_l2_coef) > 0.0:
            state.policy_evaluations += batch_size
        state.actor_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            state.actor_params, float(cfg.inner_actor_grad_clip_norm)
        )
        state.actor_optim.step()
        state.actor_steps += 1
        state.actor_lifetime_steps += 1
        return {
            "actor_loss": actor_loss.detach(),
            "actor_grad_norm": torch.as_tensor(grad_norm).detach(),
            "actor_q_mean": q_mean.detach(),
            "actor_q_mean_all": q_mean_all.detach(),
            "actor_q_min_all": q_min_all.detach(),
            "actor_q_mean_all_minus_min_all": (
                q_mean_all_minus_min_all.detach()
            ),
            "outer_action_l2": anchor_l2_mean.detach(),
        }

    def _maybe_update_targets(self, *, critic_updated, actor_updated):
        state, cfg = self.state, self.cfg
        if (
            critic_updated
            and state.critic_lifetime_steps > 0
            and state.critic_lifetime_steps
            % int(cfg.inner_critic_target_update_interval)
            == 0
            and cfg.inner_bootstrap_source == "inner_target"
        ):
            if self._critic_execution in LORA_EXECUTION_MODES:
                update_packed_lora_target_(
                    state.critic, state.critic_target, self._packed_prior,
                    cfg.inner_critic_target_tau, merge=self._critic_execution == "lora_merged",
                )
            elif cfg.inner_critic_adaptation == "lora_rl":
                update_lora_rl_target_(state.critic, state.critic_target, cfg.inner_critic_target_tau)
            else:
                polyak_update(state.critic, state.critic_target, cfg.inner_critic_target_tau)
            state.target_steps += 1
            state.critic_target_steps += 1
        if (
            actor_updated
            and cfg.inner_operator == "td3"
            and state.actor_target is not None
            and state.actor_lifetime_steps > 0
            and state.actor_lifetime_steps
            % int(cfg.inner_actor_target_update_interval)
            == 0
        ):
            polyak_update(
                state.actor,
                state.actor_target,
                cfg.inner_actor_target_tau,
            )
            state.target_steps += 1
            state.actor_target_steps += 1

    def _run_updates(
        self,
        round_index,
        allocations,
        *,
        actor_loss_scale=None,
    ):
        critic_count = allocations["critic"][round_index]
        actor_count = allocations["actor"][round_index]
        temperature_count = allocations["temperature"][round_index]
        return self._run_update_counts(
            critic_count=critic_count,
            actor_count=actor_count,
            temperature_count=temperature_count,
            actor_loss_scale=actor_loss_scale,
        )

    def _run_update_counts(
        self,
        *,
        critic_count,
        actor_count,
        temperature_count,
        actor_loss_scale=None,
    ):
        if self._retrace_enabled:
            return self._run_retrace_update_counts(
                critic_count=critic_count, actor_count=actor_count,
                temperature_count=temperature_count, actor_loss_scale=actor_loss_scale,
            )
        slots = max(critic_count, actor_count, temperature_count)
        if self.cfg.inner_operator == "tdambi":
            if critic_count != actor_count or temperature_count:
                raise ValueError("TDAMBI requires paired critic/actor updates and no temperature updates.")
            if slots:
                self._calibrate_tdambi_scale()
        metrics = []
        replay_indices = None
        if slots:
            batch_size = int(self.cfg.inner_batch_size)
            replay_generator = self.rng.generator("replay")
            if self.cfg.inner_replay_sampling == "with_replacement":
                replay_indices = torch.randint(
                    self.state.replay.size,
                    (slots, batch_size),
                    device=self.device,
                    generator=replay_generator,
                )
            else:
                if batch_size > self.state.replay.size:
                    raise ValueError(
                        "Cannot sample latent replay without replacement: "
                        f"batch_size={batch_size} exceeds replay "
                        f"size={self.state.replay.size}."
                    )
                # Preserve the historical sequence of one randperm per update,
                # but generate all update indices before entering hot kernels.
                replay_indices = torch.stack(
                    [
                        torch.randperm(
                            self.state.replay.size,
                            device=self.device,
                            generator=replay_generator,
                        )[:batch_size]
                        for _ in range(slots)
                    ]
                )
        for slot in range(slots):
            do_critic = slot < critic_count
            do_actor = slot < actor_count
            do_temperature = slot < temperature_count and self._inner_entropy_enabled
            batch = self._sample_batch(
                None if replay_indices is None else replay_indices[slot]
            )
            alpha = self.alpha.detach().clone() if self._split_values else self.alpha.detach()
            slot_metrics = {}
            if self.cfg.inner_operator == "sac":
                if do_critic:
                    critic_batch, mix_metrics = self._mix_outer_critic_batch(batch)
                    slot_metrics.update(mix_metrics)
                    with self.rng.fork("bootstrap"):
                        scale_kwargs = (
                            {"actor_loss_scale": actor_loss_scale}
                            if self._sac_actor_loss_scale_enabled
                            and (self._split_values or self.cfg.inner_sac_critic_target == "entropy_augmented")
                            else {}
                        )
                        slot_metrics.update(
                            self._sac_critic_step(critic_batch, alpha, **scale_kwargs)
                        )
                if do_temperature or do_actor:
                    slot_metrics.update(
                        self._sac_policy_step(
                            batch,
                            update_temperature=do_temperature,
                            update_actor=do_actor,
                            alpha=alpha,
                            actor_loss_scale=actor_loss_scale,
                        )
                    )
            elif self.cfg.inner_operator == "tdambi":
                with self.rng.fork("bootstrap"):
                    slot_metrics.update(self._tdambi_critic_step(batch))
                with self.rng.fork("gradient_policy"):
                    slot_metrics.update(self._tdambi_actor_step(batch))
            else:
                if do_critic:
                    with self.rng.fork("bootstrap"):
                        slot_metrics.update(self._td3_critic_step(batch))
                if do_actor:
                    with self.rng.fork("gradient_policy"):
                        slot_metrics.update(self._td3_actor_step(batch))
            self._maybe_update_targets(
                critic_updated=do_critic,
                actor_updated=do_actor,
            )
            if self._active_trace is not None:
                self._active_trace.record(
                    "update", self.state,
                    (slot_metrics if self.cfg.inner_operator == "tdambi"
                     else {**slot_metrics, "alpha_used": alpha}),
                    updated_critic=do_critic, updated_actor=do_actor,
                    updated_temperature=do_temperature,
                    measurement="pre_update_minibatch",
                )
            metrics.append(slot_metrics)
        return metrics

    def _run_component_update_counts(
        self,
        *,
        critic_count,
        actor_count,
        actor_loss_scale=None,
    ):
        """Run canonical component counts in critic-first phases.

        Each component optimizer step samples its own batch. Automatic SAC
        temperature updates share the corresponding actor-phase batch and do
        not create additional update slots.
        """
        metrics = self._run_update_counts(
            critic_count=critic_count,
            actor_count=0,
            temperature_count=0,
            actor_loss_scale=actor_loss_scale,
        )
        metrics.extend(
            self._run_update_counts(
                critic_count=0,
                actor_count=actor_count,
                temperature_count=(
                    actor_count
                    if self.cfg.inner_operator == "sac"
                    and self.cfg.inner_temperature_mode == "auto"
                    else 0
                ),
                actor_loss_scale=actor_loss_scale,
            )
        )
        return metrics

    def _maybe_update_explorer_critic_target(self, *, critic_updated):
        state, cfg = self.state, self.cfg
        if (
            critic_updated
            and state.explorer_critic_lifetime_steps > 0
            and state.explorer_critic_lifetime_steps
            % int(cfg.inner_critic_target_update_interval)
            == 0
        ):
            polyak_update(
                state.explorer_critic,
                state.explorer_critic_target,
                cfg.inner_critic_target_tau,
            )
            state.target_steps += 1
            state.explorer_critic_target_steps += 1

    def _resolved_primary_round_count(self, component):
        return int(
            getattr(
                self.cfg,
                f"inner_primary_{component}_updates_per_round",
                getattr(self.cfg, f"inner_{component}_updates_per_round", 0),
            )
        )

    def _run_two_policy_component_updates(
        self,
        *,
        realized_transition_count,
        scheduled_update_count=None,
        actor_loss_scale=None,
    ):
        """Run critic-first component doses for an active explorer round."""
        cfg = self.cfg
        mode = self._explorer_mode
        primary_critic = self._resolved_primary_round_count("critic")
        primary_actor = self._resolved_primary_round_count("actor")
        primary_temperature = self._resolved_primary_round_count("temperature")
        explorer_critic = int(cfg.inner_explorer_critic_updates_per_round)
        explorer_actor = int(cfg.inner_explorer_actor_updates_per_round)
        explorer_temperature = int(
            cfg.inner_explorer_temperature_updates_per_round
        )
        canonical_auto = (
            not self._uses_component_update_schedule
            and bool(
                getattr(
                    cfg,
                    "inner_primary_updates_per_round_is_auto",
                    getattr(cfg, "inner_updates_per_round", None) == "auto",
                )
            )
        )
        if canonical_auto or scheduled_update_count is not None:
            realized = int(
                realized_transition_count
                if scheduled_update_count is None else scheduled_update_count
            )
            primary_critic = realized
            primary_actor = realized
            primary_temperature = (
                realized if str(cfg.inner_temperature_mode) == "auto" else 0
            )
            if mode == "shared_mixture":
                explorer_actor = primary_actor
            elif mode == "separate_critics":
                for component, primary_value in (
                    ("critic", primary_critic),
                    ("actor", primary_actor),
                    ("temperature", primary_temperature),
                ):
                    if bool(
                        getattr(
                            cfg,
                            f"inner_explorer_{component}_updates_inherit_primary",
                            True,
                        )
                    ):
                        if component == "critic":
                            explorer_critic = primary_value
                        elif component == "actor":
                            explorer_actor = primary_value
                        else:
                            explorer_temperature = primary_value

        if not self._uses_component_update_schedule:
            # Canonical G scheduling is joint: each slot draws exactly one
            # minibatch, runs critic work first, then actor/temperature work
            # on that same batch.  This preserves the historical replay-draw
            # and update-slot contract while allowing paired R updates.
            if mode in {"frozen_random", "adaptive_param_noise"}:
                return self._run_update_counts(
                    critic_count=primary_critic,
                    actor_count=primary_actor,
                    temperature_count=primary_temperature,
                    actor_loss_scale=actor_loss_scale,
                )
            history = []
            slots = max(
                primary_critic,
                primary_actor,
                primary_temperature,
                explorer_critic,
                explorer_actor,
                explorer_temperature,
            )
            for slot in range(slots):
                batch = self._sample_batch()
                update_primary_critic = slot < primary_critic
                update_explorer_critic = slot < explorer_critic
                update_primary_actor = slot < primary_actor
                update_explorer_actor = slot < explorer_actor
                update_primary_temperature = slot < primary_temperature
                update_explorer_temperature = slot < explorer_temperature
                slot_metrics = {}
                critic_batch = batch
                if update_primary_critic or update_explorer_critic:
                    critic_batch, mix_metrics = self._mix_outer_critic_batch(batch)
                    slot_metrics.update(mix_metrics)
                if mode == "shared_mixture":
                    if update_primary_critic:
                        with self.rng.fork("bootstrap"):
                            slot_metrics.update(
                                self._shared_mixture_critic_step(
                                    critic_batch, self.alpha.detach()
                                )
                            )
                    if update_primary_actor or update_primary_temperature:
                        slot_metrics.update(
                            self._shared_mixture_policy_step(
                                batch,
                                update_actor=update_primary_actor,
                                update_temperature=update_primary_temperature,
                                actor_loss_scale=actor_loss_scale,
                            )
                        )
                    self._maybe_update_targets(
                        critic_updated=update_primary_critic,
                        actor_updated=update_primary_actor,
                    )
                elif mode == "separate_critics":
                    if update_primary_critic or update_explorer_critic:
                        with self.rng.fork("bootstrap"):
                            slot_metrics.update(
                                self._separate_critics_step(
                                    critic_batch,
                                    update_primary=update_primary_critic,
                                    update_explorer=update_explorer_critic,
                                )
                            )
                    if (
                        update_primary_actor
                        or update_explorer_actor
                        or update_primary_temperature
                        or update_explorer_temperature
                    ):
                        slot_metrics.update(
                            self._separate_policy_step(
                                batch,
                                update_primary_actor=update_primary_actor,
                                update_explorer_actor=update_explorer_actor,
                                update_primary_temperature=(
                                    update_primary_temperature
                                ),
                                update_explorer_temperature=(
                                    update_explorer_temperature
                                ),
                                actor_loss_scale=actor_loss_scale,
                            )
                        )
                    self._maybe_update_targets(
                        critic_updated=update_primary_critic,
                        actor_updated=update_primary_actor,
                    )
                    self._maybe_update_explorer_critic_target(
                        critic_updated=update_explorer_critic
                    )
                else:
                    raise ValueError(f"Unknown explorer mode: {mode!r}")
                history.append(slot_metrics)
            return history

        if mode in {"frozen_random", "adaptive_param_noise"}:
            return self._run_component_update_counts(
                critic_count=primary_critic,
                actor_count=primary_actor,
                actor_loss_scale=actor_loss_scale,
            )

        history = []
        critic_slots = max(primary_critic, explorer_critic)
        for slot in range(critic_slots):
            batch = self._sample_batch()
            batch, mix_metrics = self._mix_outer_critic_batch(batch)
            update_primary = slot < primary_critic
            update_explorer = slot < explorer_critic
            if mode == "shared_mixture":
                if not update_primary:
                    continue
                with self.rng.fork("bootstrap"):
                    slot_metrics = self._shared_mixture_critic_step(
                        batch, self.alpha.detach()
                    )
                self._maybe_update_targets(
                    critic_updated=True, actor_updated=False
                )
            elif mode == "separate_critics":
                with self.rng.fork("bootstrap"):
                    slot_metrics = self._separate_critics_step(
                        batch,
                        update_primary=update_primary,
                        update_explorer=update_explorer,
                    )
                self._maybe_update_targets(
                    critic_updated=update_primary, actor_updated=False
                )
                self._maybe_update_explorer_critic_target(
                    critic_updated=update_explorer
                )
            else:
                raise ValueError(f"Unknown explorer mode: {mode!r}")
            slot_metrics.update(mix_metrics)
            history.append(slot_metrics)

        actor_slots = max(
            primary_actor,
            explorer_actor,
            primary_temperature,
            explorer_temperature,
        )
        for slot in range(actor_slots):
            batch = self._sample_batch()
            if mode == "shared_mixture":
                update_actor = slot < primary_actor
                update_temperature = slot < primary_temperature
                slot_metrics = self._shared_mixture_policy_step(
                    batch,
                    update_actor=update_actor,
                    update_temperature=update_temperature,
                    actor_loss_scale=actor_loss_scale,
                )
                self._maybe_update_targets(
                    critic_updated=False, actor_updated=update_actor
                )
            else:
                update_primary_actor = slot < primary_actor
                update_explorer_actor = slot < explorer_actor
                slot_metrics = self._separate_policy_step(
                    batch,
                    update_primary_actor=update_primary_actor,
                    update_explorer_actor=update_explorer_actor,
                    update_primary_temperature=slot < primary_temperature,
                    update_explorer_temperature=slot < explorer_temperature,
                    actor_loss_scale=actor_loss_scale,
                )
                self._maybe_update_targets(
                    critic_updated=False, actor_updated=update_primary_actor
                )
            history.append(slot_metrics)
        return history

    @torch.no_grad()
    def _execute_policy(
        self,
        root_z,
        policy,
        *,
        eval_mode,
        inner_bounds=True,
        return_info=False,
    ):
        mode = "mean" if eval_mode else str(self.cfg.inner_execution_action)
        std_scale = float(self.cfg.inner_execution_std_scale)
        if mode == "policy_sample" and std_scale == 0.0:
            mode = "mean"
        training_modes = tuple(
            (module, bool(module.training)) for module in policy.modules()
        )
        try:
            policy.eval()
            with self.rng.fork("execution") as generator:
                action, info = self._policy_action(
                    root_z,
                    policy,
                    mode=mode,
                    generator=generator,
                    std_scale=max(std_scale, 1e-12),
                    noise_std=self.cfg.inner_execution_noise_std,
                    inner_bounds=inner_bounds,
                    return_info=return_info,
                    remaining_horizon=(
                        self._remaining_horizon(root_z)
                        if getattr(policy, "horizon_conditioning_horizon", None) is not None
                        else None
                    ),
                )
        finally:
            for module, was_training in training_modes:
                module.training = was_training
        self.state.policy_evaluations += int(root_z.shape[0])
        if return_info:
            return action, info
        return action

    @torch.no_grad()
    def _outer_soft_handoff_scores(self, root_z, policy, generator):
        """Score one actor with a soft H-step prefix and one outer tail."""
        cfg = self.cfg
        samples = int(cfg.inner_execution_handoff_samples)
        horizon = int(cfg.inner_rollout_horizon)
        z = root_z.expand(samples, -1).clone()
        score = z.new_zeros(samples, 1)
        continuation = z.new_ones(samples, 1)
        discount = z.new_ones(samples, 1)
        outer_alpha = self._actor_owner.alpha.detach()
        for _ in range(horizon):
            action, info = self.model.pi(
                z,
                policy=policy,
                generator=generator,
                **self._inner_policy_kwargs(),
            )
            self.state.policy_evaluations += samples
            joint = self.model.joint_input(z, action)
            reward = self.model.decode_reward(self.model.reward_from_joint(joint))
            score += discount * continuation * (
                reward - outer_alpha * info["log_prob"]
            )
            z = self.model.next_from_joint(joint)
            if cfg.episodic:
                terminated = (
                    self.model.termination(z)
                    > float(cfg.inner_termination_threshold)
                ).float()
                continuation *= 1.0 - terminated
            discount *= float(self.agent.discount)

        # The imagined collection horizon is not terminal.  Only this explicit
        # selector appends one outer-prior action/value tail.
        terminal_action, terminal_info = self.model.pi(
            z,
            policy=self._actor_base,
            generator=generator,
        )
        terminal_q = self.model.Q(
            z,
            terminal_action,
            target=True,
            reduction="min_all",
        )
        self.state.policy_evaluations += samples
        self.state.q_evaluations += samples
        score += discount * continuation * (
            terminal_q - outer_alpha * terminal_info["log_prob"]
        )
        return score, samples * horizon

    @torch.no_grad()
    def _fixed_q_counterfactual(self, root_z):
        """Evaluate the deterministic P/R means under the fixed outer target Q."""
        state = self.state
        training_modes = tuple(
            (module, bool(module.training))
            for root in (state.actor, state.explorer_actor, self._critic_outer_target)
            for module in root.modules()
        )
        try:
            state.actor.eval()
            state.explorer_actor.eval()
            self._critic_outer_target.eval()
            primary_stats = self.model.policy_stats(
                root_z,
                policy=state.actor,
                **self._inner_policy_kwargs(),
            )
            explorer_stats = self.model.policy_stats(
                root_z,
                policy=state.explorer_actor,
                **self._inner_policy_kwargs(),
            )
            primary_q = self.model.Q(
                root_z,
                primary_stats["mean"],
                target=True,
                reduction="min_all",
            )
            explorer_q = self.model.Q(
                root_z,
                explorer_stats["mean"],
                target=True,
                reduction="min_all",
            )
        finally:
            for module, was_training in training_modes:
                module.training = was_training

        batch_size = int(root_z.shape[0])
        state.policy_evaluations += 2 * batch_size
        state.q_evaluations += 2 * batch_size
        primary_q = primary_q.reshape(())
        explorer_q = explorer_q.reshape(())
        selected_primary = bool((primary_q >= explorer_q).item())
        selected_action = (
            primary_stats["mean"]
            if selected_primary
            else explorer_stats["mean"]
        )
        metrics = {
            "inner_fixed_q_counterfactual_primary_q": primary_q,
            "inner_fixed_q_counterfactual_explorer_q": explorer_q,
            "inner_fixed_q_counterfactual_margin": explorer_q - primary_q,
            "inner_fixed_q_counterfactual_primary_wins": float(selected_primary),
            "inner_fixed_q_counterfactual_explorer_wins": float(
                not selected_primary
            ),
            "inner_fixed_q_counterfactual_explorer_rate": float(
                not selected_primary
            ),
            "inner_fixed_q_counterfactual_policy_evaluations": float(
                2 * batch_size
            ),
            "inner_fixed_q_counterfactual_q_evaluations": float(2 * batch_size),
            "inner_primary_explorer_action_l2": torch.linalg.vector_norm(
                primary_stats["mean"] - explorer_stats["mean"], dim=-1
            ).mean(),
        }
        for index, value in enumerate(selected_action[0].reshape(-1)):
            metrics[f"inner_fixed_q_counterfactual_action_{index}"] = value
        return {
            "metrics": metrics,
            "selected_primary": selected_primary,
            "selected_action": selected_action,
        }

    @torch.no_grad()
    def _execute_two_policy(
        self,
        root_z,
        *,
        eval_mode,
        return_info,
    ):
        """Select P/R according to the configured execution controller."""
        selector_start = self._timer_start()
        if int(root_z.shape[0]) != 1:
            raise ValueError("Random-explorer execution expects one root latent.")
        state, cfg = self.state, self.cfg
        source = str(cfg.inner_execution_policy_source)
        selected = state.actor
        selected_primary = True
        metrics = {
            "inner_selector_model_steps": 0.0,
            "inner_selector_primary_wins": 0.0,
            "inner_selector_explorer_wins": 0.0,
            "inner_selector_score_margin": 0.0,
            "inner_selector_score_variance": 0.0,
        }
        counterfactual = self._fixed_q_counterfactual(root_z)
        metrics.update(counterfactual["metrics"])

        if source == "primary":
            pass
        elif source == "explorer":
            selected = state.explorer_actor
            selected_primary = False
        elif source == "mixture_sample":
            with self.rng.fork("execution") as generator:
                selected_primary = bool(
                    (
                        torch.rand((), device=self.device, generator=generator)
                        < float(cfg.inner_prior_rollout_weight)
                    ).item()
                )
            selected = state.actor if selected_primary else state.explorer_actor
        elif source == "outer_q_gate":
            selected_primary = counterfactual["selected_primary"]
            selected = state.actor if selected_primary else state.explorer_actor
            metrics["inner_selector_score_margin"] = (
                metrics["inner_fixed_q_counterfactual_margin"].abs()
            )
        elif source == "outer_soft_handoff":
            training_modes = tuple(
                (module, bool(module.training))
                for root in (state.actor, state.explorer_actor, self.model)
                for module in root.modules()
            )
            try:
                state.actor.eval()
                state.explorer_actor.eval()
                self.model.eval()
                with self.rng.fork("execution") as generator:
                    common_state = generator.get_state()
                    primary_scores, primary_steps = self._outer_soft_handoff_scores(
                        root_z, state.actor, generator
                    )
                    generator.set_state(common_state)
                    explorer_scores, explorer_steps = self._outer_soft_handoff_scores(
                        root_z, state.explorer_actor, generator
                    )
            finally:
                for module, was_training in training_modes:
                    module.training = was_training
            primary_score = primary_scores.mean()
            explorer_score = explorer_scores.mean()
            selected_primary = bool((primary_score >= explorer_score).item())
            selected = state.actor if selected_primary else state.explorer_actor
            metrics.update(
                inner_selector_model_steps=float(primary_steps + explorer_steps),
                inner_selector_score_margin=(
                    primary_score - explorer_score
                ).abs(),
                inner_selector_score_variance=torch.stack(
                    (
                        primary_scores.var(unbiased=False),
                        explorer_scores.var(unbiased=False),
                    )
                ).mean(),
                inner_selector_primary_score=primary_score,
                inner_selector_explorer_score=explorer_score,
            )
        else:
            raise ValueError(f"Unknown inner execution policy source: {source!r}")

        metrics["inner_selector_primary_wins"] = float(selected_primary)
        metrics["inner_selector_explorer_wins"] = float(not selected_primary)
        self._timer_stop("inner_selector_seconds", selector_start)
        executed = self._execute_policy(
            root_z,
            selected,
            eval_mode=eval_mode,
            return_info=return_info,
        )
        executed_action = executed[0] if return_info else executed
        metrics["inner_fixed_q_counterfactual_execution_agreement"] = float(
            selected_primary == counterfactual["selected_primary"]
        )
        metrics["inner_fixed_q_counterfactual_action_l2_to_executed"] = (
            torch.linalg.vector_norm(
                counterfactual["selected_action"] - executed_action,
                dim=-1,
            ).mean()
        )
        return executed, metrics, selected

    @torch.no_grad()
    def _evaluate_policy_trajectory(
        self,
        root_z,
        policy,
        generator,
        *,
        stochastic,
        log_std_mapping=None,
        log_std_min=None,
        log_std_max=None,
    ):
        count = int(getattr(self.cfg, "inner_diagnostic_rollouts", 0))
        if count <= 0:
            return None
        z = root_z.expand(count, -1).clone()
        continuation = torch.ones(count, 1, device=self.device)
        discount = torch.ones(count, 1, device=self.device)
        score = torch.zeros(count, 1, device=self.device)
        soft_score = torch.zeros(count, 1, device=self.device)
        alpha = self._actor_owner.alpha.detach()
        scaled_entropy_target = (
            self._critic_owner.actor_loss_scale_enabled
            and self.cfg.outer_critic_target == "entropy_augmented"
        )
        entropy_mode = (
            self.cfg.outer_actor_entropy_mode if scaled_entropy_target else "squashed"
        )
        entropy_kwargs = (
            {"include_scaled_entropy": True} if entropy_mode == "tdmpc2_scaled" else {}
        )
        if scaled_entropy_target:
            alpha = alpha * self._critic_owner.actor_loss_scale.detach()
        for _ in range(int(self.cfg.inner_rollout_horizon)):
            action, info = self.model.pi(
                z,
                policy=policy,
                deterministic=not stochastic,
                generator=generator,
                log_std_mapping=log_std_mapping,
                log_std_min=log_std_min,
                log_std_max=log_std_max,
                **entropy_kwargs,
            )
            self.state.policy_evaluations += count
            joint = self.model.joint_input(z, action)
            reward = self.model.decode_reward(self.model.reward_from_joint(joint))
            score += discount * continuation * reward
            soft_score += discount * continuation * (
                reward + alpha * policy_entropy(info, entropy_mode)
            )
            z = self.model.next_from_joint(joint)
            if self.cfg.episodic:
                terminated = (
                    self.model.termination(z)
                    > float(self.cfg.inner_termination_threshold)
                ).float()
                continuation *= 1.0 - terminated
            discount *= float(self.agent.discount)

        if self._aux_return_active:
            terminal_action, _ = self.model.pi(
                z, policy=self._horizon_actor, generator=generator,
                **self._horizon_actor_options,
            )
            terminal_q = self.model.Q(
                z, terminal_action, qs=self._horizon_critic,
                reduction=self.cfg.mppi_terminal_q_reduction,
            )
            terminal_soft = terminal_q
        elif self._split_values:
            # Diagnostics use the same reward-only frozen-prior boundary as the
            # learner. Prefix entropy may still be reported separately.
            terminal_action, terminal_info = self.model.pi(z, generator=generator)
            terminal_q = self.model.Q(z, terminal_action, reduction="min_pair", projection="return")
            terminal_soft = terminal_q
        else:
            terminal_action, terminal_info = self.model.pi(
                z, policy=policy, deterministic=not stochastic, generator=generator,
                log_std_mapping=log_std_mapping, log_std_min=log_std_min,
                log_std_max=log_std_max, **entropy_kwargs,
            )
            terminal_q = self.model.Q(z, terminal_action, target=True, reduction="mean_all")
            terminal_soft = terminal_q + alpha * policy_entropy(terminal_info, entropy_mode)
        self.state.policy_evaluations += count
        self.state.q_evaluations += count
        score += discount * continuation * terminal_q
        soft_score += discount * continuation * terminal_soft
        return {
            "score": score.mean(),
            "soft_score": soft_score.mean(),
            "model_steps": count * int(self.cfg.inner_rollout_horizon),
        }

    @torch.no_grad()
    def _root_entropy_samples(self, root_z, policy, noise=None):
        """Estimate joint post-tanh entropy at this root, not update states.

        Use the analytic Gaussian entropy plus a sampled stable tanh Jacobian.
        One policy forward supplies all sample parameters. Cloning the existing
        diagnostic generator preserves every learner and diagnostic RNG stream;
        callers reuse the noise for the initial/final paired difference.
        """
        modes = tuple((module, module.training) for module in policy.modules())
        try:
            policy.eval()
            info = self.model.policy_stats(
                root_z, policy=policy, **self._inner_policy_kwargs(),
                **self._horizon_kwargs(self._remaining_horizon(root_z)),
            )
        finally:
            for module, training in modes:
                module.training = training
        mean, log_std = info["pre_tanh_mean"], info["log_std"]
        if noise is None:
            source = self.rng.generator("diagnostics")
            generator = torch.Generator(device=source.device)
            generator.set_state(source.get_state())
            noise = torch.randn(
                (int(self.cfg.inner_root_entropy_samples), *mean.shape),
                device=mean.device, dtype=mean.dtype, generator=generator,
            )
        pre_tanh = mean.unsqueeze(0) + log_std.exp().unsqueeze(0) * noise
        gaussian = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1)
        correction = td_math.tanh_log_abs_det_jacobian(pre_tanh).squeeze(-1)
        samples = (gaussian.unsqueeze(0) + correction).flatten(1).mean(-1)
        self.state.policy_evaluations += int(root_z.shape[0])
        return samples, noise

    @staticmethod
    def _root_entropy_metrics(initial, final):
        metrics = {"inner_root_entropy_samples": float(initial.numel())}
        for label, samples in (("initial", initial), ("final", final),
                               ("delta", final - initial)):
            key = f"inner_root_entropy_{label}"
            metrics[key] = samples.mean()
            metrics[key + "_mc_se"] = samples.std(unbiased=True) / math.sqrt(samples.numel())
        return metrics

    @torch.no_grad()
    def _diagnostics(self, root_z, improved_policy):
        with self.rng.fork("diagnostics") as generator:
            final_outer_policy_kl = None
            if self.cfg.inner_operator in {"sac", "tdambi"}:
                policy_training_modes = tuple(
                    (module, bool(module.training))
                    for policy in (self._actor_base, improved_policy)
                    for module in policy.modules()
                )
                try:
                    self._actor_base.eval()
                    improved_policy.eval()
                    outer_action, outer_info = self.model.pi(
                        root_z,
                        policy=self._actor_base,
                        deterministic=True,
                        **self._actor_options,
                    )
                    improved_action, improved_info = self.model.pi(
                        root_z,
                        policy=improved_policy,
                        deterministic=True,
                        log_std_mapping=self.cfg.inner_log_std_mapping,
                        log_std_min=self.cfg.inner_log_std_min,
                        log_std_max=self.cfg.inner_log_std_max,
                        **self._horizon_kwargs(self._remaining_horizon(root_z)),
                    )
                finally:
                    for module, was_training in policy_training_modes:
                        module.training = was_training
                final_outer_policy_kl = self._gaussian_kl(
                    improved_info, outer_info
                ).mean()
            elif hasattr(self.model, "pi_action"):
                outer_action = self.model.pi_action(root_z, deterministic=True)
                improved_action = self.model.pi_action(
                    root_z, policy=improved_policy, deterministic=True
                )
            else:
                outer_action, _ = self.model.pi(root_z, deterministic=True)
                improved_action, _ = self.model.pi(
                    root_z, policy=improved_policy, deterministic=True
                )
            self.state.policy_evaluations += 2 * int(root_z.shape[0])
            outer_predictions = self.model.q_predictions(
                root_z, outer_action,
                **({"qs": self._horizon_critic} if self._aux_return_active else {"target": True}),
            )
            improved_predictions = self.model.q_predictions(
                root_z, improved_action,
                **({"qs": self._horizon_critic} if self._aux_return_active else {"target": True}),
            )
            decode = (
                lambda predictions: td_math.two_hot_inv(predictions, self.cfg)
            ) if self.cfg.inner_operator == "tdambi" else self.model.q_backend.decode
            outer_values, improved_values = decode(outer_predictions), decode(improved_predictions)
            if self._split_values:
                outer_values = self.model.project_values(outer_values, projection="return")
                improved_values = self.model.project_values(improved_values, projection="return")
            outer_q = self.model.q_backend.reduce(outer_values, "mean_all")
            improved_q = self.model.q_backend.reduce(improved_values, "mean_all")
            self.state.q_evaluations += 2 * int(root_z.shape[0])
            action_delta = torch.linalg.vector_norm(
                improved_action - outer_action, dim=-1
            ).mean()

            if int(self.cfg.inner_diagnostic_rollouts) > 0:
                state_before = generator.get_state()
                outer_eval = self._evaluate_policy_trajectory(
                    root_z,
                    self._actor_base,
                    generator,
                    stochastic=self.cfg.inner_operator in {"sac", "tdambi"},
                    **self._actor_options,
                )
                generator.set_state(state_before)
                improved_eval = self._evaluate_policy_trajectory(
                    root_z,
                    improved_policy,
                    generator,
                    stochastic=self.cfg.inner_operator in {"sac", "tdambi"},
                    log_std_mapping=self.cfg.inner_log_std_mapping,
                    log_std_min=self.cfg.inner_log_std_min,
                    log_std_max=self.cfg.inner_log_std_max,
                )
            else:
                outer_eval = improved_eval = None

        q_gain = (improved_q - outer_q).mean()
        metrics = {
            "inner_policy_mean_delta_l2": action_delta,
            "inner_fixed_target_q_action_gain": q_gain,
            # One-release compatibility alias. The evaluator is now fixed and
            # cannot be changed by the adapted critic.
            "inner_outer_q_gain": q_gain,
            "inner_fixed_target_q_outer": outer_q.mean(),
            "inner_fixed_target_q_improved": improved_q.mean(),
            "inner_fixed_target_q_abs_mean": torch.stack(
                (outer_q.abs().mean(), improved_q.abs().mean())
            ).mean(),
            "inner_fixed_evaluator_alpha": self._actor_owner.alpha.detach().mean(),
        }
        if final_outer_policy_kl is not None:
            metrics["inner_final_outer_policy_kl"] = final_outer_policy_kl
        if self.cfg.q_representation == "distributional":
            probabilities = torch.softmax(
                torch.cat((outer_predictions, improved_predictions), dim=1), dim=-1
            )
            metrics["inner_distributional_q_entropy"] = -(
                probabilities * probabilities.clamp_min(1e-12).log()
            ).sum(dim=-1).mean()
            metrics["inner_distributional_q_edge_mass"] = (
                probabilities[..., 0] + probabilities[..., -1]
            ).mean()
        if outer_eval is not None and improved_eval is not None:
            metrics.update(
                inner_predicted_j_outer=outer_eval["score"],
                inner_predicted_j_improved=improved_eval["score"],
                inner_predicted_j_gain=improved_eval["score"] - outer_eval["score"],
                inner_predicted_soft_j_outer=outer_eval["soft_score"],
                inner_predicted_soft_j_improved=improved_eval["soft_score"],
                inner_predicted_soft_j_gain=(
                    improved_eval["soft_score"] - outer_eval["soft_score"]
                ),
                inner_fixed_alpha_soft_j_outer=outer_eval["soft_score"],
                inner_fixed_alpha_soft_j_improved=improved_eval["soft_score"],
                inner_fixed_alpha_soft_j_gain=(
                    improved_eval["soft_score"] - outer_eval["soft_score"]
                ),
                inner_diagnostic_model_steps=(
                    outer_eval["model_steps"] + improved_eval["model_steps"]
                ),
            )
        else:
            metrics["inner_diagnostic_model_steps"] = 0.0
        return metrics

    @staticmethod
    def _stats(values):
        if isinstance(values, (list, tuple)):
            if not values:
                return 0.0, 0.0, 0.0, 0.0
            if torch.is_tensor(values[0]):
                values = torch.cat(values, dim=0)
            else:
                values = torch.as_tensor(values, dtype=torch.float64)
        if not torch.is_tensor(values):
            values = torch.as_tensor(values, dtype=torch.float64)
        if values.numel() == 0:
            return 0.0, 0.0, 0.0, 0.0
        if not values.is_floating_point():
            values = values.float()
        return (
            values.mean(),
            values.std(unbiased=False),
            values.min(),
            values.max(),
        )

    @staticmethod
    def _average_update_metrics(history):
        grouped = {}
        for item in history:
            for key, value in item.items():
                grouped.setdefault(key, []).append(torch.as_tensor(value).reshape(()))
        metrics = {}
        auxiliary = {
            key
            for key in grouped
            if key.endswith(("_sum", "_count"))
        }
        for key, values in grouped.items():
            if not values or key in auxiliary:
                continue
            stacked = torch.stack(values)
            prefix = f"inner_{key}"
            metrics[prefix] = stacked.mean()
            metrics[f"{prefix}_std"] = stacked.std(unbiased=False)
            metrics[f"{prefix}_min"] = stacked.min()
            metrics[f"{prefix}_max"] = stacked.max()
        # Per-source minibatch populations vary. Aggregate TD errors by their
        # exact row count instead of averaging per-slot means equally.
        for sum_key in sorted(key for key in grouped if key.endswith("_sum")):
            stem = sum_key[: -len("_sum")]
            count_key = f"{stem}_count"
            if count_key not in grouped:
                continue
            total_sum = torch.stack(grouped[sum_key]).sum()
            total_count = torch.stack(grouped[count_key]).sum()
            metrics[f"inner_{stem}_mean"] = total_sum / total_count.clamp_min(1)
            metrics[f"inner_{stem}_count"] = total_count
        return metrics

    def _compile_fallback_metrics(self):
        """Report sticky compile failures after every region used by the action.

        This is deliberately evaluated at the action return boundary.  MPPI
        diagnostics can invoke the outer critic ensembles after the base
        metric dictionary is created, so sampling these flags earlier would
        miss a fallback that occurred during the current action.
        """
        rollout_fallback = self._compile_regions["rollout"].failed
        critic_region_fallback = self._compile_regions["critic"].failed
        if "prior_value" in self._compile_regions:
            critic_region_fallback |= self._compile_regions["prior_value"].failed
        actor_fallback = self._compile_regions["actor"].failed
        critic_module_fallback = bool(
            self.state.critic is not None
            and getattr(self.state.critic, "compile_failed", False)
        )
        target_module_fallback = bool(
            self.state.critic_target is not None
            and getattr(self.state.critic_target, "compile_failed", False)
        )
        explorer_critic_fallback = bool(
            self.state.explorer_critic is not None
            and getattr(self.state.explorer_critic, "compile_failed", False)
        )
        explorer_target_fallback = bool(
            self.state.explorer_critic_target is not None
            and getattr(
                self.state.explorer_critic_target, "compile_failed", False
            )
        )
        outer_module_fallback = bool(
            getattr(getattr(self.model, "_Qs", None), "compile_failed", False)
        )
        outer_target_fallback = bool(
            getattr(getattr(self.model, "_target_Qs", None), "compile_failed", False)
        )
        critic_fallback = bool(
            critic_region_fallback
            or critic_module_fallback
            or target_module_fallback
            or explorer_critic_fallback
            or explorer_target_fallback
            or outer_module_fallback
            or outer_target_fallback
        )
        return {
            "inner_compile_rollout_fallback": float(rollout_fallback),
            "inner_compile_critic_fallback": float(critic_fallback),
            "inner_compile_actor_fallback": float(actor_fallback),
            "inner_compile_fallback": float(
                rollout_fallback or critic_fallback or actor_fallback
            ),
        }

    def _parameter_noise_metrics(self):
        """Summarize the action-local calibration and realized population."""
        if not self._parameter_noise_active:
            return {}
        sigma_stats = self._stats(self._parameter_noise_sigma_values)
        behavior_stats = self._stats(self._parameter_noise_behavior_action_rms)
        behavior_count = sum(
            int(values.numel())
            for values in self._parameter_noise_behavior_action_rms
        )
        if self._parameter_noise_calibration_rms:
            calibration_values = torch.stack(
                self._parameter_noise_calibration_rms
            )
            calibration_stats = self._stats(calibration_values)
        else:
            calibration_stats = (0.0, 0.0, 0.0, 0.0)
        target_hit_fraction = (
            sum(self._parameter_noise_calibration_hits)
            / len(self._parameter_noise_calibration_hits)
            if self._parameter_noise_calibration_hits
            else 0.0
        )
        bound_hit_fraction = (
            sum(self._parameter_noise_sigma_bound_hits)
            / len(self._parameter_noise_sigma_bound_hits)
            if self._parameter_noise_sigma_bound_hits
            else 0.0
        )
        saturation_fraction = (
            self._parameter_noise_saturation_sum.float()
            / float(self._parameter_noise_saturation_count)
            if self._parameter_noise_saturation_sum is not None
            and self._parameter_noise_saturation_count > 0
            else 0.0
        )
        return {
            "inner_param_noise_actor_count": float(
                self.cfg.inner_param_noise_actor_count
            ),
            "inner_param_noise_rollouts_per_actor": float(
                self.cfg.inner_param_noise_rollouts_per_actor
            ),
            "inner_param_noise_target_action_rms": float(
                self.cfg.inner_param_noise_target_action_rms
            ),
            "inner_param_noise_sigma_initial": float(
                self.cfg.inner_param_noise_sigma_init
            ),
            "inner_param_noise_sigma_final": float(
                self._parameter_noise_stddev
            ),
            "inner_param_noise_sigma_mean": sigma_stats[0],
            "inner_param_noise_sigma_min": sigma_stats[2],
            "inner_param_noise_sigma_max": sigma_stats[3],
            "inner_param_noise_calibration_probes": float(
                self._parameter_noise_calibration_probes
            ),
            "inner_param_noise_calibration_policy_evaluations": float(
                self._parameter_noise_calibration_policy_evaluations
            ),
            "inner_param_noise_calibration_rounds": float(
                len(self._parameter_noise_calibration_hits)
            ),
            "inner_param_noise_calibration_action_rms_count": float(
                len(self._parameter_noise_calibration_rms)
            ),
            "inner_param_noise_calibration_action_rms_mean": calibration_stats[0],
            "inner_param_noise_calibration_action_rms_std": calibration_stats[1],
            "inner_param_noise_calibration_action_rms_min": calibration_stats[2],
            "inner_param_noise_calibration_action_rms_max": calibration_stats[3],
            "inner_param_noise_calibration_target_hit_fraction": float(
                target_hit_fraction
            ),
            "inner_param_noise_sigma_bound_hit_fraction": float(
                bound_hit_fraction
            ),
            "inner_param_noise_behavior_action_rms_count": float(behavior_count),
            "inner_param_noise_behavior_action_rms_mean": behavior_stats[0],
            "inner_param_noise_behavior_action_rms_std": behavior_stats[1],
            "inner_param_noise_behavior_action_rms_min": behavior_stats[2],
            "inner_param_noise_behavior_action_rms_max": behavior_stats[3],
            "inner_param_noise_mean_action_saturation_count": float(
                self._parameter_noise_saturation_count
            ),
            "inner_param_noise_mean_action_saturation_fraction": (
                saturation_fraction
            ),
        }

    def _base_metrics(self, *, active, action_seconds=0.0):
        metrics = {
            "inner_active": float(active),
            "inner_actions": 1.0,
            "inner_model_steps_budget": float(self.cfg.inner_model_step_budget),
            "inner_steps": 0.0,
            "inner_model_steps": 0.0,
            "inner_total_model_steps": 0.0,
            "inner_nominal_model_steps": 0.0,
            "inner_realized_model_steps": 0.0,
            "inner_rounds": 0.0,
            "inner_iterations": 0.0,
            "inner_mppi_iterations": 0.0,
            "inner_rollout_horizon": float(self.cfg.inner_rollout_horizon),
            "inner_rollouts_per_round": float(
                getattr(self.cfg, "inner_rollouts_per_round", 0)
            ),
            "inner_nominal_transitions_per_round": float(
                getattr(self.cfg, "inner_nominal_transitions_per_round", 0)
            ),
            "inner_nominal_updates_per_round": float(
                getattr(self.cfg, "inner_nominal_updates_per_round", 0)
            ),
            "inner_nominal_critic_utd": float(
                getattr(self.cfg, "inner_nominal_critic_utd", 0.0)
            ),
            "inner_steps_per_update": float(
                getattr(self.cfg, "inner_steps_per_update", None) or 0.0
            ),
            "inner_finite_horizon": float(
                getattr(self.cfg, "inner_finite_horizon", False)
            ),
            "inner_outer_replay_fraction_requested": float(
                getattr(self.cfg, "inner_outer_replay_fraction", 0.0)
            ),
            "inner_outer_replay_samples": 0.0,
            "inner_horizon_ratio": float(self.cfg.inner_horizon_ratio),
            "inner_requested_rollouts": 0.0,
            "inner_rollouts": 0.0,
            "inner_updates": 0.0,
            "inner_update_slots": 0.0,
            "inner_requested_update_slots": 0.0,
            "inner_updates_per_round_realized": 0.0,
            "inner_critic_utd": 0.0,
            "inner_actor_utd": 0.0,
            "inner_temperature_utd": 0.0,
            "inner_critic_optimizer_steps": 0.0,
            "inner_actor_optimizer_steps": 0.0,
            "inner_temperature_optimizer_steps": 0.0,
            "inner_target_updates": 0.0,
            "inner_critic_target_updates": 0.0,
            "inner_actor_target_updates": 0.0,
            "inner_policy_evaluations": 0.0,
            "inner_q_evaluations": 0.0,
            "inner_replay_draws": 0.0,
            "inner_buffer_size": 0.0,
            "inner_buffer_capacity": 0.0,
            "inner_buffer_fill_ratio": 0.0,
            "inner_return_mean": 0.0,
            "inner_return_std": 0.0,
            "inner_return_min": 0.0,
            "inner_return_max": 0.0,
            "inner_behavior_reward_sum_mean": 0.0,
            "inner_behavior_discounted_reward_mean": 0.0,
            "inner_rollout_len_mean": 0.0,
            "inner_rollout_len_std": 0.0,
            "inner_rollout_len_min": 0.0,
            "inner_rollout_len_max": 0.0,
            "inner_termination_rate": 0.0,
            "inner_alpha": self._actor_owner.alpha.detach().mean(),
            "inner_alpha_initial": self._actor_owner.alpha.detach().mean(),
            "inner_alpha_final": self._actor_owner.alpha.detach().mean(),
            "inner_alpha_delta": 0.0,
            "inner_target_entropy": (
                float(self._resolved_inner_target_entropy())
                if self.cfg.inner_operator == "sac"
                else 0.0
            ),
            "inner_action_seconds": float(action_seconds),
            "inner_diagnostics_sampled": 0.0,
            "inner_diagnostics_sample_count": 0.0,
            "inner_primary_rollouts": 0.0,
            "inner_explorer_rollouts": 0.0,
            "inner_primary_transitions": 0.0,
            "inner_explorer_transitions": 0.0,
            "inner_primary_replay_fraction": 0.0,
            "inner_explorer_replay_fraction": 0.0,
            "inner_primary_replay_samples": 0.0,
            "inner_explorer_replay_samples": 0.0,
            "inner_primary_replay_sample_fraction": 0.0,
            "inner_explorer_replay_sample_fraction": 0.0,
            "inner_optimization_model_steps": 0.0,
            "inner_selector_model_steps": 0.0,
            "inner_selector_primary_wins": 0.0,
            "inner_selector_explorer_wins": 0.0,
            "inner_selector_score_margin": 0.0,
            "inner_selector_score_variance": 0.0,
            "inner_explorer_actor_optimizer_steps": 0.0,
            "inner_explorer_critic_optimizer_steps": 0.0,
            "inner_explorer_temperature_optimizer_steps": 0.0,
            "inner_explorer_critic_target_updates": 0.0,
            "inner_explorer_target_updates": 0.0,
            "inner_explorer_actor_trainable_params": 0.0,
            "inner_explorer_critic_trainable_params": 0.0,
            "inner_explorer_temperature_trainable_params": 0.0,
            "inner_explorer_alpha": 0.0,
            "inner_explorer_alpha_initial": 0.0,
            "inner_explorer_alpha_final": 0.0,
            "inner_explorer_alpha_delta": 0.0,
            "inner_primary_explorer_action_l2": 0.0,
            "inner_explorer_actor_utd": 0.0,
            "inner_explorer_critic_utd": 0.0,
            "inner_explorer_temperature_utd": 0.0,
            "inner_primary_rollout_fraction": 0.0,
            "inner_explorer_rollout_fraction": 0.0,
            "inner_primary_td_error_abs_count": 0.0,
            "inner_explorer_td_error_abs_count": 0.0,
            "inner_explorer_critic_primary_td_error_abs_count": 0.0,
            "inner_explorer_critic_explorer_td_error_abs_count": 0.0,
        }
        if getattr(self.cfg, "inner_outer_replay_fraction", 0.0) > 0:
            replay = getattr(self, "outer_replay_buffer", None)
            metrics.update(
                inner_outer_replay_fraction=0.0,
                inner_outer_replay_available=float(
                    replay is not None and replay.num_sampleable_transitions > 0
                ),
            )
        metrics.update(self._compile_fallback_metrics())
        return metrics

    def _act_none(
        self,
        root_z,
        *,
        eval_mode,
        start,
        return_behavior_policy=False,
    ):
        capture_behavior = bool(return_behavior_policy and not eval_mode)
        executed = self._execute_policy(
            root_z,
            self._actor_base,
            eval_mode=eval_mode,
            inner_bounds=False,
            return_info=capture_behavior,
        )
        if capture_behavior:
            action, execution_info = executed
            behavior_policy = {
                "pre_tanh_mean": execution_info["pre_tanh_mean"][0].detach(),
                "log_std": execution_info["log_std"][0].detach(),
            }
            if getattr(self.cfg, "store_behavior_pre_tanh_action", False):
                behavior_policy["pre_tanh_action"] = execution_info["pre_tanh_action"][0].detach()
        else:
            action = executed
            behavior_policy = None
        metrics = self._base_metrics(active=False)
        metrics["inner_policy_evaluations"] = 1.0
        if return_behavior_policy:
            return action[0], metrics, [], behavior_policy
        return action[0], metrics, []

    def _act_rl(
        self,
        root_z,
        *,
        t0,
        eval_mode,
        start,
        return_behavior_policy=False,
    ):
        cfg, state = self.cfg, self.state
        setup_start = self._timer_start()
        # LoRA adapter initialization uses ordinary PyTorch initializers; fork
        # it onto the private optimization stream so act() cannot advance the
        # outer learner's global RNG.
        temperature_uninitialized = state.log_alpha is None
        with self.rng.fork("initialization"):
            self._prepare_workspace(t0=t0)
        self._timer_stop("inner_setup_seconds", setup_start)
        root_entropy_initial = root_entropy_noise = None
        if (self._collect_diagnostics and cfg.inner_operator == "sac"
                and not self._materialized_explorer_active
                and int(getattr(cfg, "inner_root_entropy_samples", 0)) > 0):
            diagnostic_start = self._timer_start()
            root_entropy_initial, root_entropy_noise = self._root_entropy_samples(
                root_z, state.actor
            )
            self._timer_stop("inner_diagnostic_seconds", diagnostic_start)
        actor_loss_scale = None
        actor_loss_scale_outer = None
        actor_loss_scale_initial = None
        if self._sac_actor_loss_scale_enabled:
            # Start from the outer estimator without sharing its storage. The
            # default freezes this scale for the action; per-update mode commits
            # each successful actor kernel's proposal only to this local copy.
            actor_loss_scale_outer = self._critic_owner.actor_loss_scale.detach().clone()
            actor_loss_scale = self._initial_actor_loss_scale(actor_loss_scale_outer)
            actor_loss_scale_initial = actor_loss_scale.clone()
        alpha_initial = self.alpha.detach().clone()
        temperature_lifetime_steps_initial = state.temperature_lifetime_steps
        temperature_optimizer_step_initial = self._temperature_optimizer_step()
        trace = self._active_trace
        if trace is not None:
            trace.record("initial", state, (
                {"tdambi_entropy_coef": float(cfg.tdambi_entropy_coef)}
                if cfg.inner_operator == "tdambi" else {"alpha": alpha_initial}
            ))
            trace.capture_actor(self, state.actor)
            if trace.probes:
                trace.probe(self, root_z, state.actor)
        explorer_alpha_initial = (
            self.explorer_alpha.detach().clone()
            if self._explorer_mode == "separate_critics"
            else root_z.new_zeros(())
        )
        allocations = None
        if not self._uses_canonical_schedule:
            allocations = {
                "critic": allocate_across_rounds(
                    cfg.inner_critic_updates_per_action, cfg.inner_rounds
                ),
                "actor": allocate_across_rounds(
                    cfg.inner_actor_updates_per_action, cfg.inner_rounds
                ),
                "temperature": allocate_across_rounds(
                    cfg.inner_temperature_updates_per_action, cfg.inner_rounds
                ),
            }
        all_lengths, reward_sums, discounted_rewards, terminated = [], [], [], []
        transition_rewards_by_source = []
        transition_terminated_by_source = []
        transition_sources = []
        update_history = []
        update_slots = 0
        requested_update_slots = 0
        collected_transition_count = 0
        interval_updates_requested = 0
        for round_index in range(int(cfg.inner_rounds)):
            if trace is not None:
                trace.round_index = round_index + 1
            for rollout in self._collection_chunks(root_z):
                if trace is not None:
                    trace.record("collection", state, {
                        "collection_transitions": rollout["transition_count"],
                        **({"collection_rollout_step": rollout["rollout_step"]}
                           if "rollout_step" in rollout else {}),
                        "collection_reward_sum_mean": rollout["reward_sums"].float().mean(),
                        "collection_discounted_reward_mean": rollout["discounted_rewards"].float().mean(),
                    })
                update_start = self._timer_start()
                scheduled_update_count = None
                if self._uses_steps_per_update:
                    collected_transition_count += int(rollout["transition_count"])
                    cumulative_updates = updates_for_transitions(
                        collected_transition_count, cfg.inner_steps_per_update
                    )
                    scheduled_update_count = cumulative_updates - interval_updates_requested
                    interval_updates_requested = cumulative_updates
                if self._uses_canonical_schedule:
                    if self._explorer_active or self._uses_component_update_schedule:
                        if self._explorer_active:
                            round_metrics = self._run_two_policy_component_updates(
                                realized_transition_count=rollout["transition_count"],
                                scheduled_update_count=scheduled_update_count,
                                actor_loss_scale=actor_loss_scale
                            )
                            # The realized history length is the exact number of
                            # critic-first + actor-phase slots actually requested,
                            # including episodic canonical-auto compaction.
                            requested_update_slots += len(round_metrics)
                        else:
                            critic_count = int(cfg.inner_critic_updates_per_round)
                            actor_count = int(cfg.inner_actor_updates_per_round)
                            round_metrics = self._run_component_update_counts(
                                critic_count=critic_count,
                                actor_count=actor_count,
                                actor_loss_scale=actor_loss_scale,
                            )
                            requested_update_slots += critic_count + actor_count
                    else:
                        configured_updates = cfg.inner_updates_per_round
                        if scheduled_update_count is not None:
                            round_updates = scheduled_update_count
                        elif configured_updates == "auto":
                            # Episodic branches may terminate before H; UTD=1 tracks
                            # transitions actually appended during this collection.
                            round_updates = int(rollout["transition_count"])
                        else:
                            round_updates = int(configured_updates)
                        round_metrics = self._run_update_counts(
                            critic_count=(
                                round_updates
                                if cfg.inner_critic_adaptation != "frozen"
                                else 0
                            ),
                            actor_count=(
                                round_updates
                                if cfg.inner_actor_adaptation != "frozen"
                                else 0
                            ),
                            temperature_count=(
                                round_updates
                                if cfg.inner_operator == "sac"
                                and cfg.inner_temperature_mode == "auto"
                                else 0
                            ),
                            actor_loss_scale=actor_loss_scale,
                        )
                        requested_update_slots += round_updates
                else:
                    round_metrics = self._run_updates(
                        round_index,
                        allocations,
                        actor_loss_scale=actor_loss_scale,
                    )
                    requested_update_slots += max(
                        allocations["critic"][round_index],
                        allocations["actor"][round_index],
                        allocations["temperature"][round_index],
                    )
                self._timer_stop("inner_update_seconds", update_start)
                update_history.extend(round_metrics)
                update_slots += len(round_metrics)
            all_lengths.append(rollout["lengths"])
            reward_sums.append(rollout["reward_sums"])
            discounted_rewards.append(rollout["discounted_rewards"])
            terminated.append(rollout["terminated"])
            if "sources" in rollout:
                transition_rewards_by_source.append(rollout["transition_rewards"])
                transition_terminated_by_source.append(
                    rollout["transition_terminated"]
                )
                transition_sources.append(rollout["transition_sources"])

            if trace is not None:
                trace.capture_actor(self, state.actor)
                if trace.probes:
                    trace.probe(self, root_z, state.actor)

        execution_start = self._timer_start()
        capture_behavior = bool(return_behavior_policy and not eval_mode)
        selector_metrics = {}
        selected_policy = state.actor
        if self._materialized_explorer_active:
            executed, selector_metrics, selected_policy = self._execute_two_policy(
                root_z,
                eval_mode=eval_mode,
                return_info=capture_behavior,
            )
        else:
            if self._parameter_noise_active:
                selector_metrics["inner_selector_primary_wins"] = 1.0
            executed = self._execute_policy(
                root_z,
                state.actor,
                eval_mode=eval_mode,
                return_info=capture_behavior,
            )
        if capture_behavior:
            action, execution_info = executed
            behavior_policy = {
                "pre_tanh_mean": execution_info["pre_tanh_mean"][0].detach(),
                "log_std": execution_info["log_std"][0].detach(),
            }
            if getattr(self.cfg, "store_behavior_pre_tanh_action", False):
                behavior_policy["pre_tanh_action"] = execution_info["pre_tanh_action"][0].detach()
        else:
            action = executed
            behavior_policy = None
        self._timer_stop("inner_execution_seconds", execution_start)
        if self._collect_diagnostics:
            diagnostic_start = self._timer_start()
            diagnostic_metrics = self._diagnostics(root_z, selected_policy)
            if root_entropy_initial is not None:
                root_entropy_final, _ = self._root_entropy_samples(
                    root_z, selected_policy, root_entropy_noise
                )
                diagnostic_metrics.update(self._root_entropy_metrics(
                    root_entropy_initial, root_entropy_final
                ))
            self._timer_stop("inner_diagnostic_seconds", diagnostic_start)
        else:
            diagnostic_metrics = {}

        reward_stats = self._stats(reward_sums)
        discounted_stats = self._stats(discounted_rewards)
        length_stats = self._stats(all_lengths)
        length_values = torch.cat(all_lengths, dim=0) if all_lengths else root_z.new_empty(0)
        terminated_values = (
            torch.cat(terminated, dim=0) if terminated else root_z.new_empty(0)
        )
        source_transition_reward_values = (
            torch.cat(transition_rewards_by_source, dim=0)
            if transition_rewards_by_source
            else root_z.new_empty(0)
        )
        source_transition_terminated_values = (
            torch.cat(transition_terminated_by_source, dim=0)
            if transition_terminated_by_source
            else torch.empty(0, dtype=torch.bool, device=self.device)
        )
        transition_source_values = (
            torch.cat(transition_sources, dim=0)
            if transition_sources
            else torch.empty(0, dtype=torch.uint8, device=self.device)
        )
        termination_stats = self._stats(terminated_values.float())
        rollout_count = int(length_values.numel())
        realized_model_steps = length_values.sum()
        nominal_model_steps = float(
            cfg.inner_rounds
            * cfg.inner_rollouts_per_round
            * cfg.inner_rollout_horizon
        )
        utd_denominator = realized_model_steps.clamp_min(1)
        alpha_final = self.alpha.detach().clone()
        explorer_alpha_final = (
            self.explorer_alpha.detach().clone()
            if self._explorer_mode == "separate_critics"
            else root_z.new_zeros(())
        )
        metrics = self._base_metrics(active=True)
        metrics.update(
            inner_rounds=float(cfg.inner_rounds),
            inner_iterations=float(cfg.inner_rounds),
            inner_rollouts=float(rollout_count),
            inner_requested_rollouts=float(
                cfg.inner_rounds * cfg.inner_rollouts_per_round
            ),
            inner_rollout_count=float(rollout_count),
            inner_steps=realized_model_steps,
            inner_model_steps=realized_model_steps,
            inner_nominal_model_steps=nominal_model_steps,
            inner_realized_model_steps=realized_model_steps,
            inner_updates=float(update_slots),
            inner_update_slots=float(update_slots),
            inner_requested_update_slots=float(requested_update_slots),
            inner_updates_per_round_realized=(
                float(update_slots) / float(cfg.inner_rounds)
                if cfg.inner_rounds
                else 0.0
            ),
            inner_critic_utd=(
                torch.full((), float(state.critic_steps), device=self.device)
                / utd_denominator
            ),
            inner_actor_utd=(
                torch.full((), float(state.actor_steps), device=self.device)
                / utd_denominator
            ),
            inner_temperature_utd=(
                torch.full((), float(state.temperature_steps), device=self.device)
                / utd_denominator
            ),
            inner_critic_optimizer_steps=float(state.critic_steps),
            inner_actor_optimizer_steps=float(state.actor_steps),
            inner_temperature_optimizer_steps=float(state.temperature_steps),
            inner_temperature_updates_per_actor=float(
                getattr(cfg, "inner_temperature_updates_per_actor", 1)
            ),
            inner_temperature_optimizer_step_initial=temperature_optimizer_step_initial,
            inner_temperature_optimizer_step_final=self._temperature_optimizer_step(),
            inner_temperature_lifetime_steps_initial=float(temperature_lifetime_steps_initial),
            inner_temperature_lifetime_steps_final=float(state.temperature_lifetime_steps),
            inner_temperature_episode_reset=float(
                t0 and str(cfg.inner_temperature_scope) in {"action", "episode"}
            ),
            inner_temperature_chain_reset=float(
                temperature_uninitialized and str(cfg.inner_temperature_scope) == "run"
            ),
            inner_target_updates=float(state.target_steps),
            inner_critic_target_updates=float(state.critic_target_steps),
            inner_actor_target_updates=float(state.actor_target_steps),
            inner_policy_evaluations=float(state.policy_evaluations),
            inner_q_evaluations=float(state.q_evaluations),
            inner_replay_draws=(
                state.replay_draws if self._retrace_enabled else float(state.replay_draws)
            ),
            inner_buffer_size=float(state.replay.size),
            inner_buffer_capacity=float(state.replay.capacity),
            inner_buffer_fill_ratio=float(state.replay.size / state.replay.capacity),
            inner_return_mean=reward_stats[0],
            inner_return_std=reward_stats[1],
            inner_return_min=reward_stats[2],
            inner_return_max=reward_stats[3],
            inner_behavior_reward_sum_mean=reward_stats[0],
            inner_behavior_reward_sum_std=reward_stats[1],
            inner_behavior_reward_sum_min=reward_stats[2],
            inner_behavior_reward_sum_max=reward_stats[3],
            inner_behavior_discounted_reward_mean=discounted_stats[0],
            inner_behavior_discounted_reward_std=discounted_stats[1],
            inner_behavior_discounted_reward_min=discounted_stats[2],
            inner_behavior_discounted_reward_max=discounted_stats[3],
            inner_rollout_len_mean=length_stats[0],
            inner_rollout_len_std=length_stats[1],
            inner_rollout_len_min=length_stats[2],
            inner_rollout_len_max=length_stats[3],
            inner_termination_rate=(
                termination_stats[0]
            ),
            inner_termination_rate_std=termination_stats[1],
            inner_termination_rate_min=termination_stats[2],
            inner_termination_rate_max=termination_stats[3],
            inner_alpha=alpha_final.mean(),
            inner_alpha_initial=alpha_initial.mean(),
            inner_alpha_final=alpha_final.mean(),
            inner_alpha_delta=(alpha_final - alpha_initial).mean(),
            inner_actor_trainable_params=float(state.actor_trainable_count),
            inner_critic_trainable_params=float(state.critic_trainable_count),
            inner_temperature_trainable_params=float(
                state.log_alpha.numel() if state.log_alpha is not None else 0
            ),
            inner_primary_rollouts=float(state.primary_rollouts),
            inner_explorer_rollouts=float(state.explorer_rollouts),
            inner_primary_transitions=float(state.primary_transitions),
            inner_explorer_transitions=float(state.explorer_transitions),
            inner_optimization_model_steps=realized_model_steps,
            inner_explorer_actor_optimizer_steps=float(
                state.explorer_actor_steps
            ),
            inner_explorer_critic_optimizer_steps=float(
                state.explorer_critic_steps
            ),
            inner_explorer_temperature_optimizer_steps=float(
                state.explorer_temperature_steps
            ),
            inner_explorer_critic_target_updates=float(
                state.explorer_critic_target_steps
            ),
            inner_explorer_target_updates=float(
                state.explorer_critic_target_steps
            ),
            inner_explorer_actor_trainable_params=float(
                state.explorer_actor_trainable_count
            ),
            inner_explorer_critic_trainable_params=float(
                state.explorer_critic_trainable_count
            ),
            inner_explorer_temperature_trainable_params=float(
                state.explorer_log_alpha.numel()
                if state.explorer_log_alpha is not None
                else 0
            ),
            inner_explorer_alpha=explorer_alpha_final.mean(),
            inner_explorer_alpha_initial=explorer_alpha_initial.mean(),
            inner_explorer_alpha_final=explorer_alpha_final.mean(),
            inner_explorer_alpha_delta=(
                explorer_alpha_final - explorer_alpha_initial
            ).mean(),
            inner_explorer_actor_utd=(
                torch.full(
                    (), float(state.explorer_actor_steps), device=self.device
                )
                / utd_denominator
            ),
            inner_explorer_critic_utd=(
                torch.full(
                    (), float(state.explorer_critic_steps), device=self.device
                )
                / utd_denominator
            ),
            inner_explorer_temperature_utd=(
                torch.full(
                    (), float(state.explorer_temperature_steps), device=self.device
                )
                / utd_denominator
            ),
            inner_primary_rollout_fraction=(
                float(state.primary_rollouts) / float(max(1, rollout_count))
            ),
            inner_explorer_rollout_fraction=(
                float(state.explorer_rollouts) / float(max(1, rollout_count))
            ),
        )
        metrics.update(selector_metrics)
        if self._explorer_active:
            replay_sources = state.replay.source[: state.replay.size].float()
            explorer_replay_fraction = (
                replay_sources.mean() if replay_sources.numel() else root_z.new_zeros(())
            )
            metrics["inner_explorer_replay_fraction"] = explorer_replay_fraction
            metrics["inner_primary_replay_fraction"] = 1.0 - explorer_replay_fraction
            for source_value, source_name in ((0, "primary"), (1, "explorer")):
                selected_rewards = source_transition_reward_values[
                    transition_source_values == source_value
                ]
                selected_terminated = source_transition_terminated_values[
                    transition_source_values == source_value
                ]
                reward_source_stats = self._stats(selected_rewards)
                termination_source_stats = self._stats(selected_terminated.float())
                for suffix, value in zip(
                    ("mean", "std", "min", "max"), reward_source_stats
                ):
                    metrics[f"inner_{source_name}_reward_{suffix}"] = value
                for suffix, value in zip(
                    ("mean", "std", "min", "max"), termination_source_stats
                ):
                    metrics[
                        f"inner_{source_name}_termination_rate_{suffix}"
                    ] = value
                metrics[f"inner_{source_name}_termination_rate"] = (
                    termination_source_stats[0]
                )

        metrics.update(self._parameter_noise_metrics())
        if actor_loss_scale is not None:
            metrics["inner_actor_loss_scale"] = actor_loss_scale.reshape(())
            metrics["inner_effective_alpha"] = alpha_final.mean()
            metrics["inner_actor_loss_scale_outer"] = actor_loss_scale_outer.reshape(())
            metrics["inner_actor_loss_scale_initial"] = actor_loss_scale_initial.reshape(())
            metrics["inner_actor_loss_scale_initial_over_outer"] = (
                actor_loss_scale_initial / actor_loss_scale_outer
            ).reshape(())
            metrics["inner_actor_loss_scale_final"] = actor_loss_scale.detach().clone().reshape(())
            metrics["inner_actor_loss_scale_final_over_outer"] = (
                actor_loss_scale / actor_loss_scale_outer
            ).detach().reshape(())
        if self._collect_diagnostics and state.sampled_ids:
            sampled = torch.cat(state.sampled_ids)
            metrics["inner_replay_unique_fraction"] = (
                sampled.unique().numel() / sampled.numel()
            )
        if state.sampled_sources:
            sampled_sources = torch.cat(state.sampled_sources).reshape(-1)
            total_samples = int(sampled_sources.numel())
            primary_samples = (sampled_sources == 0).sum()
            explorer_samples = (sampled_sources == 1).sum()
            metrics["inner_primary_replay_samples"] = primary_samples
            metrics["inner_explorer_replay_samples"] = explorer_samples
            metrics["inner_primary_replay_sample_fraction"] = (
                primary_samples.float() / float(max(1, total_samples))
            )
            metrics["inner_explorer_replay_sample_fraction"] = (
                explorer_samples.float() / float(max(1, total_samples))
            )
        metrics.update(self._average_update_metrics(update_history))
        if self._retrace_enabled:
            for name in ("retrace_trajectory_draws", "retrace_critic_rows"):
                metrics[f"inner_{name}"] = sum(item.get(name, 0.0) for item in update_history)
            metrics["inner_retrace_replay_trajectories"] = state.replay.trajectory_count
            metrics["inner_retrace_effective_capacity"] = state.replay.capacity
            metrics["inner_retrace_requested_capacity"] = state.replay.requested_capacity
        metrics["inner_outer_replay_samples"] = sum(
            (item.get("outer_replay_samples", 0.0) for item in update_history), 0.0
        )
        metrics.update(diagnostic_metrics)
        metrics["inner_total_model_steps"] = (
            metrics["inner_model_steps"]
            + metrics.get("inner_diagnostic_model_steps", 0.0)
            + metrics.get("inner_selector_model_steps", 0.0)
        )
        if self._collect_diagnostics:
            metrics["inner_diagnostics_sampled"] = 1.0
            metrics["inner_diagnostics_sample_count"] = 1.0
            metrics["inner_diagnostics_step"] = float(self.action_index)
        # Counters include the fixed-evaluator calls performed above.
        metrics["inner_policy_evaluations"] = float(state.policy_evaluations)
        metrics["inner_q_evaluations"] = float(state.q_evaluations)
        q_scale = (
            metrics["inner_q_abs_mean"]
            if "inner_q_abs_mean" in metrics
            else metrics.get("inner_fixed_target_q_abs_mean")
        )
        if q_scale is not None:
            q_scale = torch.as_tensor(q_scale, device=self.device)
            metrics["inner_q_abs_mean"] = q_scale
            metrics["inner_alpha_to_abs_q"] = (
                self.alpha.detach().mean() / q_scale.clamp_min(1e-8)
            )
        if cfg.episodic:
            # The agent packs this with the action and scalar metrics in the
            # single unavoidable host transfer at the action boundary.
            lengths_host = length_values.detach()
        else:
            lengths_host = [int(cfg.inner_rollout_horizon)] * rollout_count
        if self._carry_actor_loss_scale and actor_loss_scale is not None:
            # Commit only after a successful solve. Held decisions and ordinary
            # episode resets do not update or discard this run-scoped estimate.
            self._carried_actor_loss_scale = actor_loss_scale.detach().clone()
        if return_behavior_policy:
            return action[0], metrics, lengths_host, behavior_policy
        return action[0], metrics, lengths_host

    @torch.no_grad()
    def _act_mppi(self, root_z, *, t0, eval_mode, start):
        from .mppi import mppi_plan, _model_callbacks

        planner_model = {"model": self.model}
        if self._aux_return_active:
            if self.model.training:
                raise ValueError("MPPI requires model.eval() so critic dropout stays disabled.")
            callbacks = _model_callbacks(self.model)
            callbacks = replace(
                callbacks,
                policy=lambda z, *, generator: self.model.pi_action(
                    z, policy=self._actor_base, generator=generator,
                    **self._actor_options,
                ),
                terminal_policy=lambda z, *, generator: self.model.pi_action(
                    z, policy=self._horizon_actor, generator=generator,
                    **self._horizon_actor_options,
                ),
                terminal_q=lambda z, action, *, reduction, generator: self.model.Q(
                    z, action, qs=self._horizon_critic,
                    reduction=reduction, generator=generator,
                ),
            )
            planner_model = {"callbacks": callbacks}

        iterations = self._mppi_iterations
        scope = str(self.cfg.inner_mppi_warm_start_scope)
        if scope == "action" or (scope == "episode" and t0):
            previous_mean = None
        else:
            previous_mean = self._mppi_prev_mean
        planner_start = self._timer_start()
        with self.rng.fork("mppi") as generator:
            result = mppi_plan(
                **planner_model,
                root_z=root_z,
                horizon=self.cfg.inner_rollout_horizon,
                iterations=iterations,
                num_samples=self.cfg.inner_mppi_num_samples,
                num_elites=self.cfg.inner_mppi_num_elites,
                num_pi_trajs=self.cfg.inner_mppi_num_pi_trajs,
                temperature=self.cfg.inner_mppi_temperature,
                min_std=self.cfg.inner_mppi_min_std,
                max_std=self.cfg.inner_mppi_max_std,
                discount=float(self.agent.discount),
                q_reduction=self.cfg.mppi_terminal_q_reduction,
                termination_threshold=self.cfg.inner_termination_threshold,
                generator=generator,
                previous_mean=previous_mean,
                t0=t0,
                eval_mode=eval_mode,
                materialize_metrics=False,
                eval_action=getattr(self.cfg, "inner_mppi_eval_action", "mean"),
            )
        self._timer_stop("inner_mppi_seconds", planner_start)
        self._mppi_prev_mean = None if scope == "action" else result.next_mean.detach()
        metrics = self._base_metrics(active=True)
        metrics.update(result.metrics)
        metrics.update(
            # ``inner_rounds`` remains a metric alias for one compatibility
            # release; MPPI execution is controlled only by the dedicated key.
            inner_rounds=float(iterations),
            inner_iterations=float(iterations),
            inner_mppi_iterations=float(iterations),
            inner_rollouts=float(
                iterations * self.cfg.inner_mppi_num_samples
                + self.cfg.inner_mppi_num_pi_trajs
            ),
            inner_requested_rollouts=float(
                iterations * self.cfg.inner_mppi_num_samples
                + self.cfg.inner_mppi_num_pi_trajs
            ),
            inner_steps=float(result.model_steps),
            inner_model_steps=float(result.model_steps),
            inner_total_model_steps=float(result.model_steps),
            inner_policy_evaluations=float(
                result.metrics["planner_policy_evaluations"]
            ),
            inner_q_evaluations=float(result.metrics["planner_q_evaluations"]),
        )
        if self._collect_diagnostics:
            diagnostic_start = self._timer_start()
            with torch.no_grad():
                if hasattr(self.model, "pi_action"):
                    outer_action = self.model.pi_action(
                        root_z, deterministic=True,
                        **({"policy": self._actor_base, **self._actor_options}
                           if self._aux_return_active else {}),
                    )
                else:
                    outer_action, _ = self.model.pi(root_z, deterministic=True)
                outer_predictions = self.model.q_predictions(
                    root_z, outer_action,
                    **({"qs": self._horizon_critic} if self._aux_return_active else {"target": True}),
                )
                improved_predictions = self.model.q_predictions(
                    root_z, result.action.unsqueeze(0),
                    **({"qs": self._horizon_critic} if self._aux_return_active else {"target": True}),
                )
                outer_q = self.model.q_backend.reduce(
                    self.model.q_backend.decode(outer_predictions), "mean_all"
                )
                improved_q = self.model.q_backend.reduce(
                    self.model.q_backend.decode(improved_predictions), "mean_all"
                )
            gain = (improved_q - outer_q).mean()
            metrics["inner_fixed_target_q_action_gain"] = gain
            metrics["inner_outer_q_gain"] = gain
            metrics["inner_fixed_target_q_outer"] = outer_q.mean()
            metrics["inner_fixed_target_q_improved"] = improved_q.mean()
            q_scale = torch.stack(
                (outer_q.abs().mean(), improved_q.abs().mean())
            ).mean()
            metrics["inner_fixed_target_q_abs_mean"] = q_scale
            metrics["inner_fixed_evaluator_alpha"] = self._actor_owner.alpha.detach().mean()
            metrics["inner_q_abs_mean"] = q_scale
            metrics["inner_alpha_to_abs_q"] = (
                self._actor_owner.alpha.detach().mean() / q_scale.clamp_min(1e-8)
            )
            proposal_action = result.next_mean[0].clamp(-1.0, 1.0).unsqueeze(0)
            proposal_delta = torch.linalg.vector_norm(
                proposal_action - outer_action, dim=-1
            ).mean()
            metrics["inner_proposal_mean_delta_l2"] = proposal_delta
            metrics["inner_policy_mean_delta_l2"] = proposal_delta
            if self.cfg.q_representation == "distributional":
                probabilities = torch.softmax(
                    torch.cat((outer_predictions, improved_predictions), dim=1),
                    dim=-1,
                )
                metrics["inner_distributional_q_entropy"] = -(
                    probabilities * probabilities.clamp_min(1e-12).log()
                ).sum(dim=-1).mean()
                metrics["inner_distributional_q_edge_mass"] = (
                    probabilities[..., 0] + probabilities[..., -1]
                ).mean()
            metrics["inner_policy_evaluations"] += 1.0
            metrics["inner_q_evaluations"] += 2.0
            metrics["inner_diagnostics_sampled"] = 1.0
            metrics["inner_diagnostics_sample_count"] = 1.0
            metrics["inner_diagnostics_step"] = float(self.action_index)
            self._timer_stop("inner_diagnostic_seconds", diagnostic_start)
        candidate_lengths = [int(self.cfg.inner_rollout_horizon)] * int(
            iterations * self.cfg.inner_mppi_num_samples
        )
        policy_lengths = [max(0, int(self.cfg.inner_rollout_horizon) - 1)] * int(
            self.cfg.inner_mppi_num_pi_trajs
        )
        return result.action, metrics, candidate_lengths + policy_lengths

    @torch.no_grad()
    def _apply_control_prior_writeback(self):
        """Assimilate final action-local SAC weights into online outer priors."""

        state, cfg = self.state, self.cfg
        actor_coef = float(cfg.inner_actor_writeback_coef)
        critic_coef = float(cfg.inner_critic_writeback_coef)
        applied = {
            "inner_actor_writeback_coef": actor_coef,
            "inner_critic_writeback_coef": critic_coef,
            "inner_actor_writeback_applied": 0.0,
            "inner_critic_writeback_applied": 0.0,
        }
        if actor_coef > 0.0 and state.actor is None:
            raise RuntimeError(
                "Actor prior write-back requires a live adapted inner actor."
            )
        if critic_coef > 0.0 and state.critic is None:
            raise RuntimeError(
                "Critic prior write-back requires a live adapted inner critic."
            )

        # Preflight both components before either mutation so an invalid joint
        # request cannot leave only one persistent prior written back.
        if actor_coef > 0.0:
            polyak_update(state.actor, self._actor_base, actor_coef)
            applied["inner_actor_writeback_applied"] = 1.0
        if critic_coef > 0.0:
            # Deliberately update only the online value prior. The persistent
            # target critic retains its ordinary real-update EMA cadence.
            polyak_update(state.critic, self._critic_base, critic_coef)
            applied["inner_critic_writeback_applied"] = 1.0
        return applied

    def _act_held(self, root_z, *, eval_mode, return_behavior_policy=False):
        """Evaluate the retained actor once, without touching learner state."""
        capture_behavior = bool(return_behavior_policy and not eval_mode)
        policy_evaluations = self.state.policy_evaluations
        try:
            executed = self._execute_policy(
                root_z, self._held_actor, eval_mode=eval_mode,
                inner_bounds=True, return_info=capture_behavior,
            )
        finally:
            self.state.policy_evaluations = policy_evaluations
        if capture_behavior:
            action, execution_info = executed
            behavior_policy = {
                "pre_tanh_mean": execution_info["pre_tanh_mean"][0].detach(),
                "log_std": execution_info["log_std"][0].detach(),
            }
            if getattr(self.cfg, "store_behavior_pre_tanh_action", False):
                behavior_policy["pre_tanh_action"] = execution_info["pre_tanh_action"][0].detach()
        else:
            action, behavior_policy = executed, None
        # Only measured work counters belong to a held action. In particular,
        # absent losses, alpha updates and value probes are not zero samples.
        work_keys = {
            "inner_active", "inner_actions", "inner_model_steps_budget",
            "inner_steps", "inner_model_steps", "inner_total_model_steps",
            "inner_nominal_model_steps", "inner_realized_model_steps",
            "inner_rounds", "inner_iterations", "inner_mppi_iterations",
            "inner_requested_rollouts", "inner_rollouts", "inner_updates",
            "inner_update_slots", "inner_requested_update_slots",
            "inner_critic_optimizer_steps", "inner_actor_optimizer_steps",
            "inner_temperature_optimizer_steps", "inner_target_updates",
            "inner_critic_target_updates", "inner_actor_target_updates",
            "inner_policy_evaluations", "inner_q_evaluations", "inner_replay_draws",
            "inner_buffer_size", "inner_outer_replay_samples",
            "inner_diagnostics_sampled", "inner_diagnostics_sample_count",
            "inner_primary_rollouts", "inner_explorer_rollouts",
            "inner_primary_transitions", "inner_explorer_transitions",
            "inner_primary_replay_samples", "inner_explorer_replay_samples",
            "inner_optimization_model_steps", "inner_selector_model_steps",
        }
        metrics = dict.fromkeys(work_keys, 0.0)
        metrics.update(inner_actions=1.0, inner_policy_evaluations=float(root_z.shape[0]))
        if self._critic_bernoulli_p > 0:
            metrics.update(inner_critic_bernoulli_p=self._critic_bernoulli_p,
                           inner_critic_bernoulli_applied=0.0)
        if self._active_trace is not None:
            self._active_trace.record("held", InnerWorkspace(), {})
        if return_behavior_policy:
            return action[0], metrics, [], behavior_policy
        return action[0], metrics, []

    def act(
        self,
        root_z,
        *,
        t0=False,
        eval_mode=False,
        collect_diagnostics=True,
        return_behavior_policy=False,
        apply_inner_writeback=False,
        trace=None,
    ):
        graph = bool(getattr(self.cfg, "inner_cuda_graph", False)) and not self._whole_graph_worker
        if graph:
            from .whole_inner_graph import validate_training_graph, training_graph_act
            validate_training_graph(self, frozen_mean_evaluation=eval_mode)
            if not eval_mode and not collect_diagnostics and trace is None:
                return training_graph_act(
                    self, root_z, return_behavior_policy=return_behavior_policy,
                )
        try:
            self.prepare_control(t0=t0, eval_mode=eval_mode)
            result = self._act_with_trace(
                root_z, t0=t0, eval_mode=eval_mode,
                collect_diagnostics=collect_diagnostics,
                return_behavior_policy=return_behavior_policy,
                apply_inner_writeback=apply_inner_writeback, trace=trace,
            )
        except BaseException:
            self.abort_control()
            raise
        self._control_prepared = None
        if graph:
            result[1]["inner_cuda_graph_used"] = 0.0
        return result

    def _act_with_trace(
        self,
        root_z,
        *,
        t0=False,
        eval_mode=False,
        collect_diagnostics=True,
        return_behavior_policy=False,
        apply_inner_writeback=False,
        trace=None,
    ):
        """Run an action with an optional single-use observational recorder."""
        if trace is not None:
            from .inner_trace import InnerActionTrace

            if not isinstance(trace, InnerActionTrace):
                raise TypeError("trace must be an InnerActionTrace.")
            if self._active_trace is not None:
                raise RuntimeError("Inner action tracing is not reentrant.")
            operator = str(self.cfg.inner_operator)
            if operator not in {"none", "sac", "td3", "tdambi"} or self._explorer_active:
                raise ValueError(
                    "Inner tracing supports single-policy none/SAC/TD3/TDAMBI configurations."
                )
            if trace.probes and operator == "td3":
                raise ValueError(
                    "Fixed-noise trace probes require SAC or no inner optimization."
                )
            if trace.probes and self._horizon_conditioning_horizon is not None:
                if trace.probe_mode != "outer_tail":
                    raise ValueError("Horizon conditioning requires probe_mode='outer_tail'.")
                if trace.probe_horizon != self._horizon_conditioning_horizon:
                    raise ValueError("Conditioned probe horizon must match inner_rollout_horizon.")
            if self._aux_return_active:
                auxiliary_tail = self.cfg.inner_horizon_critic_source == "aux_return"
                trace.begin(value_routing={
                    **source_metadata(self.cfg),
                    "aux_return_mode": self.cfg.aux_return_mode,
                    "horizon_critic_continuation_actor": (
                        "return_actor" if auxiliary_tail and self.cfg.aux_return_mode == "return_actor" else "sac"
                    ),
                    "horizon_critic_target": "reward_only" if auxiliary_tail else self.cfg.outer_critic_target,
                    "terminal_entropy_bonus": False,
                })
            else:
                trace.begin()
        self._active_trace = trace
        try:
            return self._act(
                root_z, t0=t0, eval_mode=eval_mode,
                collect_diagnostics=collect_diagnostics,
                return_behavior_policy=return_behavior_policy,
                apply_inner_writeback=apply_inner_writeback,
            )
        except BaseException:
            self._clear_critic_transfer()
            if trace is not None:
                trace.abort()
            raise
        finally:
            self._active_trace = None

    def _act(
        self,
        root_z,
        *,
        t0=False,
        eval_mode=False,
        collect_diagnostics=True,
        return_behavior_policy=False,
        apply_inner_writeback=False,
    ):
        cadence_active = self._solve_interval > 1
        held = cadence_active and self._control_prepared[2]
        if not cadence_active:
            self._pending_timers = {}
        start = self._timer_start()
        self.action_index += 1
        self._collect_diagnostics = bool(collect_diagnostics)
        if self._critic_bernoulli_p > 0:
            if t0 or self._critic_transfer_eval_mode != bool(eval_mode):
                self._clear_critic_transfer()
            self._critic_transfer_eval_mode = bool(eval_mode)
        with self.rng.action_fork():
            operator = str(self.cfg.inner_operator)
            inactive = operator == "none" or (
                operator == "mppi"
                and self._mppi_iterations == 0
            ) or (
                operator in {"sac", "td3", "tdambi"}
                and int(self.cfg.inner_rounds) == 0
            )
            if held:
                result = self._act_held(
                    root_z, eval_mode=eval_mode,
                    return_behavior_policy=return_behavior_policy,
                )
                if return_behavior_policy:
                    action, metrics, lengths, behavior_policy = result
                else:
                    action, metrics, lengths = result
            elif inactive:
                if self._active_trace is not None:
                    self._active_trace.record(
                        "initial", self.state,
                        ({"tdambi_entropy_coef": float(self.cfg.tdambi_entropy_coef)}
                         if operator == "tdambi" else {"alpha": self._actor_owner.alpha.detach()})
                    )
                    self._active_trace.capture_actor(self, self._actor_base, inner=False)
                    if self._active_trace.probes:
                        self._active_trace.probe(
                            self, root_z, self._actor_base, inner=False
                        )
                result = self._act_none(
                    root_z,
                    eval_mode=eval_mode,
                    start=start,
                    return_behavior_policy=return_behavior_policy,
                )
                if return_behavior_policy:
                    action, metrics, lengths, behavior_policy = result
                else:
                    action, metrics, lengths = result
            elif operator == "mppi":
                action, metrics, lengths = self._act_mppi(
                    root_z, t0=t0, eval_mode=eval_mode, start=start
                )
            else:
                result = self._act_rl(
                    root_z,
                    t0=t0,
                    eval_mode=eval_mode,
                    start=start,
                    return_behavior_policy=return_behavior_policy,
                )
                if return_behavior_policy:
                    action, metrics, lengths, behavior_policy = result
                else:
                    action, metrics, lengths = result

                writeback_active = bool(
                    self.cfg.inner_actor_writeback_coef > 0.0
                    or self.cfg.inner_critic_writeback_coef > 0.0
                )
                if writeback_active:
                    metrics.update(
                        {
                            "inner_actor_writeback_coef": float(
                                self.cfg.inner_actor_writeback_coef
                            ),
                            "inner_critic_writeback_coef": float(
                                self.cfg.inner_critic_writeback_coef
                            ),
                            "inner_actor_writeback_applied": 0.0,
                            "inner_critic_writeback_applied": 0.0,
                        }
                    )
                    if bool(apply_inner_writeback) and not bool(eval_mode):
                        metrics.update(self._apply_control_prior_writeback())

            if operator == "tdambi":
                metrics = {
                    key: value for key, value in metrics.items()
                    if "alpha" not in key and "soft_j" not in key
                    and key != "inner_target_entropy"
                }
                metrics["inner_tdambi_entropy_coef"] = float(self.cfg.tdambi_entropy_coef)
                metrics["inner_tdambi_scale_from_checkpoint"] = float(
                    getattr(self.agent, "tdambi_scale_source", "first_collection_calibration")
                    == "checkpoint"
                )
                if self.state.tdambi_scale_initial is not None:
                    metrics["inner_tdambi_q_scale_initial"] = (
                        self.state.tdambi_scale_initial.detach().clone().reshape(())
                    )
                count = self.state.tdambi_calibration_samples
                metrics["inner_tdambi_calibration_samples"] = float(count)
                metrics["inner_tdambi_calibration_policy_evaluations"] = float(count)
                metrics["inner_tdambi_calibration_q_evaluations"] = float(count)
                if self.state.tdambi_scale_initialized:
                    metrics["inner_tdambi_q_scale_final"] = self.state.tdambi_scale.detach().clone().reshape(())

            if cadence_active:
                if not held:
                    self._snapshot_held_actor()
                decision = self._episode_decision_index
                metrics.update(
                    inner_solve_performed=float(not held),
                    inner_policy_held=float(held),
                    inner_solve_interval=float(self._solve_interval),
                    inner_solve_index=float(decision // self._solve_interval),
                    inner_action_age=float(decision % self._solve_interval),
                    inner_episode_decision_index=float(decision),
                )
                self._timer_stop("inner_held_seconds" if held else "inner_solve_seconds", start)
                self._episode_decision_index += 1
            self._timer_stop("inner_action_seconds", start)

            # Refresh after diagnostics/planning, since those calls may be the
            # first invocation that discovers an unsupported compiled critic.
            metrics.update(self._compile_fallback_metrics())

            # Action-scoped tensors are explicitly released after producing
            # the action; episode/run scopes survive by configuration.
            if not held:
                self._clear_expired(t0=False, include_action=True)
            if self._critic_bernoulli_p > 0 and not held:
                self._critic_transfer_ready = bool(not inactive and operator == "sac")
                metrics.update(self._critic_transfer_metrics)
        if return_behavior_policy:
            if operator != "sac":
                behavior_policy = None
            return action, metrics, lengths, behavior_policy
        return action, metrics, lengths
