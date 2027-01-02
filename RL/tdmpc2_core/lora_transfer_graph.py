"""Within-episode transfer of a frozen AMBI learner's previous LoRA critic."""

from copy import deepcopy
from math import isfinite
from numbers import Real

import torch

from .common.lora import update_lora_rl_target_
from .frozen_graph import FrozenGraphController, MeanActionGraph
from .inner_improvement import InnerImprovementEngine
from .whole_inner_graph import _validate_controller_graph


PROTOCOL = "frozen_mean_lora_transfer_graph_v1"
MODES = ("fresh", "adapters", "auxiliary", "full")


def _coefficients(mode, rho):
    if mode not in MODES:
        raise ValueError(f"Expected a LoRA transfer mode in {MODES}.")
    if isinstance(rho, bool) or not isinstance(rho, Real) or not 0 <= rho <= 1:
        raise ValueError("LoRA transfer rho must be a finite number in [0, 1].")
    return (float(rho) if mode in ("adapters", "full") else 0.,
            float(rho) if mode in ("auxiliary", "full") else 0.)


class _LoRATransferWorker(InnerImprovementEngine):
    """Use the previous online solution left in the graph's private action pool."""

    def __init__(self, agent, mode, rho, *, adapter_lr=None):
        super().__init__(agent)
        self._whole_graph_worker = True
        self.rhos = _coefficients(mode, rho)
        if adapter_lr is not None:
            if (isinstance(adapter_lr, bool) or not isinstance(adapter_lr, Real)
                    or not isfinite(adapter_lr) or adapter_lr <= 0):
                raise ValueError("LoRA adapter_lr must be finite and positive.")
            adapter_lr = float(adapter_lr)
        self.adapter_lr = adapter_lr
        for key, value in {
            "inner_critic_adaptation": "lora_rl", "inner_critic_lora_layers": "input_hidden",
            "inner_critic_execution": "packed", "inner_critic_target_initialization": "online",
            "inner_bootstrap_source": "inner_target", "inner_actor_loss_scale_scope": "action",
        }.items():
            if getattr(self.cfg, key) != value:
                raise ValueError(f"LoRA transfer requires {key}={value!r}.")
        # The episode boundary may change between CUDA graph replays.
        self._has_donor = torch.zeros((), device=self.device, dtype=torch.bool)
        self.initial_actor = deepcopy(self._actor_base).requires_grad_(False).eval()
        self.initial_critic = None
        self.dense_initial = deepcopy(self._critic_base).requires_grad_(False).eval()
        self.dense_final = deepcopy(self.dense_initial)

    def _new_optimizer(self, module, component):
        optimizer = super()._new_optimizer(module, component)
        if component == "critic" and self.adapter_lr is not None:
            # Bind the learning rate before graph warmup and capture. Match the
            # actual factors even if the group order changes or decay is zero.
            factors = {id(p) for name, p in module.named_parameters()
                       if name.endswith((".lora_A", ".lora_B"))}
            matches = [group for group in optimizer.param_groups
                       if {id(p) for p in group["params"]} == factors]
            if not factors or len(matches) != 1:
                raise RuntimeError("Expected a dedicated LoRA A/B optimizer group.")
            matches[0]["lr"] = self.adapter_lr
        return optimizer

    @torch.no_grad()
    def _reset_action_component(self, component, module, outer):
        if component != "critic" or not any(self.rhos):
            return super()._reset_action_component(component, module, outer)

        adapter, auxiliary = self.rhos
        donors = []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            factor = name.rsplit(".", 1)[-1]
            is_factor = factor in ("lora_A", "lora_B")
            if (is_factor and adapter) or (not is_factor and auxiliary):
                donors.append((factor, param, param.clone()))

        # Every arm consumes the ordinary fresh A draws in the same order.
        # The caller subsequently resets Adam, replay and temperature and
        # initializes the dense target from these effective online weights.
        super()._reset_action_component(component, module, outer)
        for factor, param, donor in donors:
            if factor == "lora_B":
                # Preserve A and scale only B, giving W_prior + scale * rho * BA.
                donor.mul_(adapter)
            elif factor != "lora_A" and auxiliary != 1:
                donor.lerp_(param, 1 - auxiliary)
            torch.where(self._has_donor, donor, param, out=param)

    def _prepare_workspace(self, *, t0):
        super()._prepare_workspace(t0=t0)
        # Warmup owns all storage. Capture copies the pre-Adam parameters into
        # it before the online modules are mutated in place by the solve.
        if self.initial_critic is None:
            self.initial_critic = deepcopy(self.state.critic).requires_grad_(False).eval()
        self.initial_actor.load_state_dict(self.state.actor.state_dict())
        self.initial_critic.load_state_dict(self.state.critic.state_dict())
        self._has_donor.fill_(True)

    def clear_donors(self):
        self._has_donor.zero_()


class LoRATransferGraphController(FrozenGraphController):
    """Call begin_episode() to forget weights while advancing the same RNG stream."""

    def __init__(self, model, observation, seed, mode, rho=0.5, *, adapter_lr=None):
        self.model = model
        self.engine = model.agent.inner_engine
        _validate_controller_graph(self.engine, frozen_mean_evaluation=True, compiled=False)
        worker = _LoRATransferWorker(model.agent, mode, rho, adapter_lr=adapter_lr)
        with torch.no_grad():
            obs = model._obs_to_tensor(observation).to(model.agent.device).unsqueeze(0)
            root = model.agent.model.encode(obs).detach()
        self.runner = MeanActionGraph(worker, root, seed=seed, warmup=4)
        self.begin_episode()
        self.original_act = self.engine.act
        self.engine.act = self.act

    def begin_episode(self):
        self.runner.engine.clear_donors()
        self._episode_calls = 0
        # Ordered by adapter and auxiliary coefficient, respectively.
        self.applied_rhos = (0., 0.)

    def reset_episode(self, seed):
        super().reset_episode(seed)
        self.begin_episode()

    def act(self, root, **kwargs):
        result = super().act(root, **kwargs)
        if self._episode_calls:
            self.applied_rhos = self.runner.engine.rhos
        self._episode_calls += 1
        return result

    def raw_snapshot(self):
        """Borrow pre/post actor and LoRA modules read-only until the next call."""
        if not self._episode_calls:
            raise RuntimeError("No completed LoRA transfer solve in this episode.")
        worker = self.runner.engine
        pool = worker._action_pool
        return worker.initial_actor, worker.initial_critic, pool.actor, pool.critic

    def snapshot(self):
        """Provide dense effective critics for diagnostic probes outside graph replay."""
        actor, critic, final_actor, final_critic = self.raw_snapshot()
        worker = self.runner.engine
        update_lora_rl_target_(critic, worker.dense_initial, tau=1.)
        update_lora_rl_target_(final_critic, worker.dense_final, tau=1.)
        return actor, worker.dense_initial, final_actor, worker.dense_final
