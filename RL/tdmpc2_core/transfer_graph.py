"""Deterministic, episode-local parameter transfer for frozen mean-action SAC."""

from copy import deepcopy
from numbers import Real

import torch

from .frozen_graph import FrozenGraphController, MeanActionGraph
from .inner_improvement import InnerImprovementEngine
from .whole_inner_graph import _validate_controller_graph


PROTOCOL = "frozen_mean_deterministic_transfer_graph_v1"


def _rho(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("Transfer rho must be a finite number in [0, 1].")
    return float(value)


class _TransferWorker(InnerImprovementEngine):
    """Keep only final online parameters in the existing action pool.

    The ordinary restoration path resets each optimizer, copies the *new*
    online critic to the target, and resets replay and temperature. Override
    only the parameter initialization inside that path. The pool is private
    to this graph and its parameter storage survives all replays.
    """

    def __init__(self, agent, actor_rho, critic_rho):
        super().__init__(agent)
        self._whole_graph_worker = True
        self.rhos = {"actor": _rho(actor_rho), "critic": _rho(critic_rho)}
        if self._initialize_critic_from_outer_target or self.cfg.inner_bootstrap_source != "inner_target":
            raise ValueError("Transfer requires an inner target initialized from the online critic.")
        self.initial_actor = deepcopy(self._actor_base).requires_grad_(False).eval()
        self.initial_critic = deepcopy(self._critic_base).requires_grad_(False).eval()

    @torch.no_grad()
    def _reset_action_component(self, component, module, outer):
        rho = self.rhos[component]
        if rho == 0:
            return super()._reset_action_component(component, module, outer)
        # The pooled module still contains the previous final solution. At
        # episode start both operands are identical, even with rho == 1.
        if rho != 1:
            torch._foreach_lerp_(list(module.parameters()), list(outer.parameters()), 1 - rho)
        for dest, source in zip(module.buffers(), outer.buffers(), strict=True):
            dest.copy_(source)
        module.requires_grad_(True)

    def _prepare_workspace(self, *, t0):
        super()._prepare_workspace(t0=t0)
        # Fixed-address copies are part of capture. The online parameters are
        # overwritten by Adam later in the same replay.
        self.initial_actor.load_state_dict(self.state.actor.state_dict())
        self.initial_critic.load_state_dict(self.state.critic.state_dict())

    @torch.no_grad()
    def clear_donors(self):
        # Restore the actual captured storage, without changing the addresses
        # or rewinding the stream. This also discards compilation/warmup solves.
        for module, prior in ((self._action_pool.actor, self._actor_base),
                              (self._action_pool.critic, self._critic_base)):
            if module is not None:
                module.load_state_dict(prior.state_dict())


class TransferGraphController(FrozenGraphController):
    """Call reset_episode(seed) once, then begin_episode() at each new episode.

    The caller controls the episode boundary explicitly. Repeated act() calls
    keep the isolated graph RNG continuous and use the last adapted donor.
    """

    def __init__(self, model, observation, seed, actor_rho, critic_rho, *, eager_graph=False):
        if not isinstance(eager_graph, bool):
            raise TypeError("eager_graph must be a bool.")
        self.model = model
        self.engine = model.agent.inner_engine
        self.eager_graph = eager_graph
        # Eager kernels still replay a complete CUDA graph. Never silently
        # switch execution modes on compilation or capture failure.
        _validate_controller_graph(
            self.engine, frozen_mean_evaluation=True, compiled=not eager_graph,
        )
        if model.cfg.inner_actor_loss_scale_scope != "action":
            raise ValueError("Transfer requires action-scoped Q normalization.")
        worker = _TransferWorker(model.agent, actor_rho, critic_rho)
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
        self.applied_rhos = (0.0, 0.0)

    def reset_episode(self, seed):
        super().reset_episode(seed)
        self.begin_episode()

    def act(self, root, **kwargs):
        result = super().act(root, **kwargs)
        if self._episode_calls:
            rhos = self.runner.engine.rhos
            self.applied_rhos = (rhos["actor"], rhos["critic"])
        self._episode_calls += 1
        return result

    def snapshot(self):
        """Borrow initial actor/Q and final actor/Q until the next action or reset.

        Read-only. Copy before changing mode or computing diagnostics that might
        mutate the training modules. No extra forwards or random draws occur.
        """
        if not self._episode_calls:
            raise RuntimeError("No completed transfer solve in this episode.")
        worker = self.runner.engine
        pool = worker._action_pool
        return worker.initial_actor, worker.initial_critic, pool.actor, pool.critic
