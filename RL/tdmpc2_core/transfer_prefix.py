"""Borrow matched parameter prefixes of one frozen, eight-round transfer solve."""

from copy import deepcopy

import torch

from .frozen_graph import MeanActionGraph
from .transfer_graph import TransferGraphController, _TransferWorker, _rho
from .whole_inner_graph import _validate_controller_graph


class _PrefixWorker(_TransferWorker):
    """Leave preloaded parameters intact on entry to the captured solve."""

    def __init__(self, agent):
        super().__init__(agent, 1., 1.)
        if self.cfg.inner_rounds != 8 or self._interleaves_updates:
            raise ValueError("Prefixes require eight rounds with round-level collection.")
        self.intermediate = {
            k: (deepcopy(self.initial_actor), deepcopy(self.initial_critic))
            for k in (1, 2, 4)
        }

    def _prepare_workspace(self, *, t0):
        self._round_count = 0
        super()._prepare_workspace(t0=t0)

    def _collect_round(self, root_z):
        # The preceding round's optimizer steps have all completed. Python
        # chooses destinations during warmup/capture. Each graph replay then
        # repeats just the recorded device copies into those same allocations.
        if self._round_count in self.intermediate:
            actor, critic = self.intermediate[self._round_count]
            actor.load_state_dict(self.state.actor.state_dict())
            critic.load_state_dict(self.state.critic.state_dict())
        self._round_count += 1
        return super()._collect_round(root_z)


class PrefixController(TransferGraphController):
    """Replay one eager-kernel CUDA graph, with an optional external donor.

    Call begin_episode() for a fresh solve or load_donor() to choose a start.
    Both preserve the current graph RNG. Without either call the next solve
    retains both final modules at full weight, like the underlying worker.
    """

    def __init__(self, model, observation, seed):
        self.model = model
        self.engine = model.agent.inner_engine
        self.eager_graph = True
        _validate_controller_graph(self.engine, frozen_mean_evaluation=True, compiled=False)
        if model.cfg.inner_actor_loss_scale_scope != "action":
            raise ValueError("Transfer requires action-scoped Q normalization.")
        worker = _PrefixWorker(model.agent)
        with torch.no_grad():
            obs = model._obs_to_tensor(observation).to(model.agent.device).unsqueeze(0)
            root = model.agent.model.encode(obs).detach()
        self.runner = MeanActionGraph(worker, root, seed=seed, warmup=4)
        self.begin_episode()
        self.original_act = self.engine.act
        self.engine.act = self.act

    def begin_episode(self):
        super().begin_episode()
        self._pending_rhos = None

    @torch.no_grad()
    def load_donor(self, actor, critic, actor_rho, critic_rho):
        """Preblend modules or state dicts in place. Zero retention ignores the donor."""
        rhos = (_rho(actor_rho), _rho(critic_rho))
        worker = self.runner.engine
        pool = worker._action_pool
        for module, prior, donor, rho in (
            (pool.actor, worker._actor_base, actor, rhos[0]),
            (pool.critic, worker._critic_base, critic, rhos[1]),
        ):
            if rho == 0:
                module.load_state_dict(prior.state_dict())
            else:
                module.load_state_dict(donor.state_dict() if isinstance(donor, torch.nn.Module) else donor)
                if rho != 1:
                    torch._foreach_lerp_(list(module.parameters()), list(prior.parameters()), 1 - rho)
        # On replay the worker refreshes buffers, target, optimizer and replay
        # through the standard transfer reset while retaining these parameters.
        self._episode_calls = 0
        self._pending_rhos = rhos

    def act(self, root, **kwargs):
        result = super().act(root, **kwargs)
        if self._pending_rhos is not None:
            self.applied_rhos = self._pending_rhos
            self._pending_rhos = None
        return result

    def prefixes(self):
        """Read-only modules valid until the next solve, donor load or reset."""
        actor, critic, final_actor, final_critic = self.snapshot()
        worker = self.runner.engine
        if worker._round_count != 8:
            raise RuntimeError("Expected eight collection rounds in the prefix solve.")
        return {0: (actor, critic), **worker.intermediate, 8: (final_actor, final_critic)}
