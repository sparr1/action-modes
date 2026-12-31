"""Episode-local scalar Bernoulli critic transfer for frozen CUDA graph evaluation."""

import torch

from .common.bernoulli_transfer import reset_critic_with_bernoulli_
from .transfer_graph import TransferGraphController, _rho


class BernoulliController(TransferGraphController):
    """Apply independent scalar masks before each eligible graph replay.

    The graph restores the actor and keeps the already-masked online critic.
    Its normal target, optimizer, replay and temperature resets run afterwards.
    The native graph configuration keeps inner_critic_bernoulli_p at zero.
    Drawing masks outside capture keeps their RNG separate from the graph's
    rollout and learning stream, including during warmup.
    """

    def __init__(self, model, observation, seed, probability, mask_seed):
        self.probability = _rho(probability)
        self.mask_seed = int(mask_seed)
        self._mask_rng = torch.Generator(device=model.agent.device).manual_seed(self.mask_seed)
        self._retentions = []
        super().__init__(model, observation, seed, 0., 1., eager_graph=True)

    def reset_episode(self, seed):
        """Restart an evaluation. Use begin_episode() for consecutive episodes."""
        super().reset_episode(seed)
        self._mask_rng.manual_seed(self.mask_seed)
        self._retentions.clear()

    def mask_rng_state(self):
        """Return a snapshot for independently replaying masks in an audit."""
        return self._mask_rng.get_state()

    def retention_history(self) -> list[float]:
        """Materialize all realized fractions together, including zero at resets."""
        sampled = [x for x in self._retentions if torch.is_tensor(x)]
        if not sampled:
            return list(self._retentions)
        values = iter(torch.stack(sampled).tolist())
        return [next(values) if torch.is_tensor(x) else x for x in self._retentions]

    def act(self, root, **kwargs):
        # Check the frozen controller's public contract before mutating the
        # previous online critic or consuming the independent mask stream.
        if (not kwargs.get("eval_mode") or kwargs.get("collect_diagnostics", True)
                or kwargs.get("trace") is not None or kwargs.get("apply_inner_writeback")
                or kwargs.get("return_behavior_policy")):
            raise ValueError("Bernoulli graph requires frozen mean-action evaluation.")
        template = self.runner.root
        if root.shape != template.shape or root.dtype != template.dtype or root.device != template.device:
            raise ValueError("Bernoulli graph root shape, dtype and device must remain fixed.")
        eligible = self._episode_calls > 0
        retained = 0.
        if eligible:
            worker = self.runner.engine
            retained = reset_critic_with_bernoulli_(
                worker._action_pool.critic, worker._critic_base, self.probability,
                generator=self._mask_rng, measure=True,
            )
        result = super().act(root, **kwargs)
        self.applied_rhos = (0., self.probability if eligible else 0.)
        # The scalar reductions remain on device until retention_history().
        self._retentions.append(retained)
        return result
