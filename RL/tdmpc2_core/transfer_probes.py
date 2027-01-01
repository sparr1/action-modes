"""Held-out, common-random-number diagnostics for frozen AMBI transfer solves."""

from copy import deepcopy

import torch


def _cosine(metrics, key, left, right):
    """Use zero with a separate validity indicator for flat objectives."""
    denominator = left.norm() * right.norm()
    valid = denominator > 0
    safe = torch.where(valid, denominator, torch.ones_like(denominator))
    metrics[key] = (left.dot(right) / safe).clamp(-1, 1)
    metrics[key + "_valid"] = valid.float()


class TransferProbes:
    """Compare the outer prior, pre-update weights, and post-solve weights.

    Construct once after loading the frozen state-observation checkpoint.
    Each measurement draws N independent H-step trajectories from the outer
    prior, rooted at the current observation. The target for each row is the
    sampled discounted reward suffix plus frozen online Q at depth H, using
    the configured terminal reduction and a sampled outer action. No entropy,
    inner target, replay, or environment rewards enter this *model* estimate.

    Critic bias is prediction minus target. RMSE and bias score the decoded
    head mean over all H*N rows, with root RMSE separately over the N roots.
    Actor gradients maximize the unscaled, entropy-free mean Q over the same
    detached states, using shared Gaussian noise and the inner policy bounds.
    For each actor, differentiate through its first action only. Compare to
    (1) the same actor under the final critic and (2) the differentiable model
    return after replacing that first action and following the frozen outer
    policy to depth H, reusing all future noise. The latter includes policy
    feedback through subsequent latents. The extra initial-actor/fresh-critic
    comparison holds the actor fixed to isolate the effect of critic transfer.
    These are directional diagnostics, not the actual optimizer steps.
    """

    @torch.inference_mode(False)
    def __init__(self, model):
        engine = model.agent.inner_engine
        cfg = engine.cfg
        if (cfg.obs != "state" or cfg.episodic or engine._split_values
                or engine._horizon_conditioning_horizon is not None
                or cfg.inner_q_actor_reduction != "mean_all"):
            raise ValueError("Transfer probes require non-episodic state inputs, "
                             "unconditioned single-value critics and mean_all actor Q.")
        self._obs_to_tensor = model._obs_to_tensor
        self.device = engine.device
        self.discount = float(model.agent.discount)
        self.count = int(cfg.inner_rollouts_per_round)
        self.horizon = int(cfg.inner_rollout_horizon)
        self.action_dim = int(cfg.action_dim)
        self.inner_options = engine._inner_policy_kwargs()
        self.tail_options = engine._horizon_actor_options
        self.terminal_reduction = cfg.mppi_terminal_q_reduction

        # Clone once. In particular, eval(), requires_grad_(), and the codec
        # support caches must never touch a captured worker or its live prior.
        self.prior_options = engine._actor_options
        (self.world, self.prior_actor, self.prior_critic,
         self.tail_actor, self.tail_critic) = deepcopy((
             engine.model, engine._actor_base, engine._critic_base,
             engine._horizon_actor, engine._horizon_critic,
         ))
        self.world.eval().requires_grad_(False)
        # Ensemble deepcopy drops compiled callables but retains the request
        # to compile. Avoid compiling probe shapes into the evaluator's cache.
        for critic in (self.prior_critic, self.tail_critic):
            critic._compile_enabled = False
        self.actor = deepcopy(self.prior_actor).requires_grad_(True)
        self.initial_critic = deepcopy(self.prior_critic)
        self.final_critic = deepcopy(self.prior_critic)

    def _tail(self, z, noise, pair):
        action = self.world.pi_action(z, policy=self.tail_actor, noise=noise, **self.tail_options)
        return self.world.Q(z, action, qs=self.tail_critic, reduction=self.terminal_reduction,
                            pair_indices=pair, trusted_pair_indices=pair is not None)

    def _step(self, z, action):
        joint = self.world.joint_input(z, action)
        reward = self.world.decode_reward(self.world.reward_from_joint(joint))
        return reward, self.world.next_from_joint(joint)

    @torch.no_grad()
    def _batch(self, observation, seed):
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        obs = self._obs_to_tensor(observation).to(self.device).unsqueeze(0)
        z = self.world.encode(obs).expand(self.count, -1)
        noise = torch.randn(self.horizon + 1, self.count, self.action_dim,
                            generator=generator, device=self.device, dtype=z.dtype)
        pair = None
        if self.terminal_reduction.endswith("_pair"):
            pair = self.world.q_backend.sample_pair_indices(self.device, generator=generator)
        states, actions, rewards = [], [], []
        for eps in noise[:-1]:
            states.append(z)
            action = self.world.pi_action(z, policy=self.prior_actor, noise=eps,
                                          **self.prior_options)
            actions.append(action)
            reward, z = self._step(z, action)
            rewards.append(reward)
        value = self._tail(z, noise[-1], pair)
        targets = []
        for reward in reversed(rewards):
            value = reward + self.discount * value
            targets.append(value)
        return torch.cat(states), torch.cat(actions), torch.cat(targets[::-1]), noise, pair

    def _model_return(self, states, actions, noise, pair):
        # Each row starts a separate counterfactual at its original depth.
        returns = []
        for depth, (z, action) in enumerate(zip(states.split(self.count),
                                                actions.split(self.count))):
            value, z = self._step(z, action)
            discount = self.discount
            for eps in noise[depth + 1:-1]:
                action = self.world.pi_action(z, policy=self.prior_actor, noise=eps,
                                              **self.prior_options)
                reward, z = self._step(z, action)
                value = value + discount * reward
                discount *= self.discount
            returns.append(value + discount * self._tail(z, noise[-1], pair))
        return torch.cat(returns)

    def _actor_metrics(self, metrics, label, critic, states, noise, pair):
        action = self.world.pi_action(states, policy=self.actor, noise=noise[:-1].flatten(0, 1),
                                      **self.inner_options)

        def gradient(values):
            grads = torch.autograd.grad(values.mean(), tuple(self.actor.parameters()),
                                        retain_graph=True)
            return torch.cat([grad.flatten() for grad in grads])

        def q_gradient(qs):
            return gradient(self.world.Q(states, action, qs=qs, reduction="mean_all"))

        grad = q_gradient(critic)
        reference = gradient(self._model_return(states, action, noise, pair))
        final = grad if critic is self.final_critic else q_gradient(self.final_critic)
        metrics[label + "_actor_grad_norm"] = grad.norm()
        metrics[label + "_actor_grad_model_norm"] = reference.norm()
        _cosine(metrics, label + "_actor_grad_model_cos", grad, reference)
        _cosine(metrics, label + "_actor_grad_final_critic_cos", grad, final)
        if label == "initial":
            _cosine(metrics, "initial_actor_fresh_critic_grad_model_cos",
                    q_gradient(self.prior_critic), reference)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def measure(self, observation, snapshot, seed):
        """Return flat float metrics for one (initial actor/Q, final actor/Q) snapshot."""
        initial_actor, initial_critic, final_actor, final_critic = snapshot
        self.initial_critic.load_state_dict(initial_critic.state_dict())
        self.final_critic.load_state_dict(final_critic.state_dict())
        states, actions, targets, noise, pair = self._batch(observation, seed)
        metrics = {"model_target_mean": targets.mean()}
        for label, actor, critic in (
            ("fresh", self.prior_actor, self.prior_critic),
            ("initial", initial_actor, self.initial_critic),
            ("final", final_actor, self.final_critic),
        ):
            self.actor.load_state_dict(actor.state_dict())
            error = self.world.Q(states, actions, qs=critic, reduction="mean_all") - targets
            metrics[label + "_critic_rmse"] = error.square().mean().sqrt()
            metrics[label + "_critic_root_rmse"] = error[:self.count].square().mean().sqrt()
            metrics[label + "_critic_bias"] = error.mean()
            self._actor_metrics(metrics, label, critic, states, noise, pair)
        values = torch.stack(tuple(metrics.values())).detach().cpu()
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite transfer probe metrics.")
        return dict(zip(metrics, values.tolist()))
