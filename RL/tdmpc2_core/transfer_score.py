"""Paired model-only actor scores at a fixed observation for transfer studies."""

from copy import deepcopy

import torch


class TransferScore:
    """Estimate a candidate's first-action value and stochastic policy value.

    Instantiate after loading a frozen checkpoint. Each score averages 512
    trajectories with H model rewards and the discounted frozen online Q at
    depth H. H is the configured inner horizon (three for the Q10 campaign).
    The first score executes the candidate mean once, then samples the prior.
    The second samples the candidate at every depth before the terminal Q.
    Both sample the frozen terminal policy. No explicit entropy term is added.

    Use the same seed across all candidates and rounds at one root. Paired
    scores share policy noise at each depth and the terminal head selection.
    These local estimates complement returns measured in the real environment.
    """

    count = 512

    @torch.inference_mode(False)
    def __init__(self, model):
        engine = model.agent.inner_engine
        cfg = engine.cfg
        if (cfg.obs != "state" or cfg.episodic or engine._split_values
                or engine._horizon_conditioning_horizon is not None
                or cfg.inner_q_actor_reduction != "mean_all"):
            raise ValueError("Transfer scores require non-episodic state inputs, "
                             "unconditioned single-value critics and mean_all actor Q.")
        self._obs_to_tensor = model._obs_to_tensor
        self.device = engine.device
        self.horizon = int(cfg.inner_rollout_horizon)
        self.action_dim = int(cfg.action_dim)
        self.discount = float(model.agent.discount)
        self.inner_options = engine._inner_policy_kwargs()
        self.prior_options = engine._actor_options
        self.tail_options = engine._horizon_actor_options
        self.terminal_reduction = cfg.mppi_terminal_q_reduction

        # Keep aliases within the frozen world, but borrow no live parameters.
        self.world, self.prior, self.tail_actor, self.tail_critic = deepcopy((
            engine.model, engine._actor_base, engine._horizon_actor, engine._horizon_critic,
        ))
        self.world.eval().requires_grad_(False)
        self.tail_critic._compile_enabled = False
        self.actor = deepcopy(self.prior)

    @torch.no_grad()
    def measure(self, observation, actor, seed):
        """Score the current actor snapshot without affecting the controller."""
        self.actor.load_state_dict(actor.state_dict())
        obs = self._obs_to_tensor(observation).to(self.device).unsqueeze(0)
        root = self.world.encode(obs)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn(self.horizon + 1, self.count, self.action_dim,
                            generator=generator, device=self.device, dtype=root.dtype)

        # Match the controller's single-row execution before expanding. A
        # batched matrix multiply can round differently from the real action.
        mean = self.world.pi_action(root, policy=self.actor, deterministic=True,
                                    **self.inner_options)
        z = root.expand(2 * self.count, -1)
        value = root.new_zeros(2 * self.count, 1)
        discount = 1.
        for depth, eps in enumerate(noise[:-1]):
            first_z, stochastic_z = z.chunk(2)
            first_action = (mean.expand(self.count, -1) if depth == 0 else
                            self.world.pi_action(first_z, policy=self.prior, noise=eps,
                                                 **self.prior_options))
            stochastic_action = self.world.pi_action(stochastic_z, policy=self.actor,
                                                     noise=eps, **self.inner_options)
            joint = self.world.joint_input(z, torch.cat((first_action, stochastic_action)))
            value += discount * self.world.decode_reward(self.world.reward_from_joint(joint))
            z = self.world.next_from_joint(joint)
            discount *= self.discount

        terminal = self.world.pi_action(z, policy=self.tail_actor, noise=noise[-1].repeat(2, 1),
                                        **self.tail_options)
        value += discount * self.world.Q(z, terminal, qs=self.tail_critic,
                                        reduction=self.terminal_reduction, generator=generator)
        scores = value.reshape(2, self.count).mean(dim=1).cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite transfer score.")
        return dict(zip(("mean_action_value", "stochastic_value"), scores.tolist()))
