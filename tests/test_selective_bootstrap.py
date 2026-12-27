"""All horizon splits must route correctly without dropping a row or drawing noise."""
import pytest
import torch

from RL.tdmpc2_core.common.selective_bootstrap import route_rows
from tests.test_critic_execution_parity import _worker


@pytest.mark.parametrize("n", [1, 2, 15, 16, 255, 256])
def test_every_split_is_collision_free_and_routes_to_correct_network(n):
    half = (n + 1) // 2
    generator = torch.Generator().manual_seed(941)
    for count in range(n + 1):
        end = torch.randperm(n, generator=generator) < count
        slots, extra_prior = route_rows(end.float().unsqueeze(1))
        assert slots.unique().numel() == n
        assert slots.min() >= 0 and slots.max() < 3 * half
        assert torch.equal((slots // half == 1) | ((slots // half == 2) & extra_prior), end)


@pytest.mark.parametrize("size", [15, 16, 256])
def test_masks_noise_targets_and_gradients_match_for_extreme_and_mixed_batches(size):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(251)
        w = _worker("selective")
        with torch.no_grad():
            for head in w.model._Qs:
                head[-1].weight.normal_(std=.06)
        w._prepare_workspace(t0=True)
        with torch.no_grad():
            # A copied target still equal to its prior could hide a routing bug.
            for head in w.state.critic_target:
                head[-1].bias.add_(torch.linspace(-1., 1., 101))
            w.state.actor[-1].bias.add_(.4)
        z = torch.randn(size, w.cfg.latent_dim)
        a = torch.randn(size, w.cfg.action_dim)
        rewards = torch.randn(size, 1)
        next_z = torch.randn_like(z)
        terminated = torch.zeros_like(rewards)
        terminated[0] = 1.
        alpha = torch.tensor(.0021)
        for count in (0, 1, size // 2, size // 2 + 1, size - 1, size):
            tail = (torch.randperm(size) < count).reshape(-1, 1)
            local_noise = torch.randn_like(a).masked_fill(tail, float("nan"))
            prior_noise = torch.randn_like(a).masked_fill(~tail, float("nan"))
            args = (z, a, rewards, next_z, terminated, alpha, local_noise, None,
                    tail.float(), prior_noise)
            before = torch.get_rng_state()
            w._critic_execution = "packed"
            reference = w._sac_critic_kernel(*args)
            grads = torch.autograd.grad(reference[0], w.state.critic_params)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            w._critic_execution = "selective"
            actual = w._sac_critic_kernel(*args)
            observed = torch.autograd.grad(actual[0], w.state.critic_params)
            assert torch.equal(after, torch.get_rng_state())
            assert torch.isfinite(actual[2]).all()
            assert actual[2][0].item() == rewards[0].item()
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(observed, grads, rtol=2e-5, atol=2e-6)


def test_mismatched_loaded_prior_cannot_silently_change_sample_distribution():
    w = _worker("selective")
    w.model._log_std_max_value += .25
    with pytest.raises(ValueError, match="loaded policy"):
        w._prepare_workspace(t0=True)
