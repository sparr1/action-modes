"""Compare the captured critic initialization with independent per-scalar draws."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from RL.tdmpc2_core import transfer_graph
from RL.tdmpc2_core.bernoulli_graph import BernoulliController
from RL.tdmpc2_core.transfer_graph import TransferGraphController
from tests.test_inner_entropy_graph import assert_tree_close, make_agent, outer_snapshot
from tests.test_transfer_graph import _solve


class _CPUReplay:
    """Exercise real pooled SAC updates and episode lifecycle without CUDA."""

    def __init__(self, worker, root, *, seed, warmup):
        self.engine, self.seed, self.root = worker, seed, root
        self(root)
        self.reset_rng()

    def reset_rng(self):
        self.engine.rng = self.engine._new_rng(self.seed)

    def __call__(self, root):
        return self.engine.act(root, eval_mode=True, collect_diagnostics=False)


def _check_masks(device, p):
    agent = make_agent(device=device, compiled=False, update="per_update")
    agent.cfg.inner_cuda_graph = True
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    root = torch.randn(1, agent.cfg.latent_dim, device=device)
    outside = outer_snapshot(agent)
    reference = TransferGraphController(model, obs, 55, 0., 0., eager_graph=True)
    expected = []
    try:
        for step in range(5):
            if step == 3:
                reference.begin_episode()
            action = _solve(reference, root)
            rng = (reference.runner.rng_state.clone() if device == "cuda" else
                   reference.runner.engine.rng.training_state_dict())
            expected.append((action, rng))
    finally:
        reference.close()

    controller = BernoulliController(model, obs, 55, p, mask_seed=971)
    worker = controller.runner.engine
    generator = torch.Generator(device=device).manual_seed(971)
    outside_rng = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    fractions = []
    previous = None
    try:
        for step, (control, rng) in enumerate(expected):
            if step == 1:
                with pytest.raises(ValueError, match="evaluation"):
                    controller.act(root, eval_mode=False)
                with pytest.raises(ValueError, match="root"):
                    _solve(controller, root.double())
                assert controller.retention_history() == [0.]
                assert_tree_close(worker._action_pool.critic.state_dict(), previous)
            if step == 3:
                controller.begin_episode()
                previous = None
            assert_tree_close(controller.mask_rng_state(), generator.get_state())
            actual = _solve(controller, root)
            current = (controller.runner.rng_state if device == "cuda" else
                       worker.rng.training_state_dict())
            assert_tree_close(current, rng)
            actor, critic, _, final = controller.snapshot()
            assert_tree_close(actor.state_dict(), worker._actor_base.state_dict())
            assert_tree_close(dict(critic.named_buffers()), dict(worker._critic_base.named_buffers()))
            if previous is None or p == 0:
                assert_tree_close(actual, control)
            applied = p if previous is not None else 0.
            assert controller.applied_rhos == (0., applied)
            count = total = 0
            for name, weight in critic.named_parameters():
                prior = worker._critic_base.get_parameter(name)
                if applied == 0:
                    value = prior
                elif applied == 1:
                    value = previous[name]
                    count += weight.numel()
                else:
                    mask = torch.rand(weight.shape, device=device, generator=generator) < p
                    value = torch.where(mask, previous[name], prior)
                    count += mask.sum().item()
                total += weight.numel()
                assert_tree_close(weight, value)
            previous = deepcopy(final.state_dict())
            fractions.append(count/total)
            assert_tree_close(controller.mask_rng_state(), generator.get_state())
        assert controller.retention_history() == pytest.approx(fractions)
        assert controller.retention_history() == pytest.approx(fractions)
        controller.reset_episode(55)
        assert controller.retention_history() == []
        generator.manual_seed(971)
        assert_tree_close(controller.mask_rng_state(), generator.get_state())
        assert_tree_close(_solve(controller, root), expected[0][0])
        assert controller.retention_history() == [0.]
        assert_tree_close(outer_snapshot(agent), outside)
        assert_tree_close(torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state(),
                          outside_rng)
    finally:
        controller.close()
    assert agent.inner_engine.act == controller.original_act


@pytest.mark.parametrize("p", [0., .25, .5, .75, 1.])
def test_scalar_masks_and_private_stream(monkeypatch, p):
    monkeypatch.setattr(transfer_graph, "_validate_controller_graph", lambda *args, **kwargs: None)
    monkeypatch.setattr(transfer_graph, "MeanActionGraph", _CPUReplay)
    _check_masks("cpu", p)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires scheduled CUDA GPU")
def test_cuda_scalar_masks_match_independent_draws():
    _check_masks("cuda", .5)
