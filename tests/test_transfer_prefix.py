"""Check held-out prefix copies against independently stopped SAC solves."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from RL.tdmpc2_core.transfer_graph import TransferGraphController, _TransferWorker
from RL.tdmpc2_core.transfer_prefix import PrefixController, _PrefixWorker
from tests.test_inner_entropy_graph import (
    assert_tree_close, inner_snapshot, make_agent, outer_snapshot,
)
from tests.test_transfer_graph import _check_initial, _solve


def _agent(device="cpu"):
    agent = make_agent(device=device, update="per_update")
    agent.cfg.inner_rounds = 8
    agent.cfg.inner_replay_capacity = 64
    return agent


def _cpu_controller(agent, root):
    worker = _PrefixWorker(agent)

    class Eager:
        engine = worker

        def __call__(self, root):
            return worker.act(root, eval_mode=True, collect_diagnostics=False)

    controller = object.__new__(PrefixController)
    controller.engine = SimpleNamespace(action_index=0)
    controller.runner = Eager()
    controller.runner(root)  # populate the pool and discard warmup
    worker.rng = worker._new_rng(agent.cfg.seed)
    controller.begin_episode()
    return controller


def _weights(pair):
    return tuple(deepcopy(module.state_dict()) for module in pair)


def test_prefixes_require_eight_rounds():
    with pytest.raises(ValueError, match="eight rounds"):
        _PrefixWorker(make_agent())


def test_every_prefix_matches_independently_stopped_solves():
    agent = _agent()
    root = torch.ones(1, agent.cfg.latent_dim)
    outer = outer_snapshot(agent)
    controller = _cpu_controller(agent, root)
    worker = controller.runner.engine
    with pytest.raises(RuntimeError, match="No completed"):
        controller.prefixes()
    outside = torch.get_rng_state()
    actual = _solve(controller, root)
    pairs = controller.prefixes()
    assert list(pairs) == [0, 1, 2, 4, 8]
    _check_initial(controller, (None, None), (0., 0.))
    assert_tree_close(_weights(pairs[0]), _weights((worker._actor_base, worker._critic_base)))
    for k in (1, 2, 4, 8):
        agent.cfg.inner_rounds = k
        reference = _TransferWorker(agent, 1., 1.)
        action = _solve(reference, root)
        pool = reference._action_pool
        assert_tree_close(_weights(pairs[k]), _weights((pool.actor, pool.critic)))
    assert_tree_close(actual, action)
    assert_tree_close(inner_snapshot(worker), inner_snapshot(reference))
    assert_tree_close(worker.rng.training_state_dict(), reference.rng.training_state_dict())
    assert_tree_close(outer_snapshot(agent), outer)
    assert_tree_close(torch.get_rng_state(), outside)


@pytest.mark.parametrize("rhos", [(0., 1.), (.5, .5), (1., 0.)])
def test_external_donor_matches_normal_transfer_and_resets(rhos):
    agent = _agent()
    root = torch.ones(1, agent.cfg.latent_dim)
    controller = _cpu_controller(agent, root)
    worker = controller.runner.engine
    reference = _TransferWorker(agent, *rhos)
    assert_tree_close(_solve(controller, root), _solve(reference, root))
    actor, critic = controller.prefixes()[8]
    previous = _weights((actor, critic))
    controller.load_donor(actor if rhos[0] else None, previous[1] if rhos[1] else None, *rhos)
    with pytest.raises(RuntimeError, match="No completed"):
        controller.prefixes()
    assert_tree_close(_solve(controller, -root), _solve(reference, -root))
    _check_initial(controller, previous, rhos)
    assert_tree_close(inner_snapshot(worker), inner_snapshot(reference))
    assert_tree_close(worker.rng.training_state_dict(), reference.rng.training_state_dict())
    assert list(controller.prefixes()) == [0, 1, 2, 4, 8]
    controller.load_donor(*previous, 1., 1.)
    controller.begin_episode()
    _solve(controller, root)
    _check_initial(controller, (None, None), (0., 0.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires scheduled CUDA GPU")
def test_cuda_prefixes_match_ordinary_eager_graph():
    agent = _agent(device="cuda")
    agent.cfg.inner_cuda_graph = True
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    roots = torch.randn(2, 1, agent.cfg.latent_dim, device="cuda")
    reference = TransferGraphController(model, obs, 55, .5, 1., eager_graph=True)
    controls = []
    try:
        for root in roots:
            controls.append((_solve(reference, root), _weights(reference.snapshot()),
                             reference.runner.rng_state.clone()))
    finally:
        reference.close()
    controller = PrefixController(model, obs, 55)
    try:
        for step, (root, (action, weights, rng)) in enumerate(zip(roots, controls, strict=True)):
            if step:
                controller.load_donor(*controller.prefixes()[8], .5, 1.)
            assert_tree_close(_solve(controller, root), action)
            pairs = controller.prefixes()
            assert_tree_close(_weights(pairs[0] + pairs[8]), weights)
            assert_tree_close(controller.runner.rng_state, rng)
        controller.reset_episode(55)
        assert_tree_close(_solve(controller, roots[0]), controls[0][0])
    finally:
        controller.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires scheduled CUDA GPU")
def test_cuda_prefixes_match_separately_captured_budgets():
    agent = _agent(device="cuda")
    agent.cfg.inner_cuda_graph = True
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    root = torch.randn(1, agent.cfg.latent_dim, device="cuda")
    controller = PrefixController(model, obs, 55)
    try:
        _solve(controller, root)
        saved = {k:_weights(pair) for k,pair in controller.prefixes().items()}
    finally:
        controller.close()
    for k in (1,2,4):
        agent.cfg.inner_rounds = k
        reference = TransferGraphController(model, obs, 55, 0., 0., eager_graph=True)
        try:
            _solve(reference, root)
            assert_tree_close(saved[k], _weights(reference.snapshot()[2:]))
        finally:
            reference.close()
