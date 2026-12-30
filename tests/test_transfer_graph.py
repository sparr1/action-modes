"""Check transfer at real solve boundaries, including graph warmup and resets."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from RL.tdmpc2_core.frozen_graph import FrozenGraphController, MeanActionGraph
from RL.tdmpc2_core.inner_improvement import InnerImprovementEngine
from RL.tdmpc2_core.whole_inner_graph import validate_training_graph
from RL.tdmpc2_core.transfer_graph import TransferGraphController, _TransferWorker, _rho
from tests.test_inner_entropy_graph import (
    assert_tree_close, inner_snapshot, make_agent, outer_snapshot,
)


def _solve(controller, root):
    return controller.act(root, eval_mode=True, collect_diagnostics=False)[0].detach().clone()


@pytest.mark.parametrize("bad", [-0.1, 1.01, float("inf"), float("nan"), True, "0.5", None])
def test_invalid_transfer_coefficient(bad):
    with pytest.raises(ValueError, match="rho"):
        _rho(bad)


def test_target_must_start_from_defining_online_critic():
    agent = make_agent()
    agent.cfg.inner_critic_target_initialization = "outer_target"
    with pytest.raises(ValueError, match="online"):
        _TransferWorker(agent, .5, .5)


def _check_initial(controller, previous, rhos):
    initial_actor, initial_critic, final_actor, final_critic = controller.snapshot()
    worker = controller.runner.engine
    assert not initial_actor.training and not initial_critic.training
    assert controller.applied_rhos == rhos
    for prior, initial, final, donor, rho in zip(
        (worker._actor_base, worker._critic_base), (initial_actor, initial_critic),
        (final_actor, final_critic), previous, rhos, strict=True,
    ):
        for name, param in initial.named_parameters():
            base = prior.get_parameter(name)
            assert param.data_ptr() not in (base.data_ptr(), final.get_parameter(name).data_ptr())
            expected = base if rho == 0 else donor[name] if rho == 1 else torch.lerp(donor[name], base, 1 - rho)
            torch.testing.assert_close(param, expected, rtol=0, atol=0)
    return tuple(deepcopy(m.state_dict()) for m in (final_actor, final_critic))


@pytest.mark.parametrize("rhos", [(0., 0.), (1., 0.), (0., .5), (.5, 1.), (.5, .5)])
def test_pooled_transfer_and_diagnostic_boundaries(rhos):
    agent = make_agent()
    worker = _TransferWorker(agent, *rhos)
    reference = agent.inner_engine
    controller = object.__new__(TransferGraphController)
    controller.engine = SimpleNamespace(action_index=0)

    class Eager:
        engine = worker

        def __call__(self, root):
            return worker.act(root, eval_mode=True, collect_diagnostics=False)

    controller.runner = Eager()
    root = torch.zeros(1, agent.cfg.latent_dim)
    before = outer_snapshot(agent)
    # Populate the same pool used for capture. Discard both warmup draws and
    # warmup weights before comparing with an independent fresh engine.
    controller.runner(root)
    worker.rng = worker._new_rng(agent.cfg.seed)
    controller.begin_episode()
    with pytest.raises(RuntimeError, match="No completed"):
        controller.snapshot()
    outside = torch.get_rng_state()
    previous = (None, None)
    for step in range(3):
        if step == 2:
            controller.begin_episode()
        actual = _solve(controller, root)
        rng = worker.rng.training_state_dict()
        previous = _check_initial(controller, previous, rhos if step == 1 else (0., 0.))
        assert_tree_close(worker.rng.training_state_dict(), rng)
        expected = _solve(reference, root)
        assert_tree_close(worker.rng.training_state_dict(), reference.rng.training_state_dict())
        if step != 1 or rhos == (0., 0.):
            assert_tree_close(actual, expected)
            assert_tree_close(inner_snapshot(worker), inner_snapshot(reference))
    assert_tree_close(outer_snapshot(agent), before)
    assert_tree_close(torch.get_rng_state(), outside)


def test_target_replay_optimizer_and_temperature_reset():
    agent = make_agent()
    worker = _TransferWorker(agent, 1, .5)
    _solve(worker, torch.zeros(1, agent.cfg.latent_dim))
    worker._prepare_workspace(t0=False)
    state = worker.state
    assert_tree_close(state.critic_target.state_dict(), state.critic.state_dict())
    assert state.replay.size == 0
    assert_tree_close(worker.alpha, worker._initial_inner_alpha())
    for optimizer in (state.actor_optim, state.critic_optim, state.temperature_optim):
        if optimizer is not None:
            for item in optimizer.state.values():
                for tensor in item.values():
                    assert torch.count_nonzero(tensor) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires scheduled CUDA GPU")
@pytest.mark.parametrize("rhos", [(0., 0.), (.5, 1.)])
def test_cuda_transfer_isolated_stream_and_fresh_parity(rhos):
    torch.set_float32_matmul_precision("high")
    agent = make_agent(device="cuda", compiled=True)
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    root = torch.randn(1, agent.cfg.latent_dim, device="cuda")
    before = outer_snapshot(agent)
    fresh = FrozenGraphController(model, obs, 55)
    controls = []
    for step in range(3):
        controls.append((_solve(fresh, root), fresh.runner.rng_state.clone()))
    fresh.close()
    controller = TransferGraphController(model, obs, 55, *rhos)
    previous = (None, None)
    try:
        outside = torch.cuda.get_rng_state()
        for step, (action, rng) in enumerate(controls):
            if step == 2:
                controller.begin_episode()
            actual = _solve(controller, root)
            previous = _check_initial(controller, previous, rhos if step == 1 else (0., 0.))
            assert_tree_close(controller.runner.rng_state, rng)
            if step != 1 or rhos == (0., 0.):
                assert_tree_close(actual, action)
        controller.reset_episode(55)
        assert_tree_close(_solve(controller, root), controls[0][0])
        assert_tree_close(outer_snapshot(agent), before)
        assert_tree_close(torch.cuda.get_rng_state(), outside)
    finally:
        controller.close()
    assert agent.inner_engine.act == controller.original_act


def test_eager_graph_scale_levels_match_ordinary_actor_updates():
    agents = [make_agent(update="per_update") for _ in range(2)]
    agents[1].load(deepcopy(agents[0].checkpoint_state()))
    root = torch.ones(1, agents[0].cfg.latent_dim)
    agents[1].inner_engine._graph_scale_levels = root.new_tensor([5., 95.])
    for agent in agents:
        agent.inner_engine.act(root, eval_mode=True, collect_diagnostics=False)
    assert_tree_close(inner_snapshot(agents[0].inner_engine), inner_snapshot(agents[1].inner_engine))


def test_eager_transfer_is_explicit_and_keeps_training_and_frozen_gates():
    agent = make_agent()
    model = SimpleNamespace(agent=agent, cfg=agent.cfg)
    for frozen in (False, True):
        with pytest.raises(ValueError, match="compile=True"):
            validate_training_graph(agent.inner_engine, frozen_mean_evaluation=frozen)
    with pytest.raises(ValueError, match="compile=True"):
        FrozenGraphController(model, None, 55)
    with pytest.raises(ValueError, match="compile=True"):
        TransferGraphController(model, None, 55, 0., 0.)
    with pytest.raises(TypeError, match="eager_graph"):
        TransferGraphController(model, None, 55, 0., 0., eager_graph=1)
    with pytest.raises(ValueError, match="requires CUDA"):
        TransferGraphController(model, None, 55, 0., 0., eager_graph=True)
    agent.cfg.compile = agent.cfg.compile_strict = True
    with pytest.raises(ValueError, match="compile=False"):
        TransferGraphController(model, None, 55, 0., 0., eager_graph=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires scheduled CUDA GPU")
def test_cuda_eager_transfer_and_rng_match_uncaptured_fresh_control():
    agent = make_agent(device="cuda", compiled=False, update="per_update")
    agent.cfg.inner_cuda_graph = True
    model = SimpleNamespace(agent=agent, cfg=agent.cfg, _obs_to_tensor=torch.as_tensor)
    obs = torch.zeros(agent.cfg.obs_shape["state"])
    with torch.no_grad():
        root = agent.model.encode(obs.unsqueeze(0).to("cuda"))
    reference = InnerImprovementEngine(agent)
    reference._whole_graph_worker = True
    fresh = MeanActionGraph(reference, root, capture=False, seed=55, warmup=4)
    controller = TransferGraphController(model, obs, 55, .5, 1., eager_graph=True)
    try:
        assert controller.runner.graph is not None
        previous = (None, None)
        for step in range(3):
            if step == 2:
                controller.begin_episode()
            expected = fresh(root)[0].detach().clone()
            actual = _solve(controller, root)
            previous = _check_initial(controller, previous, (.5, 1.) if step == 1 else (0., 0.))
            assert_tree_close(controller.runner.rng_state, fresh.rng_state)
            if step != 1:
                assert_tree_close(actual, expected)
                assert_tree_close(inner_snapshot(controller.runner.engine), inner_snapshot(reference))
    finally:
        controller.close()
