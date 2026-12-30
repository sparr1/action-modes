"""CPU oracles for the held-out transfer measurements."""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from RL.tdmpc2_core.transfer_probes import TransferProbes
from tests.test_ambi_latency_contract import _assert_tree_equal, _clone_tree, _pool_snapshot
from tests.test_ambi_root_local_sac import _tiny_model


OBS = np.array([0.2, -0.1, 0.6], dtype=np.float32)


@pytest.fixture
def model_factory():
    models = []

    def create(**options):
        model = _tiny_model(train_unroll_horizon=3,
                            inner_finite_horizon=True, inner_q_actor_reduction="mean_all",
                            inner_q_target_reduction="min_all", inner_rollout_horizon=3,
                            inner_rounds=1, inner_sac_critic_target="reward_only", **options)
        models.append(model)
        return model

    yield create
    for model in models:
        model.close()
        model.env.close()


def _nonflat(model):
    with torch.no_grad():
        world = model.agent.model
        generator = torch.Generator().manual_seed(132)
        world._reward[-1].weight.normal_(std=.05, generator=generator)
        for head in world._Qs:
            head[-1].weight.normal_(std=.05, generator=generator)


@pytest.mark.parametrize("pair_size", [2, 10])
def test_real_solve_probes_are_reproducible_and_observational(model_factory, pair_size, monkeypatch):
    model = model_factory(num_q=10, q_pair_size=pair_size, q_representation="distributional",
                          dropout=.2, critic_ensemble_backend="vmap")
    _nonflat(model)
    agent = model.agent
    engine = agent.inner_engine
    agent.act(torch.from_numpy(OBS), eval_mode=True, t0=True)
    pool = engine._action_pool
    snapshot = (engine._actor_base, engine._critic_base, pool.actor, pool.critic)

    def live_state():
        return _clone_tree((
            agent.model.state_dict(), _pool_snapshot(agent), engine.rng.training_state_dict(),
            torch.random.get_rng_state(), engine.action_index,
            [m.training for module in snapshot for m in module.modules()],
            [p.grad for module in snapshot for p in module.parameters()],
        ))

    engine._critic_base.enable_compile(strict=True)
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("Probe tried to compile"))
    before = live_state()
    with torch.inference_mode():
        probes = TransferProbes(model)
        metrics = probes.measure(OBS, snapshot, 55)
    assert metrics == probes.measure(OBS, snapshot, 55)
    other = probes.measure(OBS, snapshot, 56)
    assert metrics["model_target_mean"] != other["model_target_mean"]
    _assert_tree_equal(live_state(), before)
    assert engine._critic_base._compile_enabled
    json.dumps(metrics, allow_nan=False)
    assert all(type(x) is float for x in metrics.values())
    for name, value in metrics.items():
        if name.startswith("fresh_"):
            assert metrics[name.replace("fresh_", "initial_", 1)] == value
    assert metrics["final_actor_grad_final_critic_cos"] == pytest.approx(1, abs=1e-5)


def test_exact_discounted_suffix_targets_and_zero_gradient_mask(model_factory):
    model = model_factory()
    world = model.agent.model
    with torch.no_grad():
        # The tiny fixture has zero output weights. Set a constant nonzero
        # reward and tail to differentiate all three suffix lengths.
        world._reward[-1].bias[-1] = 1.
        for head in world._Qs:
            head[-1].bias.fill_(2.)
        reward = world.decode_reward(world._reward[-1].bias[None]).item()
    initial = deepcopy(world._Qs)
    with torch.no_grad():
        for head in initial:
            head[-1].bias.fill_(4.)
    snapshot = (world._pi, initial, world._pi, world._Qs)
    metrics = TransferProbes(model).measure(OBS, snapshot, 42)
    gamma = model.agent.discount
    targets = np.array([sum(gamma ** k * reward for k in range(length)) + gamma ** length * 2
                        for length in (3, 2, 1)])
    for label, prediction in (("fresh", 2), ("initial", 4), ("final", 2)):
        error = prediction - targets
        assert metrics[label + "_critic_bias"] == pytest.approx(error.mean(), abs=2e-6)
        assert metrics[label + "_critic_rmse"] == pytest.approx(np.sqrt((error ** 2).mean()), abs=2e-6)
        assert metrics[label + "_critic_root_rmse"] == pytest.approx(abs(error[0]), abs=2e-6)
        assert metrics[label + "_actor_grad_model_cos_valid"] == 0.
        assert metrics[label + "_actor_grad_model_cos"] == 0.
    json.dumps(metrics, allow_nan=False)


def test_flipped_critic_reverses_actor_gradient_at_fixed_actor(model_factory):
    model = model_factory()
    _nonflat(model)
    world = model.agent.model
    initial = deepcopy(world._Qs)
    actor = deepcopy(world._pi)
    with torch.no_grad():
        actor[-1].bias[0] += .1
        for head in initial:
            head[-1].weight.neg_()
    probes = TransferProbes(model)
    metrics = probes.measure(OBS, (actor, initial, world._pi, world._Qs), 812)
    assert metrics["initial_actor_grad_final_critic_cos"] == pytest.approx(-1., abs=1e-5)
    assert metrics["initial_actor_grad_model_cos_valid"] == 1.
    assert metrics["initial_actor_grad_model_cos"] == pytest.approx(
        -metrics["initial_actor_fresh_critic_grad_model_cos"], abs=1e-5)
    states, actions, targets, noise, pair = probes._batch(OBS, 812)
    torch.testing.assert_close(probes._model_return(states, actions, noise, pair), targets)
