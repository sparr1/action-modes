"""CPU checks for fixed-root transfer scores."""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from RL.tdmpc2_core.transfer_score import TransferScore
from tests.test_ambi_latency_contract import _assert_tree_equal, _clone_tree, _pool_snapshot
from tests.test_ambi_root_local_sac import _tiny_model


OBS = np.array([.25, -.3, .7], dtype=np.float32)


@pytest.fixture
def model():
    result = _tiny_model(
        train_unroll_horizon=3, inner_rollout_horizon=3, inner_rounds=1,
        inner_finite_horizon=True, inner_q_actor_reduction="mean_all",
        inner_q_target_reduction="min_all", inner_sac_critic_target="reward_only",
        q_representation="distributional", num_q=10, q_pair_size=10,
        critic_ensemble_backend="vmap", dropout=.2, inner_log_std_max=-1.,
    )
    world = result.agent.model
    generator = torch.Generator().manual_seed(837)
    with torch.no_grad():
        world._reward[-1].weight.normal_(std=.1, generator=generator)
        for head in world._Qs:
            head[-1].weight.normal_(std=.1, generator=generator)
    yield result
    result.close()
    result.env.close()


@torch.no_grad()
def _oracle(model, actor, seed, mean_first):
    """Compute one arm at a time via the engine's actual execution method."""
    engine = model.agent.inner_engine
    world = engine.model
    world.eval()
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn(4, 512, 1, generator=rng)
    root = world.encode(torch.from_numpy(OBS).unsqueeze(0))
    z = root.expand(512, -1)
    rewards = []
    for depth in range(3):
        if mean_first and not depth:
            action = engine._execute_policy(root, actor, eval_mode=True).expand(512, -1)
        elif mean_first:
            action = world.pi(z, noise=noise[depth])[0]
        else:
            action = world.pi(z, policy=actor, noise=noise[depth],
                              **engine._inner_policy_kwargs())[0]
        rewards.append(world.decode_reward(world.reward(z, action)))
        z = world.next(z, action)
    tail = world.pi(z, noise=noise[3])[0]
    result = world.Q(z, tail, reduction=model.cfg.mppi_terminal_q_reduction, generator=rng)
    for reward in reversed(rewards):
        result = reward + model.agent.discount * result
    return result.mean().item()


@pytest.mark.parametrize("pair_size", [2, 10])
def test_both_scores_match_separate_512_trajectory_rollouts(model, pair_size):
    world = model.agent.model
    world.q_backend.pair_size = pair_size
    candidate = deepcopy(world._pi)
    with torch.no_grad():
        candidate[-1].bias[0] += .85
    scores = TransferScore(model).measure(OBS, candidate, 120)
    expected = {"mean_action_value": _oracle(model, candidate, 120, True),
                "stochastic_value": _oracle(model, candidate, 120, False)}
    assert scores == pytest.approx(expected, abs=2e-6)
    assert all(type(value) is float for value in scores.values())
    json.dumps(scores, allow_nan=False)


def test_scores_leave_live_solve_and_rng_untouched(model, monkeypatch):
    model.agent.act(torch.from_numpy(OBS), t0=True, eval_mode=True)
    engine = model.agent.inner_engine
    actor = engine._action_pool.actor
    engine._horizon_critic.enable_compile(strict=True)
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("Score tried to compile"))

    def live_state():
        return _clone_tree((
            model.agent.model.state_dict(), _pool_snapshot(model.agent),
            engine.rng.training_state_dict(), torch.get_rng_state(), engine.action_index,
            [p.grad for p in actor.parameters()],
            [m.training for root in (actor, engine.model) for m in root.modules()],
        ))

    before = live_state()
    with torch.inference_mode():
        score = TransferScore(model)
        first = score.measure(OBS, actor, 17)
    other = score.measure(OBS, actor, 18)
    assert all(first[name] != other[name] for name in first)
    assert score.measure(OBS, actor, 17) == first
    assert engine._horizon_critic._compile_enabled
    _assert_tree_equal(live_state(), before)
    # Later mutations of the live priors cannot change this frozen reference.
    with torch.no_grad():
        engine._actor_base[-1].bias.fill_(10.)
        engine._horizon_critic[0][-1].bias[0] = 99.
    assert score.measure(OBS, actor, 17) == first


def test_mean_action_matches_live_single_root_execution_exactly(model, monkeypatch):
    actor = deepcopy(model.agent.model._pi)
    engine = model.agent.inner_engine
    root = engine.model.encode(torch.from_numpy(OBS).unsqueeze(0))
    expected = engine._execute_policy(root, actor, eval_mode=True)
    score = TransferScore(model)
    joint_input = score.world.joint_input
    actions = []

    def capture(z, action):
        actions.append(action)
        return joint_input(z, action)

    monkeypatch.setattr(score.world, "joint_input", capture)
    score.measure(OBS, actor, 17)
    assert torch.equal(actions[0][:512], expected.expand(512, -1))


def test_candidate_variance_only_affects_stochastic_arm(model):
    actor = deepcopy(model.agent.model._pi)
    score = TransferScore(model)
    before = score.measure(OBS, actor, 42)
    with torch.no_grad():
        actor[-1].bias[1] = -5.
    after = score.measure(OBS, actor, 42)
    assert before["mean_action_value"] == after["mean_action_value"]
    assert before["stochastic_value"] != after["stochastic_value"]


def test_nonfinite_and_unsupported_inputs_fail(model):
    score = TransferScore(model)
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        score.measure(OBS * np.nan, model.agent.model._pi, 3)
    model.cfg.inner_q_actor_reduction = "min_all"
    with pytest.raises(ValueError, match="mean_all"):
        TransferScore(model)
