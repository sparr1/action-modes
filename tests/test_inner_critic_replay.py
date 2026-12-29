"""Critic-only replay controls for round-wise, critic-first inner SAC."""

import pytest
import torch

from RL.tdmpc2_core.inner_improvement import _shuffled_pass_indices
from tests.test_ambi_root_local_sac import _build_cfg, _tiny_component_model


@pytest.mark.parametrize("size,slots,batch", [
    (384, 8, 512), (768, 8, 256), (3072, 8, 256), (3072, 8, 384),
])
def test_shuffled_passes_consume_full_permutations_then_a_prefix(size, slots, batch):
    rng = torch.Generator().manual_seed(23)
    expected_rng = torch.Generator().manual_seed(23)
    actual = _shuffled_pass_indices(size, slots, batch, device="cpu", generator=rng)
    assert actual.shape == (slots, batch)
    for part in actual.flatten().split(size):
        expected = torch.randperm(size, generator=expected_rng)
        assert torch.equal(part, expected[:part.numel()])
    assert torch.equal(rng.get_state(), expected_rng.get_state())


@pytest.mark.parametrize("critic_batch,shuffle", [
    (None, False), (None, True), (7, False), (7, True),
])
def test_critic_override_preserves_iid_actor_and_temperature(monkeypatch, critic_batch, shuffle):
    model = _tiny_component_model(
        inner_rounds=2, inner_critic_updates_per_round=3, inner_actor_updates_per_round=1,
        inner_batch_size=3, inner_critic_batch_size=critic_batch,
        inner_critic_shuffled_passes=shuffle, inner_finite_horizon=True,
    )
    try:
        engine = model.agent.inner_engine
        batches = []
        sample = engine._sample_batch
        # Reproduce all phase draws on a separate stream, including actor
        # draws after the last partial pass has been discarded each round.
        rng = torch.Generator()
        rng.set_state(engine.rng.generator("replay").get_state())

        def record(indices=None):
            batch = sample(indices)
            assert len(batch["z"]) == indices.numel()
            batches.append(indices.clone())
            return batch

        monkeypatch.setattr(engine, "_sample_batch", record)
        model.agent.act(torch.zeros(3), collect_diagnostics=False)
        width = critic_batch or 3
        expected = []
        for size in (4, 8):
            if shuffle:
                draws = 3 * width
                indices = torch.cat([
                    torch.randperm(size, generator=rng)
                    for _ in range((draws + size - 1) // size)
                ])[:draws].view(3, width)
            else:
                indices = torch.randint(size, (3, width), generator=rng)
            expected.extend(indices)
            expected.append(torch.randint(size, (3,), generator=rng))
        assert len(batches) == len(expected)
        for actual, reference in zip(batches, expected):
            assert torch.equal(actual, reference)
        metrics = model.agent.last_inner_metrics
        assert metrics["inner_critic_optimizer_steps"] == 6
        assert metrics["inner_critic_target_updates"] == 6
        assert metrics["inner_actor_optimizer_steps"] == 2
        assert metrics["inner_temperature_optimizer_steps"] == 2
        assert metrics["inner_replay_draws"] == 6 * width + 2 * 3
        options = model.agent._critic_target_spec()["inner_solve"]
        assert options.get("critic_batch_size") == critic_batch
        assert options.get("critic_shuffled_passes", False) is shuffle
    finally:
        model.env.close()


@pytest.mark.parametrize("key,value", [
    ("inner_critic_batch_size", 0), ("inner_critic_batch_size", 1.5),
    ("inner_critic_batch_size", True), ("inner_critic_shuffled_passes", 1),
    ("inner_critic_shuffled_passes", "false"),
])
def test_critic_replay_types_are_strict(key, value):
    with pytest.raises(ValueError, match=key):
        _build_cfg(**{key: value})


@pytest.mark.parametrize("overrides", [
    {"inner_outer_replay_fraction": 0.5},
    {"inner_replay_scope": "episode"},
    {"inner_replay_sampling": "without_replacement"},
    {"inner_critic_updates_per_round": 0},
    {"inner_sac_return_estimator": "retrace"},
])
def test_critic_replay_rejects_incompatible_sampling(overrides):
    params = dict(inner_critic_updates_per_round=2, inner_actor_updates_per_round=1,
                  inner_critic_shuffled_passes=True, inner_batch_size=1)
    with pytest.raises(ValueError, match="Critic-only replay"):
        _build_cfg(**{**params, **overrides})


def test_critic_replay_rejects_shared_optimizer_slots():
    with pytest.raises(ValueError, match="inner_component_update_schedule"):
        _build_cfg(inner_critic_batch_size=512, inner_updates_per_round=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph capture")
def test_shuffled_passes_refresh_on_cuda_graph_replay():
    def draw():
        return _shuffled_pass_indices(384, 8, 256, device="cuda", generator=None)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        draw()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        indices = draw()
    graph.replay()
    first = indices.clone()
    graph.replay()
    assert not torch.equal(first, indices)
    for sample in (first, indices):
        for part in sample.flatten().split(384):
            assert part.unique().numel() == part.numel()
