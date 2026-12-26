"""Strict compilation of preflighted dense and LoRA-RL critic ensembles."""

from copy import deepcopy

import pytest
import torch

from RL.tdmpc2_core.common import ensemble_vmap, layers, lora
from tests.test_ambi_root_local_sac import _tiny_model


@pytest.fixture
def strict_aot(monkeypatch):
    """Observe the actual Dynamo graphs, including any accidental head loops."""
    torch._dynamo.reset()
    compile_fn = torch.compile
    aot = torch._dynamo.lookup_backend("aot_eager")
    graphs = []

    def compile_region(fn, **kwargs):
        assert kwargs == {"fullgraph": True, "dynamic": False}

        def backend(graph, inputs):
            vmaps = sum(node.target is ensemble_vmap._tensor_mlp_vmap for node in graph.graph.nodes)
            graphs.append((fn.__name__, vmaps))
            return aot(graph, inputs)

        return compile_fn(fn, backend=backend, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_region)
    yield graphs
    torch._dynamo.reset()


def _critic(placement="input_hidden", dropout=0.0):
    torch.manual_seed(105)
    critic = layers.Ensemble(
        [layers.mlp(7, [9, 9], 11, dropout=dropout) for _ in range(10)], backend="vmap",
    ).double()
    if placement is None:
        return critic
    adapted = lora.make_lora_rl_critic(critic, placement=placement, rank=3, scale=0.7)
    with torch.no_grad():
        for adapter in adapted.modules():
            if isinstance(adapter, lora.LoRARLLinear):
                adapter.lora_B.normal_(std=0.2)
    return adapted


@pytest.mark.parametrize("placement", [None, "input_hidden", "hidden"])
def test_compiled_q10_uses_one_vmap_and_matches_loop_gradients(placement, strict_aot):
    critic = _critic(placement)
    inputs = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
    ids = tuple(map(id, critic.parameters()))
    keys = tuple(critic.state_dict())
    trainable = tuple(lora.trainable_parameters(critic))
    expected = torch.stack([head(inputs) for head in critic])
    gradients = torch.autograd.grad(expected.square().sum(), (inputs, *trainable))
    enable = critic.enable_lora_vmap if placement else critic.enable_dense_vmap
    enable().enable_compile(strict=True)
    for detached in (False, True):
        actual = critic.forward_detached(inputs) if detached else critic(inputs)
        torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)
        grads = torch.autograd.grad(actual.square().sum(), (inputs, *trainable), allow_unused=True)
        for index, (grad, reference) in enumerate(zip(grads, gradients)):
            if detached and index:
                assert grad is None
            else:
                torch.testing.assert_close(grad, reference, rtol=2e-9, atol=2e-10)
        assert enable() is critic
    assert strict_aot == [("_forward_eager", 1), ("_forward_detached_eager", 1)]
    assert not critic.compile_failed
    assert tuple(map(id, critic.parameters())) == ids
    assert tuple(critic.state_dict()) == keys
    with torch.no_grad():
        critic[0][-1].bias.add_(1)
    torch.testing.assert_close(critic.forward_detached(inputs)[0], expected[0] + 1)


def test_lora_dropout_modes_merged_dense_target_and_runtime_only_opt_in():
    critic = _critic(dropout=0.5)
    assert ensemble_vmap.ensemble_vmap_spec(critic.modules_list, layers.NormedLinear) is None
    critic[1].load_state_dict(critic[0].state_dict())
    critic.enable_lora_vmap()
    inputs = torch.randn(64, 7, dtype=torch.float64)
    rng = torch.get_rng_state()
    values = critic(inputs)
    assert not torch.equal(values[0], values[1])
    torch.set_rng_state(rng)
    torch.testing.assert_close(critic.forward_detached(inputs), values)
    critic.eval()
    target = lora.dense_lora_rl_critic(critic)
    assert target._vmap_preflight is None
    assert deepcopy(critic)._vmap_preflight is None
    assert not any(isinstance(layer, lora.LoRARLLinear) for layer in target.modules())
    rng = torch.get_rng_state()
    torch.testing.assert_close(critic(inputs), target(inputs), rtol=2e-9, atol=2e-10)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("reason", ["dense", "loop", "hook", "override", "modes", "scale"])
def test_lora_preflight_rejects_incompatible_heads(reason):
    critic = _critic(None if reason == "dense" else "input_hidden", dropout=0.2)
    if reason == "loop":
        critic = layers.Ensemble(critic.modules_list, backend="loop")
    elif reason == "hook":
        critic[0][0].base.ln.register_forward_hook(lambda module, inputs, output: output + 1)
    elif reason == "override":
        critic[0][0].forward = lambda x: x
    elif reason == "modes":
        critic[1][0].base.dropout.eval()
    elif reason == "scale":
        critic[0][0].scaling += 1
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="homogeneous"):
        critic.enable_lora_vmap()
    assert torch.equal(torch.get_rng_state(), rng)


def test_strict_cpu_q10_worker_adapts_and_resets_without_fallback(strict_aot):
    model = _tiny_model(
        q_representation="distributional", num_q=10, q_pair_size=10,
        inner_q_actor_reduction="mean_all", inner_q_target_reduction="min_all",
        outer_q_actor_reduction="mean_all", outer_q_target_reduction="min_all",
        inner_critic_adaptation="lora_rl", inner_critic_lora_rank=4, dropout=0.2,
        inner_updates_per_round=2, inner_rounds=1, inner_critic_target_tau=1.0,
        compile=True, compile_strict=True,
    )
    try:
        engine = model.agent.inner_engine
        # Exercise the same worker code on CPU without CUDA graph capture.
        engine.cfg.inner_cuda_graph = True
        engine._whole_graph_worker = True
        before = deepcopy(model.agent.model.state_dict())
        ids = None
        for _ in range(2):
            action = model.agent.act(torch.zeros(3), collect_diagnostics=False)
            assert torch.isfinite(action).all()
            state = engine._action_pool
            current = tuple(map(id, state.critic.parameters()))
            assert ids is None or current == ids
            ids = current
            assert all(not value for value in engine._compile_fallback_metrics().values())
            assert any(torch.count_nonzero(m.lora_B) for m in state.critic.modules()
                       if isinstance(m, lora.LoRARLLinear))
            assert all(m.base.weight.grad is None for m in state.critic.modules()
                       if isinstance(m, lora.LoRARLLinear))
            torch.testing.assert_close(state.critic_target.state_dict(),
                                       lora.dense_lora_rl_critic(state.critic).state_dict())
        torch.testing.assert_close(model.agent.model.state_dict(), before, rtol=0, atol=0)
        counts = dict(strict_aot)
        assert counts["_sac_critic_kernel"] >= 1
        assert counts["_sac_actor_kernel"] >= 1
    finally:
        model.env.close()
