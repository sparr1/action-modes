"""Opt-in dense SAC execution, including outer pretraining and transfer."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from RL.tdmpc2_core.ambi_agent import AMBITDMPC2Agent
from tests.test_ambi_root_local_sac import _build_cfg, _tiny_params
from tests.test_ensemble_vmap_integration import _ResidentBatch
from tests.test_lora_rl_vmap import strict_aot
from tests.test_pave_integration import _batch
from tests.test_tdambi_checkpoint import make_tdambi
from utils.ambi_research import load_preset_matrix, resolve_preset
from utils.eval_series_data import planner_identity
from utils.resume_identity import scientific_trial_parameters


ALGORITHM = "AMBITDMPC2/AMBITDMPC2"
MODES = ("batched", "packed", "selective")
MATRIX = Path(__file__).resolve().parents[1] / "configs/research/ambi_humanoid_walk_q10_1m_factorial_grid.json"


def _params(**overrides):
    params = _tiny_params(
        q_representation="distributional", num_q=10, q_pair_size=10,
        outer_q_target_reduction="min_all", inner_q_target_reduction="min_all",
        outer_q_actor_reduction="mean_all", inner_q_actor_reduction="mean_all",
        mppi_terminal_q_reduction="min_all", critic_ensemble_backend="vmap",
        outer_critic_target="reward_only", inner_sac_critic_target="reward_only",
        inner_finite_horizon=True, inner_critic_updates_per_round=2,
        inner_actor_updates_per_round=1, inner_temperature_mode="inherit_outer",
        dropout=0.01, inner_critic_dropout_enabled=True, ent_coef=0.0021,
        wandb=False, wandb_mode="disabled",
    )
    params.pop("inner_updates_per_round")
    params.update(overrides)
    return params


def _agent(**overrides):
    return AMBITDMPC2Agent(_build_cfg(**_params(**overrides)))


def test_default_preserves_resume_checkpoint_and_planner_identity():
    def identities(**overrides):
        params = _params(**overrides)
        agent = _agent(**overrides)
        return (
            scientific_trial_parameters({"alg": ALGORITHM, "alg_params": params}),
            agent._critic_target_spec(),
            planner_identity(vars(agent.cfg), {}, ALGORITHM, "mean"),
        )

    historical = identities()
    assert historical == identities(inner_critic_execution="standard")
    assert "inner_critic_execution" not in historical[0]["alg_params"]
    assert "inner_critic_execution" not in historical[1]
    assert "inner_critic_execution" not in historical[2]["settings"]
    for mode in MODES:
        resume, provenance, planner = identities(inner_critic_execution=mode.upper())
        assert resume["alg_params"]["inner_critic_execution"] == mode
        assert provenance["inner_critic_execution"] == mode
        assert planner["settings"]["inner_critic_execution"] == mode


@pytest.mark.parametrize("mode", MODES)
def test_outer_preflight_portable_transfer_and_exact_resume(mode):
    standard = _agent()
    accelerated = _agent(inner_critic_execution=mode)
    weights = deepcopy(standard.checkpoint_state())
    assert all(q._vmap_preflight is None for q in (standard.model._Qs, standard.model._target_Qs))
    accelerated.load(weights)
    for name in ("_Qs", "_target_Qs"):
        critic = getattr(accelerated.model, name)
        assert critic._vmap_preflight == "dense"
        torch.testing.assert_close(critic.state_dict(), getattr(standard.model, name).state_dict())
    standard.load(deepcopy(accelerated.checkpoint_state()))
    assert standard.model._Qs._vmap_preflight is None
    saved = deepcopy(accelerated.training_state_dict())
    with pytest.raises(ValueError, match="critic-target specification"):
        standard.load_training_state_dict(saved)
    restored = _agent(inner_critic_execution=mode)
    restored.load_training_state_dict(saved)
    assert restored.model._Qs._vmap_preflight == restored.model._target_Qs._vmap_preflight == "dense"


def test_compiled_outer_update_batches_before_first_inner_action(strict_aot):
    agent = _agent(inner_critic_execution="batched", compile=True, compile_strict=True)
    assert agent.model._Qs._vmap_preflight == agent.model._target_Qs._vmap_preflight == "dense"
    result = agent.update(_ResidentBatch(_batch(agent)))
    assert result["compile_fallback"] == 0
    assert ("_outer_update_kernel", 1) in strict_aot
    assert ("_forward_detached_eager", 1) in strict_aot
    assert ("_forward_eager", 1) in strict_aot
    # Loading into an already traced learner must not attempt a late preflight.
    agent.load(deepcopy(agent.checkpoint_state()))
    assert agent.model._Qs._vmap_preflight == agent.model._target_Qs._vmap_preflight == "dense"


@pytest.mark.parametrize("mode", [None, True, 1, "", "unknown"])
def test_unknown_execution_is_rejected(mode):
    with pytest.raises(ValueError, match="inner_critic_execution"):
        _build_cfg(**_params(inner_critic_execution=mode))


def test_native_tdambi_rejects_accelerated_sac():
    with pytest.raises(ValueError, match="inner_critic_execution"):
        make_tdambi(inner_critic_execution="batched")


@pytest.mark.parametrize("override", [
    {"critic_ensemble_backend": "loop"}, {"inner_finite_horizon": False},
    {"inner_critic_scope": "episode"}, {"inner_actor_initialization": "random"},
    {"inner_horizon_conditioning": "one_hot"}, {"inner_critic_target_initialization": "outer_target"},
    {"inner_critic_adaptation": "lora_rl", "inner_critic_lora_rank": 4,
     "inner_critic_initialization": "random"},
    {"aux_return_mode": "sac"}, {"inner_sac_critic_target": "entropy_augmented"},
    {"outer_critic_target": "entropy_augmented"}, {"use_sde": True},
    {"inner_bootstrap_source": "outer_target"}, {"inner_actor_writeback_coef": 0.2},
])
def test_unsupported_optimizations_are_rejected(override):
    with pytest.raises(ValueError):
        _build_cfg(**_params(inner_critic_execution="batched", **override))


@pytest.mark.parametrize("override", [
    {"mppi_terminal_q_reduction": "mean_all"},
    {"inner_q_target_reduction": "min_pair", "mppi_terminal_q_reduction": "min_pair"},
    {"inner_log_std_min": -9.0}, {"inner_log_std_max": 1.0},
    {"inner_log_std_mapping": "tdmpc2_tanh"},
])
def test_selective_requires_compatible_continuations(override):
    for mode in ("batched", "packed"):
        _build_cfg(**_params(inner_critic_execution=mode, **override))
    with pytest.raises(ValueError, match="inner_critic_execution"):
        _build_cfg(**_params(inner_critic_execution="selective", **override))


def test_checkpoint_matrix_accepts_execution_override_without_changing_source():
    context = SimpleNamespace(source="weights", experiment_params={}, trial_run_params={
        "alg": ALGORITHM, "env": "DMControl-v0",
        "alg_params": _params(train_unroll_horizon=3, outer_planning_horizon=3),
    })
    matrix = load_preset_matrix(MATRIX)
    matrix["shared_alg_params"]["inner_critic_execution"] = "selective"
    resolved = resolve_preset(MATRIX, "ablation/j8-c16-a4", matrix, checkpoint_context=context)
    params = resolved["algorithm_config"]["alg_params"]
    cfg = _build_cfg(**params)
    assert cfg.inner_critic_execution == "selective"
    assert cfg.inner_critic_updates_per_action == 128
    assert cfg.inner_actor_updates_per_action == 32
    assert cfg.inner_cuda_graph and cfg.compile_strict and not cfg.wandb
    assert "inner_critic_execution" not in context.trial_run_params["alg_params"]


@pytest.mark.parametrize("mode", ("lora_ema", "lora_cached", "lora_merged"))
def test_lora_weight_reuse_requires_fresh_online_adapters_and_per_step_ema(mode):
    settings = _params(inner_critic_execution=mode, inner_critic_adaptation="lora_rl",
                       inner_critic_lora_rank=4, inner_critic_target_update_interval=1)
    cfg = _build_cfg(**settings)
    assert cfg.inner_critic_execution == mode
    assert _agent(**settings)._critic_target_spec()["inner_critic_execution"] == mode
    for override in ({"inner_critic_adaptation": "clone"},
                     {"inner_critic_initialization": "random"},
                     {"inner_critic_target_update_interval": 2}):
        with pytest.raises(ValueError, match="inner_critic_execution"):
            _build_cfg(**dict(settings, **override))
