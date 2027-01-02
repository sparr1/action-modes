"""Protocol and independent warm-start checks for the frozen Walk LoRA comparison."""
import json

import numpy as np
import pytest
import torch

from slurm import q10_lora_transfer as q
from tests.test_lora_critic_execution import _worker
from tests.test_lora_transfer_graph import _cpu_controller, _solve


def test_factorial_and_fresh_controls():
    rows = [q.cell(i) for i in range(len(q.GRID))]
    assert len(set(q.GRID)) == len(rows) == 27
    for i in [-1, True, 27, 0.0]:
        with pytest.raises(ValueError):
            q.cell(i)
    for seed in (55, 56, 57):
        for j in (2, 4, 8):
            arms = [r for r in rows if r['J'] == j and r['training_seed'] == seed]
            assert [(r['method'], r['adapter_rho'], r['auxiliary_rho']) for r in arms] == [
                ('fresh', 0., 0.), ('adapters', .5, 0.), ('auxiliary', 0., .5), ('full', .5, .5)
            ][:1 if j == 8 else 4]
            assert all(r['actor_rho'] == 0 and r['rank'] == 32 and
                       r['task'] == 'humanoid-walk' and r['checkpoint_step'] == 300_000 for r in arms)


def test_recipe_and_dose():
    cfg = q.load_preset_matrix(q.MATRIX)
    assert cfg['evaluation']['environment_seed'] == cfg['evaluation']['controller_seed'] == q.SEED == 255
    assert cfg['evaluation']['episode_sampling'] == 'consecutive'
    assert cfg['evaluation']['num_episodes'] == 10 and cfg['evaluation']['max_steps'] == 500
    assert len(set(q.PROBE_STEPS)) == 22 and {0, 1, 499} <= set(q.PROBE_STEPS)
    for j in [2, 4, 8]:
        params = dict(cfg['shared_alg_params'])
        params.update(cfg['comparisons']['ablation']['variants'][f'j{j}']['alg_params'])
        assert params['inner_critic_lora_rank'] == 32 and params['inner_critic_execution'] == 'packed'
        assert params["inner_cuda_graph"] and not params["compile"] and not params["compile_strict"]
        assert not params['wandb'] and params['wandb_mode'] == 'disabled'
        work = q.workload(params)
        assert work['inner_critic_optimizer_steps'] == work['inner_critic_target_updates'] == 16*j
        assert work['inner_actor_optimizer_steps'] == 4*j
        assert work['inner_model_steps'] == 384*j
        assert work['inner_replay_draws'] == 5120*j


@pytest.mark.parametrize("index", range(4))
def test_audit_accepts_real_transfer_and_rejects_corruption(index):
    row = q.cell(index)
    ctrl = _cpu_controller(_worker("packed"), row["method"], .5)
    worker = ctrl.runner.engine
    root = torch.randn(1, worker.cfg.latent_dim)
    _solve(ctrl, root)
    first = ctrl.raw_snapshot()
    q.verify_mix(first, None, worker, (0., 0.))
    donor = {k: v.detach().clone() for k, v in first[3].named_parameters()}
    _solve(ctrl, root)
    second = ctrl.raw_snapshot()
    rhos = (row["adapter_rho"], row["auxiliary_rho"])
    q.verify_mix(second, donor, worker, rhos)
    next(p for n, p in second[1].named_parameters() if n.endswith('.lora_B')).add_(1.)
    with pytest.raises(RuntimeError, match="LoRA transfer mismatch"):
        q.verify_mix(second, donor, worker, rhos)


def test_result_cannot_be_replaced(tmp_path):
    p = tmp_path / 'results' / 'cell-003.json'
    q.publish(p, q.cell(3))
    with pytest.raises(FileExistsError):
        q.publish(p, q.cell(1))
    assert json.loads(p.read_text()) == q.cell(3)
    assert q.digest(np.zeros((2, 2))) != q.digest(np.zeros(4))


def test_j8_grid_matches_existing_fresh_controls():
    assert len(q.ADAPTER_GRID) == len(set(q.ADAPTER_GRID)) == 45
    for i in (-1, 45, True, .5):
        with pytest.raises(ValueError):
            q.adapter_cell(i)
    for i, old in [(30, 24), (35, 25), (40, 26)]:
        assert dict(q.adapter_cell(i), index=old) == q.cell(old)
    matrix = q.load_preset_matrix(q.MATRIX)
    for i in range(45):
        row = q.adapter_cell(i)
        assert row["rank"] == (8, 16, 32)[i//15]
        assert row["training_seed"] == 55 + i//5 % 3
        assert row["J"] == 8 and row["auxiliary_rho"] == row["actor_rho"] == 0
        assert row["adapter_rho"] == (i%5)/4
        assert row["method"] == ("adapters" if i%5 else "fresh")
        params = dict(matrix['shared_alg_params'], inner_critic_lora_rank=row["rank"])
        work = q.workload(params)
        assert work["inner_critic_trainable_params"] == (714370, 879890, 1210930)[i//15]
        assert work["inner_model_steps"] == 3072 and work["inner_replay_draws"] == 40960


@pytest.mark.parametrize('index', range(5))
def test_j8_retention_audit(index):
    row = q.adapter_cell(index)
    ctrl = _cpu_controller(_worker("packed"), row["method"], row["adapter_rho"])
    worker = ctrl.runner.engine
    root = torch.randn(1, worker.cfg.latent_dim)
    _solve(ctrl, root)
    first = ctrl.raw_snapshot()
    q.verify_mix(first, None, worker, (0., 0.))
    donor = {k: v.detach().clone() for k, v in first[3].named_parameters()}
    _solve(ctrl, root)
    q.verify_mix(ctrl.raw_snapshot(), donor, worker, (row["adapter_rho"], 0.))
    ctrl.begin_episode()
    _solve(ctrl, root)
    q.verify_mix(ctrl.raw_snapshot(), None, worker, (0., 0.))


def test_j6_only_changes_rounds_and_dependent_work():
    matrix = q.load_preset_matrix(q.MATRIX)
    assert matrix["comparisons"]["ablation"]["variants"]["j6"]["alg_params"] == {"inner_rounds": 6}
    for i in range(45):
        row = q.adapter_cell(i, rounds=6)
        assert row == dict(q.adapter_cell(i), J=6)
        params = dict(matrix['shared_alg_params'], inner_critic_lora_rank=row["rank"], inner_rounds=6)
        work = q.workload(params)
        assert work["inner_model_steps"] == 2304 and work["inner_replay_draws"] == 30720
        assert work["inner_critic_target_updates"] == work["inner_critic_optimizer_steps"] == 96
        assert work["inner_actor_optimizer_steps"] == 24
    for bad in (4, 12, True, 6.0):
        with pytest.raises(ValueError, match="six or eight"):
            q.adapter_cell(0, rounds=bad)


def test_lr_grid_matches_fresh_controls_except_adapter_lr():
    for i in (-1, True, 24, 0.):
        with pytest.raises(ValueError, match="learning-rate cell"):
            q.lr_cell(i)
    for block, control in enumerate((0, 4, 8, 12, 16, 20)):
        for offset, lr in enumerate((1e-4, 3e-4, 1e-3, 3e-3)):
            index = 4 * block + offset
            row = q.lr_cell(index)
            assert len(row.pop("lr_matrix_sha256")) == 64
            assert row == dict(q.cell(control), index=index, adapter_lr=lr)
    with pytest.raises(ValueError, match="one LoRA sweep"):
        q.evaluate(None, 0, adapter_sweep=True, lr_sweep=True)


def test_capture_rate_audit_checks_both_factors_and_dense_parameters():
    from types import SimpleNamespace
    from RL.tdmpc2_core.common.lora import LoRARLLinear
    critic = LoRARLLinear(torch.nn.Linear(5, 4), 2)
    actor = torch.nn.Linear(3, 2)
    pool = SimpleNamespace(
        actor=actor, critic=critic,
        actor_optim=torch.optim.Adam(actor.parameters(), lr=3e-4),
        critic_optim=torch.optim.AdamW([
            {"params": [critic.base.bias]},
            {"params": [critic.lora_A, critic.lora_B], "lr": 1e-3},
        ], lr=3e-4))
    assert q.check_optimizer_lrs(pool, 1e-3) == dict(
        actor=3e-4, critic=3e-4, lora_A=1e-3, lora_B=1e-3)
    pool.critic_optim.param_groups[0]["lr"] = 1e-3
    with pytest.raises(RuntimeError, match="Unexpected learning rates"):
        q.check_optimizer_lrs(pool, 1e-3)
