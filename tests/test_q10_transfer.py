import json

import numpy as np
import pytest
import torch
from slurm import q10_transfer as q
from types import SimpleNamespace


def test_complete_new_grid_no_reuse():
    cells = [q.cell(i) for i in range(len(q.GRID))]
    assert len(cells) == len(set(q.GRID)) == 216
    assert [r['index'] for r in cells] == list(range(216))
    assert len([r for r in cells if not r['actor_rho'] and not r['critic_rho']]) == 24
    assert q.TASKS == {'humanoid-walk':300000, 'humanoid-run':1000000}
    assert {c["J"] for c in cells} == {1, 2, 4, 8}
    assert {c["training_seed"] for c in cells} == {55, 56, 57}
    assert q.RHOS == (0., .5, 1.)
    for idx in [-1, True, 216, 0.0]:
        with pytest.raises(ValueError):
            q.cell(idx)


def test_matrix_and_probes():
    cfg = q.load_preset_matrix(q.MATRIX)
    assert cfg["evaluation"]["episode_sampling"] == "consecutive"
    assert cfg["evaluation"]["num_episodes"] == 10
    assert len(set(q.PROBE_STEPS)) == 22 and 0 in q.PROBE_STEPS and 1 in q.PROBE_STEPS
    for k in (1, 2, 4, 8):
        p = dict(cfg["shared_alg_params"])
        p.update(cfg["comparisons"]["ablation"]["variants"][f"j{k}"]["alg_params"])
        work = q.expected_workload(p)
        assert work["inner_critic_optimizer_steps"] == 16*k
        assert work["inner_actor_optimizer_steps"] == 4*k
        assert work["inner_model_steps"] == 384*k


def test_output_immutability(tmp_path):
    p = tmp_path / 'test' / 'a.json'
    q.publish(p, {'a':1})
    with pytest.raises(FileExistsError):
        q.publish(p, {'a':2})
    assert json.loads(p.read_text()) == {"a":1}
    assert q.digest(np.zeros((2,2))) != q.digest(np.zeros(4))


def test_verify_realized_mix():
    net = torch.nn.Linear(2,2)
    zeros = torch.nn.Linear(2,2)
    for p in zeros.parameters():
        p.data.zero_()
    state = SimpleNamespace(_actor_base=zeros, _critic_base=net)
    q.verify_mix((zeros,net), None, state, (0.,0.))
    q.verify_mix((net,net), (net.state_dict(),None), state, (1.,0.))
    with pytest.raises(RuntimeError,match="Transfer mismatch"):
        q.verify_mix((net,net), (net.state_dict(),None), state, (.5,0.))
