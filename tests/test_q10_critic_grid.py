import hashlib
import json

import pytest

from slurm import q10_critic_grid as grid
from slurm import q10_bernoulli as prior
from slurm import q10_transfer as transfer


def test_screen_and_holdout_grid():
    cells = [grid.cell(i, .625) for i in range(72)]
    assert len({(c['seed'], c['training_seed'], c['J'], c['critic_rho']) for c in cells}) == 72
    assert {c['task'] for c in cells} == {'humanoid-walk'}
    assert all(c['actor_rho'] == 0 and c['mask_seed'] is None for c in cells)
    assert len(grid.REUSED) == 15
    for i, source in grid.REUSED.items():
        assert cells[i] == dict(prior.cell(source), index=i, seed=155)
    for seed in (55, 56, 57):
        for j in (2, 4, 8):
            group = [c for c in cells if c['training_seed'] == seed and c['J'] == j]
            for stream, levels in ((155, {i/8 for i in range(9)}), (255, {0, .625})):
                assert {c['critic_rho'] for c in group if c['seed'] == stream} == (
                    {0.} if j == 8 else levels)
    for bad in (-1, 72, True, 5.5):
        with pytest.raises(ValueError):
            grid.cell(bad)
    for bad in (0., None, .123, True):
        with pytest.raises(ValueError):
            grid.cell(64, bad)
    matrix = transfer.load_preset_matrix(grid.MATRIX)
    assert matrix["evaluation"]["episode_sampling"] == "consecutive"
    assert matrix["evaluation"]["num_episodes"] == 10
    assert matrix["evaluation"]["max_steps"] == 500


def write_screen(root):
    (root / 'results').mkdir()
    refs = json.loads((grid.MATRIX.parent / "checkpoints/q10_transfer.json").read_text())
    meta = {c["training_seed"]: c for c in refs["checkpoints"] if c["task"] == "humanoid-walk"}
    for i in range(54):
        r = grid.cell(i)
        p = r["critic_rho"]
        # Equal maxima at .375 and .625. J2 alone would favor full retention.
        gain = 5. if p in (.375, .625) else 8. if p == 1. and r["J"] == 2 else 0.
        r.update(meta[r["training_seed"]], index=grid.REUSED.get(i,i), lengths=[500]*10,
                 frozen=True, backend="eager", smoke_steps=0, graph_calls=5000,
                 matrix_sha256=hashlib.sha256(grid.MATRIX.read_bytes()).hexdigest(),
                 commit=grid.BASE_COMMIT if i in grid.REUSED else 'current',
                 protocol=prior.PROTOCOL if i in grid.REUSED else grid.PROTOCOL,
                 retention_history=[], returns=[float(r["training_seed"] + gain)]*10,
                 initial_obs_sha256=list(range(10)), first_action_sha256=[r['J']]*10,
                 graph_rng_sha256=list(range(10)), outer_sha256="model", gpu="test",
                 torch_version="test")
        (root / 'results' / f'cell-{i:03}.json').write_text(json.dumps(r))


def test_selection_blind_to_validation_and_twice_budget_reference(tmp_path):
    write_screen(tmp_path)
    for i in range(54, 72):
        (tmp_path / 'results' / f'cell-{i:03}.json').write_text('must not be read')
    selected = grid.resolve(tmp_path, 67, 'current')
    assert selected["critic_rho"] == .375
    assert selected["screen_gains"][1.] == 4.
    assert selected["seed"] == 255
    assert grid.resolve(tmp_path, 54, 'current') == grid.cell(54)
    (tmp_path / 'results' / 'cell-034.json').unlink()
    with pytest.raises(FileNotFoundError):
        grid.resolve(tmp_path, 63, 'current')


@pytest.mark.parametrize("key,value", [
    ("seed",255), ("gpu","different"), ("graph_rng_sha256",["different"]*10),
    ("commit","stale"), ("returns",[float("nan")]*10), ("actor_rho",.1), ("J",2),
])
def test_reject_bad_screen(tmp_path, key, value):
    write_screen(tmp_path)
    path = tmp_path/'results'/'cell-042.json'
    path.write_text(json.dumps({**json.loads(path.read_text()),key:value}))
    with pytest.raises(ValueError):
        grid.select(tmp_path,'current')
