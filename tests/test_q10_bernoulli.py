from types import SimpleNamespace

import pytest
import torch

from slurm import q10_bernoulli as study
from slurm.q10_transfer import load_preset_matrix


def test_walk_design_and_common_random_numbers():
    rows = [study.cell(i) for i in range(24)]
    for ix in (-1, True, 87, 4.5):
        with pytest.raises(ValueError):
            study.cell(ix)
    assert {r["task"] for r in rows} == {"humanoid-walk"}
    assert {r["actor_rho"] for r in rows} == {0.}
    for seed in (55, 56, 57):
        group = [r for r in rows if r["training_seed"] == seed]
        assert len(group) == 8
        assert {(r["J"], r["method"], r["critic_rho"]) for r in group} == {
            (2, method, p) for method in ("blend", "bernoulli") for p in (.25, .5, .75)
        } | {(2, "fresh", 0.), (3, "fresh", 0.)}
        assert {r["mask_seed"] for r in group if r["method"] == "bernoulli"} == {810000+seed}
    matrix = load_preset_matrix(study.MATRIX)
    ev = matrix["evaluation"]
    assert ev["controller_seed"] == ev["environment_seed"] == study.SEED == 155
    assert ev["episode_sampling"] == "consecutive" and ev["num_episodes"] == 10
    assert matrix["shared_alg_params"]["inner_critic_bernoulli_p"] == 0.
    assert not matrix["shared_alg_params"]["compile"]


def test_only_eligible_actions_have_retention():
    b = study.cell(2)
    b.update(retention_history=[0., .499, .501, 0., .502, .499])
    study.validate_history(b, 2, 3)
    for invalid in ([0., .5, .5]*2, [0., .5], [0., .5, .49, .1, .51, .52],
                    [0., .71, .72]*2, [0., .5, float('nan')]*2):
        with pytest.raises(RuntimeError):
            study.validate_history(dict(b, retention_history=invalid), 2, 3)
    with pytest.raises(RuntimeError):
        study.validate_history(dict(b, method="blend"), 2, 3)


def test_mask_audit_rejects_wrong_weights_and_rng():
    actor, base, initial = (torch.nn.Linear(7, 4) for _ in range(3))
    rng = torch.Generator().manual_seed(13)
    before = rng.get_state()
    previous = {name:torch.ones_like(p) for name,p in base.named_parameters()}
    state = SimpleNamespace(_actor_base=actor, _critic_base=base)
    with torch.no_grad():
        for name, p in initial.named_parameters():
            mask = torch.rand(p.shape, generator=rng) < .5
            p.copy_(torch.where(mask, previous[name], base.get_parameter(name)))
    args = ((actor, initial), (None, previous), state, .5, before)
    study.verify_mask(*args, rng.get_state())
    with pytest.raises(RuntimeError, match="RNG"):
        study.verify_mask(*args, before)
    with torch.no_grad():
        initial.weight.add_(1.)
    with pytest.raises(RuntimeError, match="mask mismatch"):
        study.verify_mask(*args, rng.get_state())


def test_budget_extension_preserves_original_ids_and_only_varies_rounds():
    assert len(study.GRID) == len(set(study.GRID)) == 87
    matrix = load_preset_matrix(study.MATRIX)
    variants = matrix["comparisons"]["ablation"]["variants"]
    assert set(variants) == {"j1", "j2", "j3", "j4", "j8"}
    for j in (1, 2, 3, 4, 8):
        assert variants[f"j{j}"]["alg_params"] == {"inner_rounds": j}
    for group, seed in enumerate((55, 56, 57)):
        assert study.cell(8 * group + 3)["J"] == 3
        for block, j in enumerate((1, 4, 8)):
            for arm, original in enumerate((0, 1, 2, 4, 5, 6, 7)):
                base = study.cell(8 * group + original)
                assert base["training_seed"] == seed and base["J"] == 2
                ix = 24 + 21 * block + 7 * group + arm
                assert study.cell(ix) == dict(base, index=ix, J=j)
