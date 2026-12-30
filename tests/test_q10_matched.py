import pytest
import numpy as np
from slurm import q10_matched as q


def test_matched_groups():
    cases = [q.reference_cell(i) for i in range(6)]
    assert len({(x['task'],x['training_seed']) for x in cases}) == 6
    assert all(x['J'] == 8 and x['actor_rho'] == x['critic_rho'] == 0 for x in cases)
    assert len(set(q.ARMS)) == 9
    assert q.DECISIONS == (0,125,250,375)
    with pytest.raises(ValueError):
        q.reference_cell(-1)
    with pytest.raises(ValueError):
        q.reference_cell(6)


def test_complete_finite_prefix_scores():
    curve = {j:dict(mean_action_value=2., stochastic_value=-1.) for j in (0,1,2,4,8)}
    q.check_curve(curve)
    curve[1]['stochastic_value'] = np.nan
    with pytest.raises(ValueError):
        q.check_curve(curve)
    del curve[1]
    with pytest.raises(ValueError):
        q.check_curve(curve)
