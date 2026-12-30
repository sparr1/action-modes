import csv
import json
from itertools import product

import pytest

from slurm import tdmpc2_warmstart_report as report


def _result(root, task="dog-run", replica=1, iterations=1, mode="warm", **overrides):
    path = root / "results" / f"{task}-{replica}-i{iterations}-{mode}.json"
    path.parent.mkdir(exist_ok=True)
    data = dict(task=task, replica=replica, iterations=iterations, mode=mode,
                checkpoint_sha256=str(replica)*64, commit="a"*40, seed=55,
                returns=[100 + (replica if mode == "warm" else 0)] * 10,
                lengths=[500]*10, initial_obs_sha256=[f"{i:064x}" for i in range(10)],
                first_action_sha256=["b"*64]*10, decision_ms=12.3, gpu="H100")
    path.write_text(json.dumps({**data, **overrides}), encoding="utf-8")


def test_complete_campaign(tmp_path):
    for args in product(report.TASKS, (1, 2, 3), (1, 2, 4, 8), ("warm", "cold")):
        _result(tmp_path, *args)
    assert report.main([str(tmp_path), "--require-complete"]) == 0
    folder = tmp_path / "report"
    result = json.loads((folder / "summary.json").read_text())
    assert result["complete"] and result["pairs"] == 84
    assert len(result["summary"]) == 28
    for cell in result["summary"]:
        assert cell["replicas"] == cell["warm_wins"] == 3
        assert cell["warm"] == 102 and cell["cold"] == 100
        assert cell["delta"] == 2 and cell["delta_sd"] == 1
    for name, count in (("episodes", 840), ("replicas", 84), ("summary", 28)):
        with (folder / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == count
    page = (folder / "index.html").read_text()
    assert page.count("<svg") == 7 and "hopper" not in page


def test_partial_pairs_and_nonfatal_first_action_differences(tmp_path):
    _result(tmp_path, replica=2)
    assert report.main([str(tmp_path)]) == 0
    assert report.collect(tmp_path)["pairs"] == 0
    _result(tmp_path, returns=list(range(10)))
    _result(tmp_path, mode="cold", gpu="A100",
            first_action_sha256=["b"*64]*9 + ["d"*64])
    assert report.main([str(tmp_path), "--require-complete"]) == 1
    data = json.loads((tmp_path / "report/summary.json").read_text())
    assert not data["complete"] and len(data["missing"]) == 165
    assert data["pairs"] == 1 and len(data["episodes"]) == 10
    assert data["summary"][0]["delta"] == -95.5
    assert data["summary"][0]["delta_sd"] is None
    assert data["summary"][0]["action_mismatches"] == 1
    assert data["episodes"][-1]["first_action_match"] is False
    page = (tmp_path / "report/index.html").read_text()
    assert "First actions differ" in page and "H100 / A100" in page


@pytest.mark.parametrize("override,field", [
    (dict(seed=56), "seed"),
    (dict(checkpoint_sha256="c"*64), "checkpoint_sha256"),
    (dict(commit="e"*40), "commit"),
    (dict(initial_obs_sha256=["b"*64]*10), "initial observations"),
    (dict(returns=[float("nan")]*10), "returns"),
    (dict(lengths=[499]*10), "lengths"),
    (dict(first_action_sha256=["a"*64]*9), "first_action_sha256"),
])
def test_invalid_results_are_rejected(tmp_path, override, field):
    _result(tmp_path)
    _result(tmp_path, mode="cold", **override)
    with pytest.raises(ValueError, match=field):
        report.collect(tmp_path)
