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


def test_legacy_overlay_uses_only_replacement_pairs(tmp_path):
    rerun = tmp_path / "symlog"
    rerun.mkdir()
    for args in product(report.TASKS, report.REPLICAS, report.ITERATIONS, report.MODES):
        _result(tmp_path, *args, commit=report.MAIN_COMMIT, release=report.RELEASE)
    assert report.main([str(tmp_path), "--require-complete"]) == 0
    original = (tmp_path / "report/summary.json").read_bytes()
    _result(rerun)  # A stray file outside the three replacements must be ignored.
    argv = [str(tmp_path), "--legacy-root", str(rerun), "--require-complete"]
    assert report.main(argv) == 1
    partial = json.loads((rerun / "report/summary.json").read_text())
    assert partial["pairs"] == 72 and len(partial["missing"]) == 24
    for task in ("humanoid-run", "humanoid-stand", "humanoid-walk"):
        for budget, mode in product(report.ITERATIONS, report.MODES):
            _result(rerun, task, 3, budget, mode, commit="e"*40, release=report.RELEASE,
                    input_transform="symlog", returns=[755]*10)
    assert report.main(argv) == 0
    assert (tmp_path / "report/summary.json").read_bytes() == original
    combined = json.loads((rerun / "report/summary.json").read_text())
    assert combined["complete"] and combined["legacy_commit"] == "e"*40
    changed = [r for r in combined["replicas"] if r["input_transform"] == "symlog"]
    assert len(changed) == 12 and all(r["warm"] == r["cold"] == 755 for r in changed)
    page = (rerun / "report/index.html").read_text()
    assert "inferred symlog" in page and report.MAIN_COMMIT in page and "e"*40 in page


@pytest.mark.parametrize("task,overrides,field", [
    ("dog-run", dict(commit="e"*40), "commit"),
    ("dog-run", dict(release="wrong"), "release"),
    ("humanoid-run", dict(release="wrong"), "release"),
    ("humanoid-run", dict(commit=report.MAIN_COMMIT), "legacy commit"),
    ("humanoid-run", dict(commit="x"*40), "legacy commit"),
    ("humanoid-run", dict(commit="f"*40), "legacy commit"),
    ("humanoid-run", dict(input_transform="raw"), "input_transform"),
])
def test_legacy_overlay_rejects_inconsistent_sources(tmp_path, task, overrides, field):
    rerun = tmp_path / "symlog"
    rerun.mkdir()
    legacy = dict(release=report.RELEASE, input_transform="symlog", commit="e"*40)
    _result(rerun, "humanoid-stand", 3, **legacy)
    if task == "dog-run":
        _result(tmp_path, **{**dict(release=report.RELEASE, commit=report.MAIN_COMMIT), **overrides})
    else:
        _result(rerun, task, 3, **{**legacy, **overrides})
    with pytest.raises(ValueError, match=field):
        report.collect(tmp_path, rerun)


def test_legacy_requires_separate_report(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        report.collect(tmp_path, tmp_path)
