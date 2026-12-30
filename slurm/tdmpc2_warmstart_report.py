"""Summarize paired TD-MPC2 warm/cold evaluations from CAMPAIGN_ROOT/results."""

import argparse
import csv
import html
import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile

TASKS = ("dog-run", "dog-trot", "dog-stand", "dog-walk",
         "humanoid-run", "humanoid-stand", "humanoid-walk")
REPLICAS = (1, 2, 3)
ITERATIONS = (1, 2, 4, 8)
MODES = ("warm", "cold")
EPISODES = 10
MAIN_COMMIT = "a360141011bbfb7f021fa207aecc1bc3f39614bc"
RELEASE = "8fb2a82efb3bae96941da440128fe1332e4394fd"
LEGACY = {("humanoid-run", 3), ("humanoid-stand", 3), ("humanoid-walk", 3)}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _read(path, task, replica, iterations, mode):
    row = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(row, dict):
        raise ValueError(f"{path}: expected a JSON object")
    for key, expected in dict(task=task, replica=replica, iterations=iterations,
                              mode=mode, seed=55).items():
        if type(row.get(key)) is not type(expected) or row[key] != expected:
            raise ValueError(f"{path}: expected {key}={expected!r}")
    for key in ("commit", "gpu"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{path}: invalid {key}")
    if not _finite(row.get("decision_ms")) or row["decision_ms"] <= 0:
        raise ValueError(f"{path}: invalid decision_ms")
    for key in ("returns", "lengths", "initial_obs_sha256", "first_action_sha256"):
        if not isinstance(row.get(key), list) or len(row[key]) != EPISODES:
            raise ValueError(f"{path}: expected {EPISODES} values for {key}")
    if not all(map(_finite, row["returns"])) or row["lengths"] != [500] * EPISODES:
        raise ValueError(f"{path}: invalid returns or lengths")
    for digest in [row.get("checkpoint_sha256"), *row["initial_obs_sha256"],
                   *row["first_action_sha256"]]:
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: invalid SHA256 digest")
    return row


def collect(root, legacy_root=None):
    """Use only complete pairs. Each replica contributes one mean to a task cell."""
    missing, episodes, replicas, summary = [], [], [], []
    checkpoints = {}
    merge = legacy_root is not None
    if merge and (root / "report").resolve() == (legacy_root / "report").resolve():
        raise ValueError("The legacy report must have a separate directory")
    commit = MAIN_COMMIT if merge else None
    legacy_commit = None
    for task, iterations in product(TASKS, ITERATIONS):
        cell = []
        for replica in REPLICAS:
            stem = f"{task}-{replica}-i{iterations}"
            legacy = merge and (task, replica) in LEGACY
            source = legacy_root if legacy else root
            pair = {}
            for mode in MODES:
                path = source / "results" / f"{stem}-{mode}.json"
                if not path.exists():
                    missing.append(path.name)
                    continue
                row = _read(path, task, replica, iterations, mode)
                if merge and row.get("release") != RELEASE:
                    raise ValueError(f"{path}: incorrect release")
                if legacy:
                    if row.get("input_transform") != "symlog":
                        raise ValueError(f"{path}: expected symlog input_transform")
                    revision = row["commit"]
                    if revision == MAIN_COMMIT or not re.fullmatch("[0-9a-f]{40}", revision):
                        raise ValueError(f"{path}: invalid legacy commit")
                    if legacy_commit is None:
                        legacy_commit = revision
                    if revision != legacy_commit:
                        raise ValueError(f"{path}: inconsistent legacy commit")
                else:
                    if merge and row.get("input_transform", "raw") != "raw":
                        raise ValueError(f"{path}: expected raw input_transform")
                    if commit is None:
                        commit = row["commit"]
                    if row["commit"] != commit:
                        raise ValueError(f"{path}: inconsistent commit")
                sha = row["checkpoint_sha256"]
                if checkpoints.setdefault((task, replica), sha) != sha:
                    raise ValueError(f"{path}: inconsistent checkpoint_sha256")
                pair[mode] = row
            if len(pair) < 2:
                continue
            warm, cold = pair["warm"], pair["cold"]
            if warm["initial_obs_sha256"] != cold["initial_obs_sha256"]:
                raise ValueError(f"{stem}: mismatched initial observations")
            identity = dict(task=task, iterations=iterations, replica=replica)
            if merge:
                identity.update(input_transform="symlog" if legacy else "raw", commit=warm["commit"])
            differences = 0
            for index, (w, c) in enumerate(zip(warm["returns"], cold["returns"])):
                match = warm["first_action_sha256"][index] == cold["first_action_sha256"][index]
                differences += int(not match)
                episodes.append(dict(**identity, episode=index + 1, warm=w, cold=c,
                                     delta=w-c, first_action_match=match))
            w, c = fmean(warm["returns"]), fmean(cold["returns"])
            result = dict(**identity, warm=w, cold=c, delta=w-c,
                          warm_ms=warm["decision_ms"], cold_ms=cold["decision_ms"],
                          warm_gpu=warm["gpu"], cold_gpu=cold["gpu"],
                          action_mismatches=differences, checkpoint_sha256=sha)
            cell.append(result)
            replicas.append(result)
        deltas = [r["delta"] for r in cell]
        means = {key: fmean(r[key] for r in cell) if cell else None
                 for key in ("warm", "cold", "delta", "warm_ms", "cold_ms")}
        summary.append(dict(task=task, iterations=iterations, replicas=len(cell),
                            **means, delta_sd=stdev(deltas) if len(cell) > 1 else None,
                            warm_wins=sum(d > 0 for d in deltas),
                            action_mismatches=sum(r["action_mismatches"] for r in cell)))
    expected = len(TASKS) * len(ITERATIONS) * len(REPLICAS)
    extra = (dict(legacy_commit=legacy_commit, release=RELEASE,
                  legacy_input_transform="symlog", legacy_checkpoints=sorted(LEGACY))
             if merge else {})
    return dict(**extra, complete=not missing, commit=commit, seed=55, episodes_per_replica=EPISODES,
                pairs=len(replicas), expected_pairs=expected, missing=missing,
                summary=summary, replicas=replicas, episodes=episodes)


def _curve(rows):
    # Four equally spaced budgets on a log2 axis. Leave missing budgets unconnected.
    svg = ['<svg viewBox="0 0 340 184" role="img" aria-label="Mean episode return by iterations">']
    for score in (0, 250, 500, 750, 1000):
        y = 154 - score * .14
        svg.append(f'<text x="0" y="{y+4}">{score}</text>'
                   f'<path stroke="#dee4ed" d="M40 {y}h280"/>')
    for i, row in enumerate(rows):
        svg.append(f'<text x="{42+90*i}" y="175">{row["iterations"]}</text>')
    for key, color in (("cold", "#375bb9"), ("warm", "#bd4c08")):
        previous = None
        for i, row in enumerate(rows):
            if row[key] is None:
                previous = None
                continue
            point = f'{45+90*i} {154-row[key]*.14:.3f}'
            if previous:
                svg.append(f'<path stroke="{color}" stroke-width="2" d="M{previous}L{point}"/>')
            x, y = point.split()
            svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
            previous = point
    return "".join(svg) + "</svg>"


def _page(data):
    content = ["""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TD-MPC2 warm start</title><style>
body{font:16px system-ui;color:#14263d;max-width:1100px;margin:2em auto;padding:0 1em}
article{display:flex;flex-wrap:wrap;align-items:center;gap:20px;overflow:auto}
svg{width:340px;max-width:100%;font:12px system-ui;fill:#46566c}
table{font-variant-numeric:tabular-nums;border-collapse:collapse;flex:1}
td,th{padding:.55em;text-align:right;border-bottom:1px solid #dee4ed;white-space:nowrap}
h2{border-top:1px solid #dee4ed;padding-top:1em}aside{color:#972f07}pre{overflow:auto}
</style><h1>TD-MPC2 warm start</h1>""",
               f'<strong>{data["pairs"]} / {data["expected_pairs"]} paired evaluations</strong>'
               f' · {len(data["missing"])} files pending',
               """<p>Each replica contributes its mean over ten episodes, starting with seed 55.
Only complete pairs count. Curves show mean return by planning iterations.
Δ is warm minus cold. SD describes the paired differences across replicas.</p>"""]
    if "legacy_commit" in data:
        content[0] = content[0].replace("TD-MPC2 warm start", "TD-MPC2 warm start with inferred symlog inputs")
        content.append("<aside>For replica 3 of humanoid-run, humanoid-stand and humanoid-walk, "
                       "this analysis uses a separate run with an inferred symlog input transform. "
                       "All other checkpoints use raw observations. Missing reruns stay pending.</aside>")
    warnings = [f'{r["task"]} replica {r["replica"]}, {r["iterations"]} iterations '
                f'({r["warm_gpu"]} / {r["cold_gpu"]}) — {r["action_mismatches"]} of 10'
                for r in data["replicas"] if r["action_mismatches"]]
    if warnings:
        content.append("<aside><b>First actions differ bitwise</b>. Check GPU differences."
                       "<pre>" + html.escape("\n".join(warnings)) + "</pre></aside>")
    for task in TASKS:
        rows = [r for r in data["summary"] if r["task"] == task]
        content.extend([f"<h2>{task}</h2><article>", _curve(rows),
                        '<table><tr><th>Iterations</th><th>Pairs</th><th style="color:#bd4c08">Warm</th>'
                        '<th style="color:#375bb9">Cold</th><th>Δ</th><th>SD</th><th>Warm wins</th></tr>'])
        for row in rows:
            scores = [f'{row[key]:.2f}' if row[key] is not None else "—"
                      for key in ("warm", "cold", "delta", "delta_sd")]
            wins = row["warm_wins"] if row["replicas"] else "—"
            values = [row["iterations"], f'{row["replicas"]}/3', *scores, wins]
            content.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
        content.append("</table></article>")
    if data["missing"]:
        content.append("<details><summary>Pending results</summary><pre>"
                       + "\n".join(data["missing"]) + "</pre></details>")
    if "legacy_commit" in data:
        content.append(f'<p>Raw input commit <code>{data["commit"]}</code><br>'
                       f'Symlog input commit <code>{data["legacy_commit"] or "pending"}</code><br>'
                       f'Weight release <code>{data["release"]}</code></p>')
    else:
        content.append("<p>Source commit <code>" + html.escape(data["commit"] or "pending") + "</code></p>")
    return "\n".join(content)


def write_report(root, data):
    output = root / "report"
    output.mkdir(exist_ok=True)
    fields = dict(
        summary=list(data["summary"][0]),
        replicas="task iterations replica warm cold delta warm_ms cold_ms warm_gpu cold_gpu action_mismatches checkpoint_sha256".split(),
        episodes="task iterations replica episode warm cold delta first_action_match".split(),
    )
    if "legacy_commit" in data:
        for name in ("replicas", "episodes"):
            fields[name].extend(["input_transform", "commit"])
    for filename in ("episodes.csv", "replicas.csv", "summary.csv", "summary.json", "index.html"):
        with NamedTemporaryFile("w", dir=output, encoding="utf-8", newline="", delete=False) as f:
            if filename.endswith(".csv"):
                name = filename.split(".")[0]
                writer = csv.DictWriter(f, fieldnames=fields[name])
                writer.writeheader()
                writer.writerows(data[name])
            elif filename.endswith(".json"):
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
            else:
                f.write(_page(data))
        Path(f.name).replace(output / filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--legacy-root", type=Path,
                        help="Use humanoid replica 3 symlog runs here and write the combined report here")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    destination = args.legacy_root or args.root
    try:
        data = collect(args.root, args.legacy_root)
        write_report(destination, data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    mismatches = sum(r["action_mismatches"] for r in data["summary"])
    print(f'{data["pairs"]}/{data["expected_pairs"]} pairs, {len(data["missing"])} pending files, '
          f'{mismatches} first-action mismatches. See {destination / "report/index.html"}')
    return int(args.require_complete and not data["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
