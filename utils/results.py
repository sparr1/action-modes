from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


LINE_RE = re.compile(r"""
    ^\s*
    (?P<algo>.+)           # algorithm name (greedy, up to last _<int>:)
    _
    (?P<trial>\d+)
    \s*:\s*
    (?P<value>[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?)  # float, incl sci
    \s*$
""", re.VERBOSE)


@dataclass(frozen=True)
class Stats:
    n: int
    mean: float
    std: float  # sample std (ddof=1). If n<2, std = nan


def sample_mean_std(xs: List[float]) -> Tuple[float, float]:
    n = len(xs)
    if n == 0:
        return (math.nan, math.nan)
    mu = sum(xs) / n
    if n < 2:
        return (mu, math.nan)
    # numerically stable enough for typical RL logs; Welford is easy too,
    # but this is fine unless values are huge or n is massive.
    var = sum((x - mu) ** 2 for x in xs) / (n - 1)  # sample variance
    return (mu, math.sqrt(var))


def parse_results_text(text: str) -> Tuple[Dict[str, List[float]], Dict[str, List[int]]]:
    values_by_algo: Dict[str, List[float]] = defaultdict(list)
    trials_by_algo: Dict[str, List[int]] = defaultdict(list)

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue

        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"Bad line format at line {lineno}: {raw!r}")

        algo = m.group("algo")
        trial = int(m.group("trial"))
        val = float(m.group("value"))

        values_by_algo[algo].append(val)
        trials_by_algo[algo].append(trial)

    return values_by_algo, trials_by_algo


def compute_stats(values_by_algo: Dict[str, List[float]]) -> Dict[str, Stats]:
    out: Dict[str, Stats] = {}
    for algo, xs in values_by_algo.items():
        mu, sd = sample_mean_std(xs)
        out[algo] = Stats(n=len(xs), mean=mu, std=sd)
    return out


def sanity_check_trials(trials_by_algo: Dict[str, List[int]]) -> None:
    """
    Optional: check for missing or duplicate trial indices per algorithm.
    """
    for algo, trials in trials_by_algo.items():
        if not trials:
            continue
        seen = set()
        dupes = sorted(t for t in trials if (t in seen) or seen.add(t))
        if dupes:
            print(f"[warn] {algo}: duplicate trial indices: {dupes}")

        mn, mx = min(trials), max(trials)
        expected = set(range(mn, mx + 1))
        missing = sorted(expected - set(trials))
        if missing:
            print(f"[warn] {algo}: missing trial indices between {mn}..{mx}: {missing}")


def summarize_file(path: str | Path) -> Dict[str, Stats]:
    text = Path(path).read_text(encoding="utf-8")
    values_by_algo, trials_by_algo = parse_results_text(text)
    sanity_check_trials(trials_by_algo)

    stats = compute_stats(values_by_algo)

    # pretty print
    for algo in sorted(stats):
        s = stats[algo]
        print(f"{algo:20s}  n={s.n:3d}  mean={s.mean:10.6f}  std={s.std:10.6f}")
    return stats


if __name__ == "__main__":
    # usage: python summarize.py results.txt
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python summarize.py <results.txt>")
    summarize_file(sys.argv[1])