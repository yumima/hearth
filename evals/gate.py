"""The merge gate: a run passes unless it is worse than the baseline by more
than the suite's own noise (DESIGN.md: "The gate must respect noise").

Noise is measured where there are repeated baseline runs (twice their spread),
else bounded: for pass/fail suites the 95% interval of a binomial at the
baseline's rate and size (a 50-task suite at 50% is about ±14 points across
two runs' difference, ±7 each), for measured ones 15%."""

from __future__ import annotations

import math
import statistics

from .record import Record


def noise(baseline: list[Record]) -> float:
    scores = [r.score for r in baseline]
    b = baseline[-1]
    floor = 0.0
    if b.kind == "pass":  # never less than one task's worth
        floor = 1 / max(1, len([t for t in b.tasks if t.passed is not None]))
    if len(scores) >= 3:
        return max(2 * statistics.stdev(scores), floor)
    if b.kind == "pass":
        n = max(1, len([t for t in b.tasks if t.passed is not None]))
        p = min(max(b.score, 1 / n), 1 - 1 / n)
        return max(1.96 * math.sqrt(2 * p * (1 - p) / n), floor)  # the difference of two runs
    return 0.15 * abs(b.score)


def check(new: Record, baseline: list[Record]) -> tuple[bool, str]:
    baseline = [b for b in baseline if b.suite_version == new.suite_version]
    if not baseline:
        return True, "no baseline yet (for this version of the suite): this run can be made the baseline"
    if new.kind != "pass":
        return _per_task(new, baseline)
    b = statistics.mean(r.score for r in baseline)
    tol = noise(baseline)
    if new.kind in ("pass", "higher"):
        ok = new.score >= b - tol
        rel = "at least"
    else:
        ok = new.score <= b + tol
        rel = "at most"
    fmt = (lambda x: f"{100 * x:.1f}%") if new.kind == "pass" else (lambda x: f"{x:.3g}")
    return ok, (f"{'PASS' if ok else 'FAIL'}: {fmt(new.score)} against a baseline of {fmt(b)} "
                f"({len(baseline)} run{'s' if len(baseline) > 1 else ''}); {rel} {fmt(b - tol if rel == 'at least' else b + tol)} "
                f"allowed (noise ±{fmt(tol)})")


def _per_task(new: Record, baseline: list[Record]) -> tuple[bool, str]:
    """A measured suite: each task against its own baseline (a median of
    unrelated timings means nothing), 15% or twice the baseline's spread."""
    worse, lines = [], []
    for t in new.tasks:
        if t.value is None:
            continue
        old = [bt.value for b in baseline for bt in b.tasks if bt.id.split("#")[0] == t.id.split("#")[0] and bt.value is not None]
        if not old:
            continue
        m = statistics.median(old)
        tol = max(0.15 * abs(m), 2 * statistics.stdev(old) if len(old) >= 3 else 0)
        bad = t.value > m + tol if new.kind == "lower" else t.value < m - tol
        lines.append(f"  {'✗' if bad else '✓'} {t.id}: {t.value:.3g} (baseline {m:.3g} ± {tol:.2g})")
        if bad:
            worse.append(t.id)
    head = f"{'FAIL' if worse else 'PASS'}: {len(worse)} of {len(lines)} measures worse than the baseline beyond noise"
    return not worse, "\n".join([head, *lines])
