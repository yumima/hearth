"""python -m evals list | run <suite> [--trials N] [--note …] | gate <suite> | baseline <suite> <record>"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pkgutil
import sys
import time

from . import gate, record, suites

BASELINE = record.RESULTS / "baseline.json"  # {suite: [record file names]}


def _suites() -> dict:
    out = {}
    for m in pkgutil.iter_modules(suites.__path__):
        mod = importlib.import_module(f"evals.suites.{m.name}")
        if hasattr(mod, "run"):
            out[m.name] = mod
    return out


def _baseline(suite: str) -> list[record.Record]:
    names = json.loads(BASELINE.read_text()).get(suite, []) if BASELINE.exists() else []
    return [record.load(record.RESULTS / suite / n) for n in names if (record.RESULTS / suite / n).exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("suite")
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--note", default="")
    r.add_argument("--only", help="run only tasks whose id contains this")
    g = sub.add_parser("gate")
    g.add_argument("suite")
    g.add_argument("--against", help="another series' baseline (e.g. coding-hearth-core --against coding)")
    b = sub.add_parser("baseline")
    b.add_argument("suite")
    b.add_argument("records", nargs="*", help="record files to make the baseline (default: the latest)")
    a = ap.parse_args(argv)
    all_ = _suites()
    series = a.suite if a.cmd != "list" else ""
    if a.cmd != "list" and series not in all_ and "-" in series:  # coding-claude: the coding suite's other series
        a.suite = next((n for n in all_ if series.startswith(n + "-")), series)
    if a.cmd == "list":
        for name, mod in all_.items():
            print(f"{name:12s} v{mod.VERSION}  {(mod.__doc__ or '').strip().splitlines()[0]}")
        return 0
    mod = all_.get(a.suite)
    if mod is None:
        print(f"no suite {a.suite!r}: {', '.join(all_)}", file=sys.stderr)
        return 2
    if a.cmd == "run":
        t0, started = time.monotonic(), record.now()
        other = getattr(mod, "AGENT", "hearth") != "hearth"
        env = record.environment(getattr(mod, "ROLE", "primary_chat"),
                                 os.environ.get("HEARTH_EVAL_MODEL", "qwen4-uncensored:35b-a3b") if other else None)
        if hasattr(mod, "AGENT"):
            env["agent"] = mod.AGENT
        tasks = []
        for trial in range(a.trials):
            for t in mod.run(only=a.only):
                if a.trials > 1:
                    t.id = f"{t.id}#{trial + 1}"
                tasks.append(t)
                mark = {True: "✓", False: "✗", None: "·"}[t.passed] if mod.KIND == "pass" else f"{t.value:.3g}" if t.value is not None else "·"
                print(f"  {mark} {t.id}  ({t.seconds:.1f}s) {t.detail[:120]}", flush=True)
        # another harness on the same tasks is another series, never gated against hearth's
        name = a.suite if getattr(mod, "AGENT", "hearth") == "hearth" else f"{a.suite}-{mod.AGENT}"
        rec = record.Record(name, mod.VERSION, mod.KIND, started, round(time.monotonic() - t0, 1), env,
                            tasks, a.trials, a.note)
        p = rec.save()
        ok, why = gate.check(rec, _baseline(name))
        print(f"\n{a.suite}: score {rec.score:.3f} → {p.relative_to(record.REPO)}\n{why}")
        return 0 if ok else 1
    if a.cmd == "gate":
        recs = record.records(series)
        if not recs:
            print("no runs")
            return 2
        ok, why = gate.check(recs[-1][1], _baseline(a.against or series))
        print(why)
        return 0 if ok else 1
    if a.cmd == "baseline":
        recs = record.records(series)
        if not recs:
            print(f"no runs of {series} yet")
            return 2
        names = [n.split("/")[-1] for n in a.records] or [recs[-1][0].name]
        missing = [n for n in names if not (record.RESULTS / series / n).exists()]
        if missing:
            print(f"no such record in results/{series}: {', '.join(missing)}", file=sys.stderr)
            return 2
        data = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
        data[series] = names
        BASELINE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(f"{series} baseline: {', '.join(names)}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
