"""hearth's evaluation suites (DESIGN.md, "Evaluation (M0)").

Each suite is a frozen set of tasks judged by something that can be run (a
test passes, a quoted span exists, a field has the right value), not by
opinion. A run writes a record (results/<suite>/<time>.json) with everything
that could explain a change of score: the harness commit, the runtime, the
model's digest, quant and sampling. The gate compares a run with the baseline
and allows for the suite's own noise.

Run with the engine's venv, the engine running:  python -m evals run <suite>
"""
