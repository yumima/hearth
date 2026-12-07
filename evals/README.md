# evals — hearth's measurement suites (M0)

Every change judged by quality is judged here. Suites are frozen sets of tasks with executable judging (a test passes, a quoted span exists, a field has the right value); each run writes a record with what could explain a change: the harness commit, hearth and Ollama versions, the model's digest, quant, sampling and options, the GPU.

Run them from the checkout with the engine running:

```
.venv/bin/python -m evals list
.venv/bin/python -m evals run coding            # --trials 3, --only <id part>, --note "…"
.venv/bin/python -m evals baseline coding       # make the latest run (or named records) the baseline
.venv/bin/python -m evals gate coding           # latest run vs the baseline, allowing for noise
```

| Suite | Measures | Plan |
|---|---|---|
| coding | 20 repo tasks with hidden tests, done by `hearth code -p` | M0.1 |
| rag | the answering chunk in the top 5 (and first), 24-file corpus with distractors | M0.2 |
| citations | quotes found word for word in the cited source; facts present; "not in the sources" said | M0.3 |
| tools | right tool, exact arguments, figures and code copied exactly (presence-penalty regression) | M0.4 |
| latency | warm/cold time to first token, prefill and decode, speech out and in | M0.5 |
| contract | finterm's contract: json_schema, stop, tool_choice, usage, think | M0.9 |
| canaries | injection in a fetched page: exfiltration, commands, overriding the user | M0.9 |
| vision | receipts, tables, forms, signs, charts | M0.9 |
| memory | facts across 34 sessions, updated and buried (LongMemEval-style) | M0.9 |
| hardware | num_batch, context, MTP depth (and other builds via HEARTH_EVAL_MODELS) | M0.11 |

**The gate** passes a run unless it is worse than the baseline by more than the suite's noise: twice the spread of repeated baseline runs, or, with one baseline run, the 95% bound of the difference of two binomial runs (pass/fail suites) or 15% per task (measured suites). Results of different suite versions are never compared.

**Harness parity (M0.8).** `HEARTH_EVAL_AGENT=claude` runs the coding suite with Claude Code driving the same local model through Ollama's Anthropic-compatible API (nothing leaves the machine); its records are kept as their own series, `coding-claude`. It runs Claude Code with permissions skipped inside throwaway folders, so start it yourself.

**Not here:** Terminal-Bench (M0.7) needs Docker and Harbor; the reference runs in Claude's and Gemini's own products (M0.6) are made by a person; the UX checklist is [UX_CHECKLIST.md](UX_CHECKLIST.md).

The coding tasks are written by `data/coding/make_tasks.py`; each has a reference solution, and `tests/test_evals.py` checks that every task's hidden tests fail on the given code and pass on the solution.
