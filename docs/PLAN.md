# Plan: the work queue for DESIGN.md

The design ([DESIGN.md](DESIGN.md)) says *what* hearth becomes and why; this file says *in what order*, and what is done. Item IDs are the design's. Every item goes through: build → test → code review → fix → test → demo → commit and push to main. The local install runs the newest commit after each step (engine restarted from the checkout, window rebuilt when it changed). One release at the end, after a readiness check.

Status: `todo` · `doing` · `done <commit>` · `user` (needs the user or their accounts) · `dropped` (with the reason).

## Decisions (2026-12-07)

| # | Decision | Taken |
|---|---|---|
| 1 | Cloud escalation | **No.** hearth stays 100% local |
| 2 | Reference hardware | **This laptop** (RTX 5070 Ti 12 GB, 32 GB RAM) |
| 3 | Sandbox | **Python wrapper** (bubblewrap / Seatbelt; sandbox-runtime's policy) |
| 9 | Browser / computer use | **In scope** (5.15) |
| 4-8, 10-12 | Quant switch, reference runs, licence policy, window front end, battery, publishing results, engine switch, remote access | The design's recommendation stands until the user says otherwise |

## Review of the plan (what changed in ordering, and why)

1. **Security first.** The audit's findings are defects that can be exploited today (a stored XSS in the window, `hearth -p` without approvals), so they come before everything else, including M0. They need no measurement to justify them.
2. **Correctness fixes before measurement.** Phase 1's bug fixes (wrong or dropped behaviour) are not tuning; they go before M0 so the baseline measures the fixed system. Phase 1 items whose value is a number (1.17 tuning) wait for M0.
3. **M0 before any change judged by quality.** Phases 2-5 are gated by the suites; the local parts of M0 are built first. The parts that need the user (M0.6 reference runs in the vendors' products with the user's accounts) are marked `user`; M0.7 (a multi-hour Terminal-Bench subset) runs unattended once.
4. **Dependencies made explicit:** 2.1 agent core → 3.8 (gateway and window on the core), 2.9, 3.10; 2.11 sandbox → 5.4 code interpreter, 5.15 computer use; 3.12 taint tracking → 5.15, 5.1; 4.12 GPU scheduler → 5.10 image upgrade, 5.5 video; M0 → 1.17, M0.11 quant A/B, 3.11 embedding swap (re-index), 5.11 engine trial.
5. **Large rewrites keep the old path until the new one passes.** The agent core (2.1) runs beside the three existing loops; each surface moves only when its suite is at least as good.
6. **Contract.** 1.1 (response_format, stop, tool_choice through the native path) is a fix finterm will notice: minor contract bump. The agent core's `/agent/v1` is an addition: minor bump.
7. **Gaps found in this review, added:** the release itself is an item (R.1, R.2); local deployment after each commit is part of every item, not a phase; uninstall must remove the new stores (sandbox profiles, checkpoints, memory, indexes) — added to the items that create them.
8. **Not verifiable here:** Windows, macOS and AMD behaviour (CI covers unit tests and the installer only). Said in each affected item and in the release notes.

## Queue

### A. Security (from the 2026-12-07 audit)

| ID | Item | Status |
|---|---|---|
| 1.6 | allow_localhost false in the live config | done (config; verified) |
| 1.19 | Window renderer: escape while tokenizing, no regex over generated HTML; strict CSP | done |
| 1.20 | `hearth -p`: trusted folder required; shell and web off unless `--yolo` | done |
| 1.21 | Re-ask each time for files that run things by themselves (git, hooks, rc, editor/CI/test config, agent files; any case, whole path); "always" never covers them | done |
| 1.22 | SSRF: connect only to checked addresses (each tried in turn); public addresses only (opt-in: own machine and networks); no proxies; client `web` server too | done |
| 1.23 | ComfyUI behind a Host check (node loaded via --extra-model-paths-config; verified after start; `hearth comfyui-guard` for a ComfyUI of your own; local service updated) | done |
| 1.24 | Seeded MCP: pinned versions; file server and RAG index bounded to ~/Documents (no hidden files; old seeds upgraded; out-of-bounds rows hidden from search). Approvals for new hosts → 4.9 (needs the approvals UI) | done |
| 1.25 | Low: no allow_localhost hint to the model (with 1.22); constant-time key compare, key from HEARTH_API_KEY; files 600 / folders 700; actions pinned by SHA | done |
| 1.25b | Signed update manifest: needs a signing key and someone to keep it (decision for the user; see R.1) | user |
| 1.5 | Text from outside marked as data: web results, the agent's file/grep/shell output and the window's MCP results in a random-id fence (escaped source; kept when compacted; hearth's own hints and refusals outside it); the prompts say what it means. Real-model check: crude injection resisted 0/5 with and without, so canaries in M0.9 measure it | done |

### B. Phase 1 fixes and defaults

| ID | Item | Status |
|---|---|---|
| 1.1 | Native path honours response_format (grammar; told instead while tools are offered), stop, max_completion_tokens, tool_choice (none / named / required, made sure of; first round only in the tool loop); streams report usage (include_usage as OpenAI). Contract 0.4 | done |
| 1.2 | Window drops its `web` server (found by module) when the engine's tools are on | done |
| 1.3 | One budget for all of an answer's tool results (60% of the window; the last that fits shrunk, fenced), page size the model can lower but not raise | done |
| 1.4 | After the last round of calls, one round with no engine tools that answers from what was found (a client's own calls still go back to it; length kept; a dropped call said) | done |
| 1.7 | nomic task prefixes (search_document / search_query); vectors made another way are made again from the stored text, per chunk, in committed batches (a slice per search, the rest at index); out-of-bounds rows deleted | done |
| 1.8 | Images keep thinking (the native path carries them; the window no longer drops `think`) | done |
| 1.9 | `think` takes low/medium/high (Qwen4 honours them); coding turns `low`, deep-think `high`; unset still means none. Fixed: deep-think in the window and `hearth chat` never thought (unset was coerced to false) | done |
| 1.10 | Default system prompt in the window (config `system_prompt`) and `hearth chat` (`--system`, `none`); not the engine | done |
| 1.11 | Window history held to 60% of the role's context in estimated tokens, server-side (roles report `context`; 12k fallback); a note when earlier turns are left out | done |
| 1.12 | AGENTS.md / CLAUDE.md / GEMINI.md (and ~/.hearth/AGENTS.md) up to the repo top or home, plus git status and recent commits, after the stable prompt; git with repo-run programs off (no fsmonitor, hooks; no status where filters are configured) | done |
| 1.13 | Tool arguments: repaired (fence, trailing comma outside strings, Python literals, null) and checked against the tool's schema (required, types; '40', 40.0, 'true' taken as meant); a precise error instead of acting on {} | done |
| 1.14 | read_file: 400 lines, whole lines only, a cut over-long line said | done |
| 1.15 | Compaction counts and shrinks tool-call arguments (write_file's file) | done |
| 1.16 | web_fetch refuses binary bodies (by type, else by bytes) with a plain explanation | done |
| 1.18 | `hearth status`: settings that differ from defaults (risky ones marked), each model checked against the tested build's digest; `hearth model rollback` restores the whole set of roles from before the last change (and undoes itself), applied to the running engine in one reload | done |

### C. M0 measure

The harness is `evals/` (`python -m evals`, [evals/README.md](../evals/README.md)): records with the full environment, a noise-aware gate, ten suites, all judged by something that runs.

| ID | Item | Status |
|---|---|---|
| M0.1 | Coding: 20 repo tasks with hidden tests (each proven against a reference solution), via `hearth code -p` | done |
| M0.2 | RAG: top-5 and top-1 over a 24-file corpus with distractors, through the window's own index | done |
| M0.3 | Citations: quotes checked word for word against the cited source; unanswerable said | done |
| M0.4 | Tool checks (choice, exact figures and code, no needless call); the presence-penalty regression is the exact-copy tasks without thinking | done |
| M0.5 | Latency: warm/cold TTFT, prefill, decode, TTS first audio, STT. Voice end-of-speech→audio and barge-in need a live microphone: in the UX checklist | done |
| M0.6 | Reference runs in Claude's and Gemini's own products | user |
| M0.7 | Terminal-Bench subset: needs Docker and Harbor, not on this machine | user |
| M0.8 | Harness parity: `HEARTH_EVAL_AGENT=claude` runs the coding suite with Claude Code on the same local model (its permission checks on: accept-edits, python/pytest only; a 64K alias with hearth's options). Claude Code 95% (19/20); hearth 90–100% across runs: level within the noise | done |
| M0.9 | Vision, long memory, injection canaries, finterm contract suites; UX checklist (evals/UX_CHECKLIST.md) for a person | done |
| M0.10 | Result records (commit, versions, digest, quant, sampling, options, GPU) + gate (repeated-run spread, else binomial bound / 15% per measure; per suite version) | done |
| M0.11 | Hardware A/B: num_batch 512 vs 2048 (prefill 717 → 1,470 tok/s, 20% less energy), 64K vs 128K, MTP depth 0-3. Quant builds via HEARTH_EVAL_MODELS (downloads) | done |
| 1.17 | From M0.11: MTP off (depth 0: 43-46 tok/s against 37-43 at depth 1, three trials each), num_batch 2048 kept, one option set per request (already so) | done |

### D-G. Phases 2-5

| ID | Item | Status |
|---|---|---|
| 2.1 | Agent core in the engine: `/agent/v1` (sessions create/list/resume/fork/delete, messages as SSE events, approvals, interrupt that ends a running command, settings, context), JSONL transcripts in ~/.hearth/agent (700/600), a token file for the API (a web page or another account can't drive it). `hearth code` is its first client and uses it by default (HEARTH_AGENT_CORE=0: in-process). Coding suite through the core 95% against the in-process baseline 90% (2 runs): gate passes | done |
| 2.2 | Compaction by summary: near the window's limit (70%), once and in bulk, the model writes a recall-first summary (requests word for word, decisions, findings, changes, results, next step); kept in a private progress file; the request in progress kept as it is and the five files touched last read again (a file sent whole counts as read); `/compact [reset] [focus]` by hand in the terminal, the window and the API; a PreCompact hook point (2.13); /undo across it puts back files and says so; shrinking old output stays as the fallback. Live: summary and a later answer from it checked | done |
| 2.3 | `update_tasks`: the whole list each time, shown in the terminal and as a `tasks` event | done |
| 2.4 | `multi_edit` (in order, all or none, one approval); read before edit or overwrite, refused if the file changed since (mtime + hash of the bytes read); forgotten at /clear and when compaction drops the read; a missed edit shows the closest lines (bounded on big files) | done |
| 2.5 | Verifier: when a request that changed files ends, the project's test command (found from its files — pytest with its venv, npm/yarn/pnpm, cargo, go, make — or set with `/verify`, or off) runs through the usual command approval; a failure goes back as a run_shell result of the agent's own (framed as a "from hearth" message, the model rightly refused it as possible injection), with thinking raised to high, at most twice; a hang is said; a runner that isn't there is a note, not a failure; skipped when the agent ran the tests itself and they passed. Live: caught a broken test; ran with the right Python where the model's own `python -m pytest` could not start | done |
| 2.6 | Checkpoints before each prompt in a private repository per project (the project's own git untouched; .gitignore kept; stops early on huge folders; newest 300 kept); `/undo` puts back files (shell changes too) and the conversation, and survives a restart; `--resume [id]` goes on with the last session here (also with `-p`) | done |
| 2.7 | ripgrep search: content / files / count, context, case; .gitignore kept (a glob filters, doesn't override), dotfiles searched, sorted; listing newest first; a partial error keeps what was found; Python fallback with the same modes where ripgrep is missing | done |
| 2.8 | Rules deny → ask → allow, first match wins (`~/.hearth/agent/rules.json`, per project by a "p" answer; a project's own `.hearth/rules.json` can only deny or ask; an unreadable rules file makes everything ask). Allows match plain commands only; denies see through chains, wrappers and `sh -c`. Read-only commands (an allowlist of programs and options; no globs, no path or link out, no git config that runs programs) don't ask. Modes default · accept_edits · plan · bypass (`/mode`, `--mode`; the classifier "auto" deferred) | done |
| 2.9 | Helpers: `explore` hands a question to a read-only sub-agent with its own context (list, grep, read, commands that change nothing; the web only as asked), serial on the one GPU, which returns only its findings (fenced as data); its steps shown under the parent's; the parent's rules, approvals and stop. More helpers from `~/.hearth/agents/*.md` and `.hearth/agents/*.md` (name, description, tools, prompt), never with more than those tools | done |
| 2.10 | Plan mode: read tools only, then `exit_plan_mode` with the plan; nothing changes until the user approves it (yes → default, always → accept_edits) | done |
| 2.11 | Sandbox: the agent's commands run in bubblewrap (Seatbelt on macOS, same policy; none on Windows, where approvals are the only guard): the machine read-only, writes only in the project and a private /tmp, no network, secrets' folders and files hidden (~/.ssh, cloud and git credentials, password stores, browser profiles, hearth's own), no secret-looking environment variables, and what runs later by itself in the project (git hooks and config, editor, CI and agent settings) read-only. Tried at start, not assumed (a hardened kernel may refuse). A command that needs more is called again with `unsandboxed: true`, asked each time (no "always"; never unattended); helpers never leave it. `/sandbox on|off`, `HEARTH_SANDBOX=0` | done |
| 2.12 | Background shell: `run_shell` with `background: true` starts a job (same approvals and sandbox; at most 4 running; output to a private log) and returns; a `job` tool lists, shows output and stops; when a job ends the model is told before its next turn (state, exit, the end of its output, as data). Jobs end at /clear, session delete and exit; a timeout ends the command and says how to run it in the background (not moved silently: a hung test would run on unseen). What a confined job made that runs later by itself is moved out when it ends or is stopped | done |
| 2.13 | Hooks, Claude Code's contract for the core events (SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, PreCompact, Stop): JSON on stdin, exit 2 blocks with stderr as the reason, JSON decisions (block/deny/ask, `continue`, additionalContext), matchers on tool, source or trigger (`*` = all). From `~/.hearth/agent/hooks.json`, and a project's `.hearth/hooks.json` only once approved whole and as it is (by hash; asked again on change; never unattended before). Hooks can refuse or ask, never allow past an approval; tool hooks hold for helpers and web tools; a Stop hook sends the model back at most twice | done |
| 2.14 | Effort: `/effort low|high|deep [n]` (`--effort`, the sessions' settings). low thinks low (default); high thinks high; plan mode and the turn after a failed test think high; deep thinks high and makes up to n (2-4) tries from the same start, serially, each checked with the project's tests: the first that passes is kept, else the fewest failures; never sampled without tests (one try then), at most 45 minutes, the budget said up front. Each deep run is recorded (`~/.hearth/agent/effort.jsonl`: tries, kept, passed, time) to tune the policy. Local tiers are these thinking levels (no cloud) | done |
| 2.15 | Robustness: a model request that got nothing back because the engine wasn't there or dropped it (connection errors, 429/502/503/504) is tried again after 2, 5 and 10 s (not a refusal, a backend error or a slow answer; never once something was shown); a program the shell can't find gets a hint (what to use instead, checked by its files, never by running anything; or that the sandbox hides it); an edit whose text isn't found shows the closest lines (already); compaction and multi-round runs tested | done |
| 2.16 | `hearth -p --output-format json` (one result: answer, session id, usage, error flag) or `stream-json` (every event a line, then the result); pictures with a task (`--image`, `/image`) | done |
| 2.1w | The window on the agent core: Code mode (`/code <folder>`) through the window's server (an allowlisted relay to `/agent/v1` that adds the token; the page never has it); approval cards with the diff (yes / always / project / no), modes and plan, Undo, Stop, the task list, resume; Think steps low · medium · high (the rest of 4.9: approvals for MCP tools) | done |

| 3.1 | Condensed tool results kept in history: each answer keeps its steps (searches, pages, the window's tools), each result condensed to 1,500 characters without its marks, at most 8, saved with the chat (`messages.steps`, schema 2) and sent back as the calls and results they were (marked as data again, the same marks each time so the engine's cache holds); `hearth chat` keeps them too | done |
| 3.2 | Numbered citations: a conversation's sources are numbered as they first appear and keep their numbers (earlier turns, the window's own rounds, a fetched page keeps its search number through redirects); the model cites [n]; the window links each [n] and lists the cited sources under the answer (saved, `messages.sources`); `hearth chat` prints them; without tool frames the model lists them itself. Only hearth's own lines are read as sources, never a page's text | done |

| 3.3 | Merged search: with `auto`, SearXNG (the question, and its keywords for a long one; operators kept as written) and, with a key, Brave's API run side by side; results merged (the same page once, however its URL is written), ranked by reciprocal rank fusion with query-term overlap as a tie-breaker; Brave's page and Wikipedia only when those bring nothing. One provider failing costs only its own results. Brave's API (metered since Feb 2026) gets one query, not two | done |
| 3.4 | Readable pages and PDFs: a page's article by trafilatura (markdown: headings, lists, tables; menus and footers out), all visible text when it finds little; its real title; PDFs read page by page by pypdf (time and size limits, broken pages skipped, encrypted ones said); fetches read at most 30 MB | done |

| 3.5 | Hybrid retrieval: SQLite FTS5 (BM25, kept in step by triggers) beside the vectors, fused by reciprocal rank; a CPU cross-encoder reranker behind the engine's `/v1/rerank` (ONNX, the `rerank` extra; loaded on use, let go when idle), used on the top 30 when installed. Retrieval suite 88.5% → 90.4% without a reranker; **the reranker model is not chosen or fetched yet** (a download held for the user's OK) | done, reranker model pending |
| 3.6 | Auto-retrieval: before each question the window looks in the indexed files (read only, 8 s at most, one look per store at a time, never for a provider elsewhere) and adds only passages that clearly bear on it (the reranker's ≥ 0.5, or near in meaning with half the question's words), labelled [F1]…, shown as a step. On the suite's corpus: the right file for 23/26 questions, nothing for 8/8 unrelated ones | done |
| 3.7 | Projects: a name, instructions (a system message after the chat's own), folders inside the home folder, uploaded files, and an index of its own (`rag-<id>.db`); a project's chats always look in its files; `/api/projects` (create, edit, files, re-index, delete: the chats stay); one operation at a time per project. The window's UI for them is 4.10 | done |

| 3.8 | Tool loops on the core's rules, IO side by side: the engine fetches a round's searches and pages at once (3 at most, the same call once, Brave's API a second apart, a failure remembered) and formats and numbers them in call order; the window runs a round's calls at once when every one is read-only (MCP's `readOnlyHint`; hearth's search, stats and fetch now say so, and are async so they really overlap), repairs JSON arguments as the engine does, and ends with a round without tools so there is always an answer. **Moving the window onto the agent core itself goes with 4.9** (its approvals need the core's approval events, and the window's MCP tools a bridge to it) | done, the move with 4.9 |

| 3.9 | Quotes checked: a span in quotation marks followed by [n] is looked for, word for word (case, spacing, quotation marks and dashes aside; "…" in order), in what source n said as the model got it; flagged only against a page read whole (a snippet proves nothing). The window notes the result under the answer (saved with the chat), `hearth chat` prints flagged ones. web_fetch reads on in a long page (`find=`: 1,500-character excerpts around a phrase; `offset=`). Live: 15/16 quotes verified on a 107k-character page the model could not read past 30k before | done |
| 3.10 | Research mode (`research: true` or `"heavy"`; the window's Research button, `/research` in `hearth chat`): a plan of 3-4 (heavy 5-7) sub-questions, read-only helpers one after another with the web tools (each its own tool budget, shown as tool cards, notes as reasoning), findings whose quotation isn't in the page dropped, then a writer given the findings and 1,500-character excerpts. 8 minutes (heavy 25), enforced inside helpers and around the writer. Live: 4 angles in 7 min, 9/11 checked quotes verified | done |

| 3.11 | Contextual notes: the chat model writes a sentence placing each chunk in its document (shown its opening and the chunks around it), embedded and keyword-indexed with the chunk; the chunk's text is unchanged. `POST /api/rag/notes` (`{"project"?, "limit"?}`), an idle-time job; only to a model on this machine whose role isn't remote. Retrieval suite 92.3% (3 runs) against 90.4% without. Other embedders: prefixes per family (Qwen3-Embedding, EmbeddingGemma, Granite) and `HEARTH_CLIENT_EMBED_MODEL=… evals run rag` to compare; the models themselves wait for a download OK | done, embedder bake-off pending |

| 3.12 | Per-session taint: once a conversation has read the web or a read tool's output, (1) the engine fetches only URLs written out before (the user's messages, results; not the model's own arguments echoed back), else NOT FETCHED, never prefetched; (2) the coding agent asks about every outbound fetch to a host not OK'd for good and every unsandboxed command, whatever the mode (helpers: refused), rebuilt on resume and fork; (3) the window holds MCP actions with side effects and URL tools pointed elsewhere, "Allow once and retry" allows one call. The user's own index doesn't taint. Search queries still go out (to the provider only). Tools 92.9%, citations 90.9% unchanged; live: a composed URL refused | done |

| 3.13 | Runtime interface: `Capabilities` gains json_schema, grammar, think, slots, mtp, prefix_cache, load_unload (shown in /admin/backends); requests needing what a runtime lacks get a 400 naming it; `slot` reaches only runtimes with slots. llama-server adapter (`--type llamacpp`): capabilities and context from /props, `think` as enable_thinking, slot as id_slot, thought renamed per SSE event. Adoption waits for llama-server on this machine (a download) and the suites | done, adoption pending |
| 4.1 | Streaming render: finished blocks rendered once, only the open tail re-rendered; an unclosed fence shown as code while streaming | done |
| 4.2 | Code highlighting (Pygments, server-side, `/api/highlight`), MathML math without a library (aligned envs, `$` hugging its formula), a flowchart subset of Mermaid as SVG | done |
| 4.3 | Versions: regenerate and edit-and-resend keep the earlier answers as versions (‹ n/m ›), saved with the chat (trimmed oldest-first, 50 at most, large pictures marked) | done |
| 4.4 | Chat search (what messages say, Unicode-folded), rename (a custom title stays), export as Markdown or JSON | done |
| 4.5 | Thinking, tool cards and generated images kept with each answer and redrawn on reload; schema 3, a snapshot of the DB before an upgrade; deleted chats' pictures swept | done |
| 4.6 | Pictures downscaled in the browser (long side 1568), stored as files by hash, the chat holding references; the latest 8 (40 MB) read back for the model | done |
| 4.7 | Accessibility: one live region (answer ready, errors, voice state), dialogs trap and return focus, skip link, keyboard-reachable copy/more, reduced motion | done |
| 4.8 | STT: greedy decoding by default (`HEARTH_WHISPER_BEAM`), threads set; partial transcripts of the latest 12 s while the user speaks, shown under the orb, skipped while the model is busy and giving way to finals. 6 s clip: 1.55 s → 1.33 s; a distilled model (a download) would do more | done, model pending |
| 4.9 | Approvals: a tool that may not run on its own asks in the turn (allow once / always / deny, its arguments shown; no "always" once the chat is tainted); per-tool Allow / Ask / Never in Settings, an exact name beating wider patterns; the pre-4.9 hold-and-retry removed | done |
| 4.10 | Projects in the sidebar (their chats, a dialog for name, instructions, folders, files, index); custom instructions for every chat (Settings › General), not in lessons | done |
| 4.11 | Turn-taking: the pause that ends a turn judged from the latest partial (words that go on: longer; a finished sentence covering all that was said: shorter; never shorter in lessons); the final transcript started at the first pause, kept only if nothing was said since; the first spoken words sooner. Smart Turn (a download) pending | done, model pending |
| 4.12 | One GPU: chats and embeddings hold a shared lease, image generation an exclusive one (new chats held back 5 s at most; refused after 120 s); image generation yields to other programs holding ≥ 2 GB unless forced; the laptop's GPU switch read (asus-nb-wmi or asus-armoury), Integrated mode warned in `hearth status`; `/admin/gpu` | done |
| 4.13 | The window's server watches the engine once and pushes models and connection to pages (SSE; no page polls); `hearth client hotkey` (GNOME shortcut on `--install`); no hover-only actions on touch screens or to the keyboard. A tray icon waits for AppIndicator (not installed) | done, tray pending |
| 4.14 | Power: on battery (no mains or USB-C power online) the models are unloaded once the GPU has been idle 3 minutes, under the GPU lease; `/admin/gpu` says which. Backups: one a day (the last 7 kept), `hearth client backup` / `restore`, Settings › Export everything; no API keys or MCP environments in them; a restore replaces only what the backup holds, each whole, after backing up what was there | done |
| 4.15 | Composer: a "+" menu (files, web search and tool servers per chat, kept with the chat; web off means no web at all), a context meter (the history's share, warning when it's trimmed), the model that answered on each answer (schema 4, kept with versions); thinking levels as before | done |
| 4.16 | Chats can be pinned (kept at the top, searches too); styles per chat (concise, explanatory, formal, your own) in the "+" menu, kept with the chat, not in lessons | done |
| 4.18 | `hearth chat` and `hearth code` draw markdown in the terminal (headings, lists, quotes, tables lined up, code highlighted once its block closes, wrapped; indentation kept), NO_COLOR respected, a pipe gets the markdown as written; the model's control characters removed; thinking collapsed, `/thinking` reads it | done |
| 4.19 | Terminal input: history kept across sessions (Ctrl-R), Tab completes commands and paths, `\`+Enter and pastes for several lines, `@path` (file, folder, picture; `@"with spaces"`), `!command` (deny rules and the sandbox hold; its output for the next turn), Esc stops a turn, what is typed meanwhile is kept, `/paste` for a clipboard picture | done |
| 4.20 | A status line under each answer (model, context %, mode, folder, git branch); `/context`, `/stats`, `/init` (writes or updates AGENTS.md); `/compact` was there; `/memory` comes with 5.2 | done |
| 4.21 | Your own slash commands: `~/.hearth/commands/*.md` and, in a folder you trust, `.hearth/commands/` ($ARGUMENTS, $1…$9, front matter); in both terminals and the window's palette | done |
| 4.22 | `git diff \| hearth -p "review"`: what is piped in goes with the task as material (not the person's words), `-p -` reads the task itself; exit codes 0 done, 1 no answer, 2 wrong use, 130 stopped | done |
| 5.1 | MCP servers in `hearth code`, without the SDK (stdio and streamable HTTP; tools, resources, prompts, elicitation, roots): `~/.hearth/mcp.json` and a project's `.mcp.json` (each of its servers asked about, shown whole, again when changed; no `${VAR}` and no risky environment for them); `mcp(server__tool)` rules; results untrusted (3.12), writes asked every time after untrusted content; read-only only in plan mode. OAuth beyond a token in headers waits for the SDK (a download) | done |
| 5.2 | Memory across chats: a memory file (Settings › Memory: on/off, edit, clear; in backups), in each chat's system note; the model's `remember` / `forget` (held for approval in a chat that read untrusted content; forget asks) and `search_past_chats` (this chat left out; a deleted chat is gone from it); none in lessons. `hearth code`: the agent's notes per project (`remember`, `/memory`). A model that takes no tools is asked again without them | done |
| 5.4 | Code interpreter: `run_python` for a chat that asks (`code_interpreter`, the window's "+" menu, on by default): bubblewrap with no network, the person's and hearth's folders hidden, limits set by prlimit (CPU, 2 GB, 50 MB a file, 1 GB a chat's folder, processes), a working folder per chat kept a week and deleted with the chat; files served without following links. Libraries: what the engine's Python has (numpy now; pandas, matplotlib, openpyxl wait for a download) | done |
| 4.17 | Files from code runs under the answer: downloads, pictures shown, CSV/text previewed (never rendered as a page); kept with the message | done |
| 5.6 | No cloud: the unused gemini backend was already gone; `hearth provider add` refuses a server off this computer's network unless `--off-machine` | done |
| 5.13 | Per-client API tokens: `hearth token add/remove/list/require`; hashes only kept; off until required; hearth's terminal, window, agent and the window's servers carry hearth's own; a damaged store is closed and never written over | done |

As listed in DESIGN.md ("The realigned roadmap"), in order 2.1 → 2.16, 3.1 → 3.13, 4.1 → 4.22, 5.1 → 5.15, respecting the dependencies above. 4.15-4.22 come from the UX review of 2026-12-07; the terminal items 4.18-4.20 go with 2.1 (the agent core is their first client), 4.17 needs 5.4. 5.6 is replaced by removing the unused cloud backend and warning on `provider add`; 5.13 is per-client API tokens only.

### R. Release

| ID | Item | Status |
|---|---|---|
| R.1 | Readiness: full tests, CI green on all platforms, suites at or above baseline, README/THIRD_PARTY/contract current, installer end-to-end, upgrade from 0.2.x and rollback, release notes | todo |
| R.2 | Tag, review the draft release and its assets, publish | todo |
