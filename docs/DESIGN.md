# Hearth wins parity through the system, not the model

Hearth cannot match the latest Claude (Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5) or the Gemini 4 family on raw model quality. Its live model is Qwen4-35B-A3B: 3B active parameters, about 42-49 tok/s, 64K context on a 12 GB laptop GPU. Independent agentic scores put it around a quarter of the frontier on hard terminal tasks. So parity has to be built, function by function, from three levers. The first is a harness that does what Claude Code does: one agent core shared by every surface, with read-before-edit, a permission engine, sandboxed shell, plan mode, tasks, serial sub-agents, compaction that respects the prompt cache, checkpoints and hooks. The second is spending local compute deliberately: thinking levels, retries checked by tests, and verified citations. The third is a runtime and model layer that can take in better open models and faster expert-caching engines as they ship. Hearth stays 100% local: no request is ever sent to a cloud model (decided 2026-12-07); the network is used only for web search and fetch, and for downloading models and updates. "Better" is real and can be designed in on the axes where local wins: no training on chats and no human review, no 5-hour or weekly quotas, offline use, no per-token cost, models that are never retired without notice, and direct access to local files, tools and finterm. Every claim of par must be a measured score on a frozen suite, run on the reference laptop, with the latest Claude and Gemini products run on the same suite as the yardstick. That makes evaluation (M0) the first deliverable, not an afterthought. This document gives the target architecture and the design for each function. It answers the questions nobody asked, among them that an injected web page can currently steer hearth into reading local services, and that the 53 s cold load is the real threat to "fast chat". It also gives a realigned roadmap that keeps every agreed item, places about forty new ones, and traces each confirmed bug and review finding to the item that fixes it.

## Par is a measured score per function, against the December 2026 frontier only

### The mission and the binding comparison rule

The user's mission is to make hearth "at par or better than Claude and Gemini" for every function: primary chat, fast chat, coding as good as Claude Code, embedding and knowledge, audio, vision, image generation, MCP and agentic functions, and the client UX. The binding rule of 2026-12-07 sets the comparison against the latest models only. On the Claude side these are Fable 5.2 ($8/$40 per MTok), Opus 5.5, Sonnet 5.5 and Haiku 5.5. All four have **a 1M-token context, 128K output and adaptive thinking steered by an effort parameter**. Thinking is always on for Fable 5.2 and Opus 5.5 ([Claude models overview](https://platform.claude.com/docs/en/about-claude/models/overview)). The comparison includes the current Claude apps and current Claude Code. On the Google side it is the Gemini 4 family (Argon, Neon, Carbon, Hydrogen) in the Gemini app, Gemini Live, and the Antigravity CLI (`agy`). `agy` replaced Gemini CLI for consumers on 2026-06-18 ([Gemini CLI GitHub](https://github.com/google-gemini/gemini-cli)). Figures for older models (Sonnet 4.5, Opus 4.5, GPT-5, Gemini 2.5) appear below only as labelled history or for comparisons within one harness, never as the parity reference.

### How par is defined and scored

Par is defined operationally. **For each function, hearth reports two scores on the same frozen suite, both fully local.** The local score uses the default compute level. The local-plus-compute score uses higher thinking, retries and verification within a stated time budget. Both are expressed as a ratio to the same suite run on the latest Claude and Gemini product or API. "Better" is scored separately on axes the cloud cannot match by construction:

- privacy: no training and no human review, against Claude consumer chats used for training unless the user opts out, with 5-year retention ([Anthropic](https://anthropic.com/news/updates-to-our-consumer-terms)), and Gemini reviewed chats kept up to 3 years ([Google Privacy Hub](https://support.google.com/gemini/answer/13594961?hl=en))
- quotas: none, against 5-hour and weekly windows on both vendors ([Claude pricing](https://claude.com/pricing); [Google AI plans](https://gemini.google/subscriptions/))
- offline operation
- cost
- model stability (Sonnet 4.6 leaves the claude.ai selector on Dec 8 ([Claude changelog](https://claude.com/changelog)))
- local integration

### Targets re-derived against the latest references

The provisional targets in the plan have to be re-derived against these references. The table keeps each agreed target, states what the evidence says about it today, and adds targets for the functions the plan left unspecified.

| Function | Agreed or new target | Latest reference | What the evidence says now |
|---|---|---|---|
| Coding | ≥70% of Claude Code's pass rate on a private repo-task suite. **NEW:** harness parity, meaning hearth code with Qwen4 ≥ Claude Code driving the same local Qwen4, within noise | Claude Code with Opus 5.5 / Fable 5.2; `agy` with Gemini 4 | Frontier is about 80-83% on Terminal-Bench 2.x (Fable 5 80.4%, Mythos Preview 82.0%) ([openJiuwen](https://arxiv.org/pdf/2608.27969); [codersera](https://codersera.com/blog/ai-agent-benchmarks-state-of-leaderboard-may-2026/)). Qwen4-35B-A3B scores 21.2 on Artificial Analysis "Terminal Bench 4.1", a different version that is not directly comparable ([Neurohive](https://neurohive.io/en/news/qwen4-35b-a3b-open-model/)). The 70% target is plausible only for routine repo tasks. Re-derive it after M0. |
| Research / web | ≥85% of Gemini-with-search on citation-supported answers | Gemini 4 app with Deep Research; Claude Research | Commercial citation accuracy is 78-90% (2025 product versions) ([DeepResearch Bench](https://arxiv.org/pdf/2506.11763)). Exact-quote checking can push hearth's precision above that, at some cost in coverage. |
| RAG | Top-5 hit rate ≥ the cloud apps' file Q&A | Claude Projects; Gemini file Q&A | Today hearth's RAG is disabled and unprefixed. The measured hybrid + rerank recipe cuts failed retrievals by 67% ([Anthropic](https://www.anthropic.com/engineering/contextual-retrieval)). |
| Voice | End of speech to first audio <1.0 s | Gemini Live (full duplex); Claude voice (turn-based) | No vendor publishes latency figures. Local cascades measure 0.87 s on an M5 Max and 1.3-1.8 s on small laptop GPUs ([local-voice](https://github.com/mthomas100/local-voice); [voice-agent](https://github.com/cooldip00/voice-agent)). With STT and TTS on CPU this is a stretch target. |
| Vision | ≥85% of the cloud apps on document/chart Q&A | Claude image + PDF input; Gemini Live camera/screen | No sourced Qwen4 vision scores. Measure in M0. |
| Primary chat | **NEW:** pairwise win-or-tie rate vs Sonnet 5.5 / Gemini 4 on a private prompt set, judged by a third model family with A/B swapped | Sonnet 5.5, Gemini 4 Neon | Unmeasured. Expect a loss on hard reasoning and closeness on routine questions. |
| Fast chat | **NEW:** warm time to first token on short prompts ≤ the Haiku 5.5 / Hydrogen apps as measured from this laptop, and **never a cold load in interactive use** | Haiku 5.5, Gemini 4 Hydrogen | Same model as primary, by design. Cold load is about 53 s (hearth_today). |
| Image generation | **NEW:** no daily cap; pairwise preference vs Nano Banana 2 at 1024 px reported honestly | Nano Banana 2 (512 px to 4K) ([TechCrunch](https://techcrunch.com/2026/02/26/google-launches-nano-banana-2-model-with-faster-image-generation/?type=AI)); Claude has none | Hearth beats Claude simply by having image generation. Matching 4K quality on 12 GB is unlikely. |
| MCP / agents | **NEW:** feature checklist (HTTP + OAuth, elicitation, background tasks, skills) plus a passing security suite (tool poisoning, rug pull) | Claude apps and Claude Code MCP | Hearth can lead on pinning, approval and taint controls. |
| Window UX | Feature checklist complete | Claude and Gemini apps | The checklist is defined in the client UX section below. |

Raw model parity on 12 GB + 32 GB is impossible today. The honest consequence of the binding rule is that **parity on the hardest coding and reasoning tasks comes from future open models and faster engines**; hearth does not reach for the cloud. Locally, hearth aims to close the gap on routine work and to win outright on privacy, quotas, cost, offline use and integration.

## The gap is two-thirds harness and one-third model

### The model gap

The model gap is large and should be stated without spin. Qwen4-35B-A3B was released on 3 or 4 December 2026 (sources conflict on the date). It is Apache-2.0, with 1M native context, effort levels off/low/high/xhigh, and a vendor-reported DeepSWE score of 61.8. Its independent Artificial Analysis Intelligence Index is 25 ([Neurohive](https://neurohive.io/en/news/qwen4-35b-a3b-open-model/)). Gemini 4 benchmark figures exist only in secondary or unverified sources: a 78.4% SWE-bench Verified claim for Argon ([aiintoai, unverified](https://aiintoai.vercel.app/article/google-gemini-4-argon-frontier-model-benchmarks-pricing-architecture)), and a "SWE-sweep" 39.0 for Neon against 10.1 for Opus 5.5 in a provider harness ([OfficeChai](https://officechai.com/ai/gemini-4-neon-benchmarks/)). No official Google table exists, so Gemini parity must be measured, not quoted. SWE-bench Verified is saturated at about 95% and shows contamination (models reproduce gold patches verbatim), so it is not a yardstick ([llm-stats](https://llm-stats.com/benchmarks/swe-bench-verified); [codeant.ai](https://codeant.ai/blogs/swe-bench-scores)).

### The harness gap

The harness gap is just as large, and it is the part hearth controls. The code reviews found:

- three separate tool loops (gateway, window, `hearth code`)
- thinking off by default everywhere
- no system prompt in normal chat
- a window history of about 12K tokens of a 64K window, with tool results and sources dropped
- a coding agent missing project instructions, compaction by summary, todo/plan, plan mode, sub-agents, read-before-edit, checkpoints, resume, hooks, MCP, background shell, persistent allow-rules, retries, JSON repair, ripgrep and a verification loop
- search that stops at the first non-empty provider, with 400-character snippets
- RAG disabled, with no prefixes and no hybrid search
- no memory
- batch-only CPU STT
- full-size base64 images rewritten into SQLite on every save
- a window that re-renders whole messages per frame (hearth_today review)

### What the evidence says a harness is worth

The size of a harness effect is known only roughly. Terminal-Bench 2.0 ran the same model in different harnesses. It found differences of **0 to 14 points**: lean bash loops (Terminus 2, mini-SWE-agent) were often within 1-3 points of vendor harnesses and sometimes ahead. The exceptions were harnesses co-trained with their model (GPT-5 + Codex CLI, +8 to +16) and mismatched ones (Gemini 2.5 Pro + Gemini CLI, 13 points below Terminus 2) ([Terminal-Bench 2.0](https://arxiv.org/html/2601.11868v1)). Two lessons follow for hearth. First, the harness should match Qwen's native tool-call format and chat template rather than impose Claude's schemas verbatim. Second, the features that matter most for a weak model are environment feedback and context discipline, not feature count. In the same paper the most common command failure (24.1%) was calling a missing executable, and open models had command error rates up to 26.7%.

### Where test-time compute adds points

Test-time compute is the other measurable lever. For open 32B-class SWE agents, sampling several attempts and selecting with a verifier adds **5-13 absolute points**. One example is SWR-32B, from 55.0 to 68.2 at 8 samples ([SWE-World](https://arxiv.org/pdf/2602.03419)). Hybrid selection, with tests plus a judge, beats either alone ([R2E-Gym](https://arxiv.org/pdf/2504.07164)). These results come from fine-tuned dense 32B models on server hardware with 8-50 samples, so transfer to a 3B-active MoE at 42 tok/s is unverified.

## Ten design principles keep the system honest

The design follows from the evidence and from the plan's corrections. These principles decide trade-offs when items conflict.

**Measure before and after everything.** No merge on a score drop. Every score records the harness version, runtime version, model digest, quant and sampling settings.

**One agent core, thin clients.** The window, `hearth code`, `hearth chat` and finterm all talk to one engine-side loop. Claude Code's value comes from one harness serving every surface ([how Claude Code works](https://code.claude.com/docs/en/how-claude-code-works)).

**Cache-stable context.** In Ollama and llama.cpp the prompt cache is strictly prefix-based ([Ollama book](https://leanpub.com/read/ollama/prompt-caching)). Hearth measured 33 s cold against 1.6 s cached for a 16K prompt. The system prompt and tool list therefore stay byte-stable, volatile facts go at the end, history is append-only, and compaction is rare and done in bulk. Claude Code follows the same layering rule: system, then project context, then conversation. Changing the model, effort level or tool set invalidates the cache there too ([prompt caching](https://code.claude.com/docs/en/prompt-caching)). **One caveat is specific to hearth.** Ollama reloads the model when option values change (draft depth, num_batch). Every request must carry an identical option set; only `think` may vary.

**Spend local compute where a verifier exists.** That means tests, exact-quote checks and schema validation. Do not just generate more tokens: more turns and tokens did not predict success on Terminal-Bench.

**Capability separation by architecture.** No single context ever combines untrusted content, private data and an outbound channel without a human checkpoint. Prompting is not a defence.

**The GPU belongs to the chat model.** STT, rerankers and embedders run on CPU (plan correction). Image generation and VLM parsing take an exclusive lease.

**100% local.** No prompt, file or memory is sent to a cloud model. The only outbound traffic is web search and fetch (on request, as today) and downloads of models and updates.

**Borrow mechanisms, not code.** Reuse only MIT or Apache code with notices. Match the model's native formats.

**Do not chase ecosystem lock-in.** Skip phone calls to businesses, Pay checkout and Android Auto ([Gemini release notes](https://gemini.google/release-notes/)).

**The finterm contract is sacred.** The engine's default behaviour never changes under it. System prompts live in the clients, and any change finterm could notice bumps the contract version.

## The target architecture puts one agent core between four clients and a swappable runtime

### Components and interfaces

The architecture has six layers.

**Runtime layer.** It grows out of the existing `backends/base.py`. A `Backend` interface exposes `chat` (streaming, tools, think level, response_format, stop, tool_choice, usage), `embed`, `load/unload` and a `capabilities()` record: JSON-schema support, grammar, slot count, vision, MTP, prefix-cache visibility. Implementations are Ollama (today), llama-server, a generic OpenAI-compatible adapter for expert-cache engines, and the cloud adapters (Anthropic, Gemini).

**GPU scheduler.** It sits beside the runtime layer and hands out leases. Chat holds the GPU by default. CPU-only services never ask for a lease. Image generation and batch PDF parsing request an exclusive lease. The scheduler unloads chat, runs the job and re-warms chat, and it tells the user the cost.

**Router and test-time compute policy.** These choose tier and effort per request (described in the test-time compute section below).

**Agent core.** This is the heart of the design. It has:

- a **session store**: append-only JSONL transcripts plus a SQLite index
- a **context manager**: token accounting that includes tool-call arguments, a byte-stable prefix, bulk compaction and progress files
- a **tool registry**: built-in tools, MCP tools and deferred tools, where only names enter context until a search tool loads a schema
- a **permission engine**: modes, deny/ask/allow rules and hooks
- a **planner**: tasks and plan mode
- a **verifier**: tests after edits and citation checks
- a **serial sub-agent runner**
- a **taint tracker**
- a **checkpoint store**

**Knowledge service.** It handles ingest and parsing, hybrid indexing (SQLite FTS5 plus vectors), retrieval with a CPU reranker, memory and past-chat search, and citation verification.

**Modality services.** These are streaming STT, the turn detector, streaming TTS, the vision preprocessor and image-generation jobs.

Clients talk to two APIs. The existing OpenAI-compatible `/v1` stays exactly as finterm uses it, with bug 1 fixed. A new `/agent/v1` API adds:

- sessions: create, list, resume, fork
- `POST /sessions/{id}/messages`, which returns an SSE stream of typed events: text delta, thinking delta, tool call, approval request, tool result, task update, notification, usage, done
- `POST /approvals/{id}`
- a voice WebSocket

`hearth code`, `hearth chat` and the window become renderers of that event stream, and `hearth code -p --output-format stream-json` emits the same events. Claude Code's headless mode works the same way ([headless](https://code.claude.com/docs/en/headless)).

### Data flow of one agent turn

A turn moves through the core in a fixed order:

1. The client posts a message.
2. The core appends it after the stable prefix: system prompt, tool names, project instructions loaded once.
3. The router picks a tier and effort.
4. The runtime streams the reply.
5. Each tool call passes schema validation (with JSON repair), then deny/ask/allow rules, PreToolUse hooks and taint checks. It then executes, in parallel when the calls are independent and IO-bound, such as fetches.
6. Each result is capped against a per-turn total budget, marked trusted or untrusted, and appended.
7. Edits trigger the verifier.
8. When rounds run out, the core forces a final round without tools, so the user always gets an answer.
9. Compaction fires only near a threshold, in bulk, and writes a progress file first.

### Claude Code mechanisms the core borrows (described in hearth's own terms)

The official Claude Code documentation is the primary source for these mechanisms. Where it differs from first-hand operation, the docs win on facts.

| Mechanism (official docs) | Hearth design | Roadmap |
|---|---|---|
| Read returns numbered lines, caps output per call (about 25K tokens; files over 256 KB need ranges) and returns a marked partial page ([tools reference](https://code.claude.com/docs/en/tools-reference)) | `read_file` returns numbered whole lines, 400 per page, a correct next offset and an explicit PARTIAL notice. Images and PDF page ranges come later. | 1.14, 2.16 |
| Edit is an exact, unique replacement (`replace_all` for many). Read before edit. A change on disk is detected. Non-UTF-8 is refused ([tools reference](https://code.claude.com/docs/en/tools-reference)) | Keep hearth's exact-unique edit. Add read-before-edit, a staleness check by mtime + hash, fuzzy-match suggestions in the error, and multi_edit. Claude Code dropped MultiEdit from its reference, but the plan keeps it because batching saves turns at 42 tok/s; M0 decides whether it earns its place. | 2.4, 2.15 |
| Grep is ripgrep with files/content/count modes and respects .gitignore. Glob is sorted by mtime and capped ([tools reference](https://code.claude.com/docs/en/tools-reference)) | ripgrep-backed `grep` with modes, context lines and case flags. A `.gitignore`-aware glob replaces the os.walk listing. | 2.7 |
| Bash runs one process per command, with a 2-min default and 10-min max. Background tasks have a stop tool and an output file. A timed-out foreground command moves to the background. Output is capped at about 30K chars ([tools reference](https://code.claude.com/docs/en/tools-reference)) | Sandboxed `run_shell` with background jobs, completion notifications injected as labelled system reminders, output saved to a file with a preview, and missing-executable hints | 2.11, 2.12, 2.15 |
| Tasks replace the older todo tool. Plan mode is read-only and ends only with the user's approval ([tools reference](https://code.claude.com/docs/en/tools-reference)) | `tasks` tool (the plan's "todo") and plan mode, both kept visible in every client | 2.3, 2.10 |
| Modes: default, acceptEdits, plan, auto, dontAsk, bypass. Rules evaluated deny→ask→allow, first match wins, allow never overrides deny. `Tool(specifier)` syntax. Read-only commands never prompt. Bypass and auto are not honoured from project files ([permissions](https://code.claude.com/docs/en/permissions)) | The same evaluation order and mode cycle. Persistent prefix rules per project and per user. Project files can never grant bypass. The auto classifier is deferred, because a 3B-active classifier is not trustworthy. | 2.8 |
| Sandbox: bubblewrap + network namespace + proxy on Linux; writes limited to the work dir and temp; network by domain allowlist, empty at first ([sandboxing](https://code.claude.com/docs/en/sandboxing)) | anthropics/sandbox-runtime (Apache-2.0, verified via GitHub 2026-12-07) or an own bubblewrap wrapper with the same policy. Deny `~/.ssh`, `~/.aws` and hearth's token and config. **Hearth should not retry unsandboxed silently.** Claude Code's sandbox may retry a failed command unsandboxed unless that is disallowed; hearth should always ask. | 2.11 |
| CLAUDE.md layers, AGENTS.md fallback, `@` imports, path-scoped rules, auto memory (first 200 lines / 25 KB) ([memory](https://code.claude.com/docs/en/memory)) | Load AGENTS.md or CLAUDE.md (ancestors root→cwd) once into the stable prefix. Add auto memory as a MEMORY.md index with the same caps. | 1.12, 5.2 |
| Compaction near a threshold. A PreCompact hook. The summary keeps requests and key snippets, plus up to 5 recently touched files ([context window](https://code.claude.com/docs/en/context-window)) | Bulk compaction with a recall-first summary prompt, a progress file written before reset, and the 5 most recent files re-read. A weak model may do better with resets plus progress files: Anthropic found resets were "dead weight" only on stronger models ([Anthropic](https://anthropic.com/engineering/managed-agents)). | 2.2 |
| Sub-agents defined in markdown with tool allowlists, their own context, and only a summary returned. Explore is read-only ([sub-agents](https://code.claude.com/docs/en/sub-agents)) | Serial sub-agents on one GPU. Their value is context isolation. Explore is first. Each gets its own llama-server slot later, so it does not evict the main cache. | 2.9, 3.13 |
| Hooks: 34 events, JSON on stdin, exit 2 blocks, PreToolUse can allow/deny/ask ([hooks](https://code.claude.com/docs/en/hooks)) | Start with the core set: SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, PreCompact, Stop. Same contract. Hook output is treated as user feedback. | 2.13 |
| Skills: a description in context, the body loaded on invocation. Deferred MCP tool schemas via tool search ([skills](https://code.claude.com/docs/en/skills); [MCP](https://code.claude.com/docs/en/mcp)) | Essential on a 64K window. Only names and one-liners sit in context. | 5.8 |
| Checkpoints: one per prompt, `/rewind` for code, conversation or both. **Bash changes are not tracked** ([checkpointing](https://code.claude.com/docs/en/checkpointing)) | Hearth can do better. It snapshots the work tree (git stash-like objects in a private ref) before each prompt, so `/undo` also covers shell side effects inside the project. | 2.6 |
| Sessions stored as JSONL; continue, resume and fork; headless `-p` with json or stream-json and `--json-schema` ([sessions](https://code.claude.com/docs/en/sessions); [headless](https://code.claude.com/docs/en/headless)) | The same model in `/agent/v1`, with `--resume` and `-p` JSON streaming | 2.6, 2.16 |

### Reusable open code and its licences

The licences were checked against GitHub on 2026-12-07. **The Claude Code CLI and the TypeScript Agent SDK are "all rights reserved"**, so they serve as a design reference only, and no code or prompts may be copied. The Python Agent SDK is MIT but drives the proprietary CLI, so it is no use as an engine. Three repositories can be reused:

- **modelcontextprotocol/python-sdk (MIT).** It becomes the MCP client inside the agent core, covering stdio and streamable HTTP, OAuth, resources, prompts and elicitation.
- **anthropics/anthropic-quickstarts (MIT).** GitHub now names it claude-quickstarts. It is a source of reference agent-loop and computer-use patterns, which may be adapted with a notice.
- **anthropics/sandbox-runtime (Apache-2.0).** It moved from anthropic-experimental. It is the ready-made Linux sandbox, but it is a beta npm package needing Node, bubblewrap, socat and ripgrep ([GitHub](https://github.com/anthropic-experimental/sandbox-runtime)). That dependency is an open decision.

## Each function gets a design that plays to local strengths

### Coding agent: a lean loop with Claude Code's guardrails

`hearth code` becomes the first client of the agent core. It speaks Qwen's native tool-call format through the runtime's parser, because co-trained formats are where harness points come from. Its core tool set is small and non-overlapping, following Anthropic's guidance that if a human can't tell which tool to use, neither can the agent ([Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)):

- read
- edit and multi_edit
- write
- grep and glob
- run_shell (sandboxed, with background jobs)
- tasks
- explore sub-agent
- web search and fetch (approval-gated and tainted)
- MCP and skills, loaded on demand

**Edit format.** Search/replace is the default, and whole-file writes only for new or short files. Malformed edits get an exact error naming the failed block and the nearest lines. The reason is that mid-size open models produce well-formed diffs only 79-84% of the time on Aider's polyglot suite ([Aider leaderboards](https://aider.chat/docs/leaderboards/)), so recovery matters more than format choice.

**Startup context.** Each session loads AGENTS.md or CLAUDE.md and appends `git status`, OS and date after the stable prefix (plan Phase 1).

**Verification.** After edits, the verifier runs the detected test command. A failure raises thinking to `high` and feeds the failure back in (plan correction: low for routine turns, high for planning and after a failed test).

**Context and state.** Long tasks keep state outside the context, in a progress file plus git, as Anthropic's long-running-agent work recommends ([Anthropic](https://anthropic.com/engineering/effective-harnesses-for-long-running-agents)).

**Permissions.** Approvals carry over the existing per-session y/always/N behaviour, extended with persistent prefix rules, the three-mode cycle and hooks.

**Measuring the harness, all locally.** Claude Code can be pointed at a local model through an Anthropic-compatible endpoint (Ollama provides one; verify on 0.40.21). Running Claude Code with the local Qwen4 against hearth code with the same Qwen4 on the same private suite isolates harness quality from model quality without sending anything to a cloud. It is the cleanest test of whether hearth's harness is at par.

### Primary chat and fast chat: one model, two effort levels, always warm

Fast chat stays the same model as primary chat by design (plan correction). Switching models costs a reload of about 53 s. The difference between the two roles is the thinking level and the system prompt:

- **Fast chat** sends think off (or low) with a short prompt.
- **Primary chat** chooses per question: low by default, high when Think is on or the router detects planning or multi-step reasoning.

**The unasked risk to fast chat is the cold load, not the think level.** A single 53 s cold start loses to Haiku 5.5 on every short task that day. The engine therefore keeps the model warm on AC power, pre-warms when the window opens, and keeps the default system prompt byte-stable so its prefix stays cached.

**Defaults.** The window and `hearth chat` get a default system prompt, but the engine does not, to protect finterm. The window's history budget rises to about 60% of context, counted in tokens, and condensed tool results and sources stay in history (Phases 1 and 3).

**Long context.** Qwen4 offers more context than hearth uses. Only 10 of 41 layers keep a KV cache, at 10.6 KiB/token. So 128K costs about another 680 MiB of VRAM, taken from experts. But at the measured 1,066 tok/s prompt read with num_batch 2048, a cold 128K prefill takes about two minutes. Hearth therefore offers 128K as an opt-in long-document mode measured in M0, not as the default. It concedes 1M-context parity honestly.

### Research and web: more evidence per source and citations the code can check

The gateway's "first non-empty provider wins" search becomes a merged, deduplicated and reranked search. SearXNG is primary. **Brave's free API tier ended in February 2026.** It now gives $5 of monthly credit, about 1,000 queries, and needs a card ([implicator.ai](https://www.implicator.ai/brave-drops-free-search-api-tier-puts-all-developers-on-metered-billing/)), so the fallback chain needs review.

**Extraction** uses trafilatura with a readability fallback, plus a real PDF path. Benchmark rankings conflict by dataset ([webcontentextraction.org](https://webcontentextraction.org/)).

**Citations.** The writer gets excerpts of at least 1,500 characters, numbered by span. In an on-device 4B study, raising excerpts from 400 to 1,500 characters lifted citation faithfulness from 0.45 to 0.58 ([arXiv 2607.12257](https://arxiv.org/pdf/2607.12257)). Every citation must quote its span verbatim. Code checks the quote by string match, and a judge pass flags unsupported claims. LLM checkers like FACT missed deliberately corrupted citations ([DREAM](https://arxiv.org/html/2602.18940v1)), so the string match is the trusted part.

**Research mode** copies the orchestrator-worker pattern. In Anthropic's internal eval it beat a single agent by 90.2%, and token use explained 80% of the variance ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)). Hearth runs the workers serially and read-only, with search and fetch only, so the value is clean contexts rather than speed. A "heavy" option runs several shorter attempts and synthesizes them, the pattern behind Tongyi's 30B-A3B gains ([Tongyi thread](https://threadreaderapp.com/scrolly/1967988004179546451)). Expect runs to take minutes at 42 tok/s. Since multi-agent research spends about 15 times the tokens of chat, the UI shows a time budget, not a spinner.

### Knowledge, RAG and memory: one hybrid index for files and past chats

**Retrieval stack.** Phase 1 fixes the nomic-embed-text `search_query:`/`search_document:` prefixes and re-indexes. Phase 3 then builds the measured recipe: SQLite FTS5 BM25 plus vectors, reciprocal rank fusion, and a CPU reranker on the top 50-100.

**Reranker choice is open, because the evidence conflicts.** Qwen3-Reranker-4B leads on MTEB-R ([HF](https://huggingface.co/Qwen/Qwen3-Reranker-8B)). The 0.6B model trails jina-reranker-v3 and bge-reranker-v2-m3 on an independent benchmark ([arXiv 2606.19037](https://arxiv.org/pdf/2606.19037)). M0's retrieval suite picks the reranker on hearth's own documents.

**Embeddings.** Upgrade candidates are permissive models only: Qwen3-Embedding-0.6B, EmbeddingGemma, Granite R2. Jina v5-text-small is excluded from defaults because it is CC BY-NC ([Jina](https://jina.ai/news/jina-embeddings-v5-text-distilling-4b-quality-into-sub-1b-multilingual-embeddings)).

**Contextual chunk notes** are an idle-time option. They cost about an hour per 2,000 chunks at 42 tok/s.

**Projects** scope stores, files and instructions. Retrieval is automatic within a project, which answers the most common Open WebUI complaint ([switchmytool](https://www.switchmytool.com/blog/best-open-webui-alternatives)).

**Memory** follows Claude's design rather than an auto-injected profile ([Simon Willison](https://simonwillison.net/2025/Sep/12/claude-memory/)). Past chats are indexed in the same retriever. A `search_past_chats` tool and a small memory file the user can edit back it up. Deleting a chat deletes the memories drawn from it, and import and export are supported. Memory benchmark scores depend on the answering model (Mem0 moved from 49% to 94% when the model changed ([EverMind](https://evermind.ai/blogs/top-ai-memory-systems-benchmarked-in-2026))), so hearth runs LongMemEval locally before choosing any framework.

### Voice: a streaming cascade with semantic turn-taking

**Pipeline.** STT stays on CPU (plan correction: GPU memory belongs to the chat model's experts, and CUDA 12 libraries are missing on this CUDA 13 machine). This overrides the runtime notes' suggestion of Parakeet on GPU. Latency comes down in four steps:

1. beam 1 and smaller distilled models
2. streaming partials, with Parakeet TDT v3 or Moonshine on CPU evaluated in M0 (CPU latencies unmeasured)
3. Smart Turn v3 for semantic end of turn: about 8 MB, 12.6 ms on a server CPU, 23 languages ([Daily](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/)), in place of RMS endpointing
4. an eager reply that starts the LLM on a predicted end of turn and discards it if the user keeps talking

**Hard parts.** The two expensive steps are the silence wait and the LLM's first token. The voice system prompt must stay cached and the model warm. The local-voice project's 2.4-4.8 s turned into 0.87 s largely through keep-alive and scheduling fixes ([local-voice](https://github.com/mthomas100/local-voice)).

**TTS.** Kokoro on CPU runs at RTF about 0.65 ([benchmark](https://raw.githubusercontent.com/gauravvij/kokoro-tts-vs-supertonic-3-tts/main/results/benchmark_report.md)). Its first chunk must be a short clause, because whole-sentence synthesis costs seconds on CPU.

**Interaction.** Barge-in already works and stays. Voice and chat share one transcript with provisional messages, as GPT-Live does ([OpenAI](https://openai.com/index/continuous-voice-interaction-with-gpt-live)).

**Where hearth stands.** It can beat Claude voice, which is turn-based ([TechCrunch](https://techcrunch.com/2026/07/23/anthropic-updates-claude-voice-mode-with-more-capable-models/)), on interruption, camera input and privacy. Against Gemini Live (45+ languages, camera and screen sharing ([Google help](https://support.google.com/gemini/answer/15274899?hl=en))) it is behind on language coverage until multilingual STT and TTS land. Hearth's TTS is English-only today.

### Vision: let the processor set the resolution

**Images and thinking.** Images stop forcing thinking off (bug 9).

**Image policy.** The client downscales to the model processor's pixel budget, read from the checkpoint's preprocessor config, which is authoritative ([HF config](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B/blob/main/preprocessor_config.json)). It shows the estimated token cost and keeps originals on disk with only references in SQLite. Today, full base64 is rewritten into the database on every save.

**PDFs** go hybrid: the text layer first, with pages rasterized at about 150 dpi for scans, charts and forms ([NVIDIA](https://developer.nvidia.com/blog/approaches-to-pdf-data-extraction-for-information-retrieval)).

**Camera and screen** copy Gemini Live's published pattern: about 1 fps at about 768×768 JPEG, changed frames only, stale frames dropped while the model is busy ([Vertex docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/live-api/send-audio-video-streams)).

**Video files** are sampled at 1-2 fps with a frame cap and a total pixel budget.

**A runtime constraint.** The vision projector's 248 MiB compute buffer is why LLAMA_ARG_FIT_TARGET 512 caused a CUDA out-of-memory error at load (see the LLAMA_ARG_FIT_TARGET test in hearth_today). Every VRAM tuning change must be load-tested with vision on.

### Image generation: an exclusive GPU lease with an honest cost

**Model upgrade.** SDXL gives way to Z-Image-Turbo (INT8 about 6.2 GB) or FLUX.2 [klein] 4B (about 6.8 GB). Both are Apache-2.0 ([vdf.ai](https://vdf.ai/blog/best-local-image-generation-models/)). FLUX.1 [dev] is excluded for its non-commercial licence.

**Scheduling.** Neither model can share 12 GB with the chat model. The scheduler formalizes the existing careful handover: unload chat, generate, re-warm.

**Cost and persistence.** The cost is that every image session costs a chat cold load of about 53 s. The UI states this, batches requests, and re-warms in the background. Images are persisted, and editing (img2img and inpaint) follows.

**Standing.** Hearth wins on caps: Gemini's free tier is about 20 images a day per the help page, though the column mapping is unverified ([Gemini limits](https://support.google.com/gemini/answer/16275805)). It loses on 4K quality.

### MCP and agents: lead on safety, match on protocol

**Protocol coverage.** The agent core's MCP client, built on the MIT Python SDK, adds streamable HTTP, OAuth, resources, prompts and elicitation. Claude made elicitation and MCP-started background tasks generally available in late 2026 ([Claude changelog](https://claude.com/changelog)).

**Context budget.** Tool schemas are deferred: names in context, schemas fetched on demand. This is essential with a 64K window.

**Pinning and rug pulls.** Each server's tool names, descriptions and schemas are hashed on approval and re-prompted on any change. This is the defence against rug pulls, which the Cloud Security Alliance documented as an attack class in 2026 ([CSA](https://labs.cloudsecurityalliance.org/research-rb/csa-whitepaper-mcp-security-tool-poisoning-20260506-csa-styl/)). Hearth shows full descriptions to the user and installs only pinned versions.

**Approval UI.** An approval card in the window offers allow once, allow always, or deny, per tool.

**Skills and scheduled tasks.** Skills follow Claude's on-demand pattern. Scheduled tasks (both vendors ship them: Claude Code scheduled tasks; Gemini Tasks, 2026-11-17) map to a local timer that starts headless agent sessions.

**Browser and computer use.** `agy` has a /browser sub-agent and Gemini has computer use on the Mac. A browser or computer-use sub-agent is the riskiest feature on the list, so it is placed last and put to the user as a decision.

### Client UX: the apps' standard, offline and accessible

**Checklist.** The window's UX checklist is the frontier floor drawn from the product notes:

- projects with files and instructions
- memory the user can view, edit, import and export
- artifacts and canvas
- code execution on uploaded files (sandboxed)
- web citations with a sources panel
- research mode
- MCP with approvals, elicitation and background tasks
- skills
- scheduled tasks
- edit, branch and regenerate any answer
- search, rename and export
- persisted thinking, tool cards and images
- offline code highlighting, math and Mermaid
- tray and hotkey

**Rendering.** The window keeps its framework-free stack and switches to incremental rendering of the last block, in the style of streaming-markdown ([GitHub](https://github.com/thetarnav/streaming-markdown/)). Unclosed fences are tolerated, and KaTeX and Mermaid are deferred until their block closes. This fixes the O(n²) whole-message re-render.

**Accessibility.** One polite live region announces the finished reply instead of every token ([Smashing](https://smashingmagazine.com/2026/11/making-immersive-llm-chat-experiences-more-accessible/)). Modals get focus traps, and hover-only actions become keyboard-reachable.

**Model list.** The 5-second polling of `/api/models` becomes a pushed event.

## Runtime and model strategy: keep Ollama, earn every swap with the suites

### Runtime: keep Ollama, test the alternatives behind one interface

Hearth's 42-49 tok/s on Ollama sits at the ceiling of static expert placement. On a 12 GB RTX 4070, llama.cpp reached 46.5 tok/s, while the expert-caching engine Strata reached **104 tok/s on the same Q4_K_M** with a 90.9% expert-cache hit rate ([lifeidle matrix](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks)). On a 16 GB 5070 Ti desktop with 32 GB RAM, one user reports Strata decoding at 200-240 tok/s and prefilling at 3,600-4,500 tok/s on UD-IQ4_XS ([HF discussion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/36)). These are community figures from desktop cards with more VRAM and bandwidth, and laptop numbers will not transfer directly.

The alternatives each carry a catch:

- **Strata**: documents no tool calling, JSON-schema support or vision.
- **Basalt**: its Qwen4 support is an unmerged PR, and its 42.2 GB NVFP4 pack is likely infeasible on 32 GB RAM.
- **vLLM**: takes 92% of VRAM by default, which makes it a poor co-tenant ([tensorfoundry](https://tensorfoundry.io/blog/llm-inference-servers-compared)).

The strategy therefore runs in three stages:

1. Ollama is pinned: 0.40.26 since 2026-12-27 (before that 0.40.21). It moves only to one that passes the suites.
2. Add llama-server behind the interface. It brings multiple slots (so sub-agents keep their own cache), GBNF and JSON-schema constrained tool calls, MTP, and the expert-cache RFC (+84% decode on a 4090 ([llama.cpp #28248](https://github.com/ggml-org/llama.cpp/discussions/28248))) if it merges. Adopt it only if M0 shows a win.
3. Trial Strata through the generic OpenAI-compatible adapter. Accept it only if model_check (JSON, tools, exact figures, long context) and the vision checks pass.

A 2-2.5× decode gain would matter more to agent wall-clock time than any prompt tweak, which makes stage 3 the single biggest speed opportunity.

**Since 2026-12-26 the expert cache comes with Ollama.** llama.cpp merged it, and Ollama 0.40.25 passes `LLAMA_ARG_*` on to its llama-server, so hearth's supervisor turns it on (`LLAMA_ARG_MOE_CACHE_FIT=1`). Measured on this laptop through Ollama, one run each, 64K context: decode 43 → 67-84 tok/s, 48 → 67 after a 21K-token prompt; prompt reading (1,067 tok/s), peak VRAM and RAM unchanged. Left to choose, llama.cpp pins all 19 GB of experts in RAM: faster still (89-95 tok/s on llama-server alone), but 4 GB of 32 stayed free, too little beside speech, images and a browser. So hearth asks for mmap (`LLAMA_ARG_LOAD_MODE=mmap`). A CPU share of the misses (0.5, 6 threads) gained nothing clear. The setting is there from Ollama 0.40.24 on; hearth asks the Ollama it starts for its version, and leaves an older one as it was. **The uncensored build is faster but worse with tools, so it is not marked:** 36.2 and 36.7 tok/s without, 55.6 and 56.4 with it (Ollama 0.40.26, alternated, six prompts a run), but the tools suite fell from 92.9% to 78.6%, six trials each, the same two more tasks failing every time (a weather tool called for 17 times 3; "$12.5bn" recorded as 12.5). The cache does not make either build worse: fed 807 tokens of real text one at a time, the mean surprise was 2.1933 without and 2.1925 with it (standard), 2.1690 and 2.1681 (uncensored), a paired difference of 0.001 ± 0.02. It does move single probabilities (0.12-0.14 nats a token, as much as another split of the layers between GPU and CPU does, up as often as down), most likely because experts computed on the CPU are rounded differently from those on the GPU. The uncensored build is near the edge on those two tasks: it calls the weather tool with a probability of 0.78-0.85 with or without the cache, and which layers fit on the GPU that day decides the run, so trials within one start of the engine are not independent. For "$12.5bn" the right first token falls from 0.90 to 0.28 with the cache, and the same token of the standard build from 0.28 to 0.01 in that forced position. The standard build holds: citations 81.8% with, 80.7% without (8 trials each), tools 89.3% and 92.9% (4 trials; the difference is one task missed twice). **Not every model gains:** nemotron-cascade-3 fell from 21-26 tok/s to 4-5 (four prompts each way), and a dense model stays as it was. The setting is one for all Ollama loads, so it is on only while every bound chat model has `expert_cache` in catalog.json. When a switch of models changes that, the supervisor starts Ollama again under the scheduler's exclusive lease (4.12), so replies finish and new messages wait; downloads hold it back. The cost of mmap is a cold start: with the file out of the page cache, replies ran at 18, 26, 48, 58 and 76 tok/s. `readahead.py` reads just the experts (19 GB in 9 s with 8 threads; the n-gram table stays on disk) when Ollama starts: the first reply then ran at 74 tok/s and took 9 s instead of 24. The files of the installed models not in use are let go of first: the pages of one that ran otherwise pushed out a third of those just read (back from nemotron-cascade-3, the first three replies ran at 17, 41 and 43 tok/s; with it, 63, 76 and 75). HorizonKV (the KV cache on NVMe) was looked at too and does not fit: its Qwen4 path is for Apple's MLX, it reads and writes slower at 64K, and the KV cache is 0.7 GB here.

### Quant choice: UD-IQ4_XS is the leading candidate, pending a measured A/B

The installed model is Ollama's library Q4_K_M. The community matrix scores Unsloth's quants against BF16 at 95.3% ([lifeidle](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks)):

| Quant | Resident size | Accuracy | KLD | Notes |
|---|---|---|---|---|
| UD-IQ4_XS | 20.5 GB | 95.2% | 0.053 | Smaller and more accurate than UD-Q4_K_M |
| UD-Q4_K_M | 23.7 GB | 94.4% | — | |
| ggml-org Q4_K_M | 21.9 GB | — | 0.1252 | 87.9% top-token agreement; markedly worse than Unsloth's quants |
| GSQ-RCO IQ3_XXS | 14 GB | 99.6% fidelity | — | Different benchmark set |

**It is unknown whether Ollama's library Q4_K_M equals ggml-org's.** It is also unknown whether Ollama 0.40.21 can import an Unsloth Qwen4 GGUF with its n-gram table and MTP head. llama-server can.

The notes' worry that UD-IQ4_XS plus the 11.5 GB n-gram table overflows 32 GB assumes the table sits in RAM. Hearth's measurement shows the 13.1 GiB table already read lazily from disk, so the constraint is softer than the notes suggest.

Decision path: A/B the installed Q4_K_M, UD-IQ4_XS and GSQ-RCO IQ3_XXS on the M0 suites, and switch only on a measured win. One of the memory notes still describes a Qwen 3.8 2-bit trial as live. hearth_today is authoritative: Qwen4 is live.

### Tuning measurements that are ready to apply

Two tuning results are already measured.

**num_batch 2048 triples prompt reading**, from 328 to 1,066 tok/s, and directly cuts the cost of every cache miss. A 60K re-prefill drops from about 3 minutes to under 1. It needs a VRAM check with the vision buffer.

**MTP depth must be one fixed value**, because a change reloads the model. M0.11 measured it on this laptop (1.17): depth 0 gave 43-46 tok/s against 37-43 at depth 1 over three trials each, so MTP is off. Experts spilling to CPU make checking the draft tokens cost more than they save, as the matrix predicted. Ollama's default depth of 4 is about a third slower still. Revisit only with new draft weights or a different split; see 1.17.

### One-GPU scheduling and the RAM budget

The scheduler enforces the agreed split. Chat keeps the GPU. STT, TTS, embedder and reranker run on CPU. Image generation and VLM document parsing take exclusive leases during idle time or with an explicit cost shown.

The scheduler also yields. It detects other GPU processes, such as games, and unloads rather than letting them crash. It detects GPU-mode changes too: on this ASUS laptop a mode switch applies only at shutdown, and Integrated mode silently moved hearth to CPU on 2026-11-29. Hearth already warns when a loaded model runs on CPU (a0f122d).

RAM is contested as well. About 13.5 GiB of experts, the n-gram page cache, CPU STT, TTS and reranker models, the browser and the desktop all share 32 GB. M0 must record peak resident memory under a voice-plus-RAG load.

## Test-time compute policy: thinking is a budget, and verifiers decide

At 42 tok/s, 1,000 thinking tokens cost about 24 s, so effort must be chosen per task, the way Claude's adaptive effort parameter does it. Ollama 0.40.21 accepts `low` and `high` for Qwen4. Whether it accepts `xhigh` is unverified. One Qwen4 user found `high` more productive than `xhigh` for agentic coding ([HF discussion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/36)).

| Level | Used for | Attempts and verification |
|---|---|---|
| off | fast chat, classification, finterm JSON unless it asks, voice replies | 1; schema validation for JSON |
| low | default primary chat, routine agent turns and tool rounds | 1; tests after edits |
| high | Think toggle, plan mode, planning turns, research synthesis, **the turn after a failed test** | retry with the failure fed back, up to a set count |
| xhigh / "deep" | explicit user request; hard bug after repeated failures | opt-in best-of-N (N = 2-4) when tests exist. Selection order: tests first, then the same model as judge for ties, then the user. Time budget shown up front. |

The router enforces a wall-clock budget per request and shows it. It also records which level solved each task, so M0 can tune the policy. Best-of-N runs serially on one GPU, so N multiplies wall-clock time. The literature says selection, not sampling, is the bottleneck ([SWE-ZERO](https://arxiv.org/pdf/2604.01496)), so hearth never samples without a verifier.

## Evaluation (M0) is the first deliverable and the merge gate

### The suites

M0 builds the suites the plan names and adds the ones needed to make "par" defensible.

**Coding.** A private suite of 20-30 real tasks from the user's own repositories, with hidden tests, run via `hearth code -p`. It is the primary parity measure, because public benchmarks leak into training data. A Terminal-Bench 2.x subset of 20-30 tasks with 2-3 trials runs through Harbor or `inspect-harbor` as the public anchor ([inspect-harbor](https://pypi.org/project/inspect-harbor/0.4.6/)). The full 89 tasks is likely a 6-15 hour overnight run at hearth's speed (an extrapolation). The paper's own table caption says 74 tasks, which conflicts with 89 ([Terminal-Bench 2.0](https://arxiv.org/html/2601.11868v1)). Aider polyglot measures edit-format well-formedness.

**The remaining suites:**

- RAG retrieval top-5 against gold chunks
- citation support with exact-quote checks
- model_check tool checks, including a regression test for the presence-penalty fix in 8cc92a4
- latency: warm and cold time to first token, prefill and decode rates, voice end of speech to first audio at p50 and p95, barge-in stop time
- vision Q&A on documents and charts
- LongMemEval subset
- finterm contract tests for response_format, stop and tool_choice
- injection and rug-pull canaries
- the UX checklist

**References.** The baseline and the Claude and Gemini reference runs use Claude Code with Opus 5.5 and Fable 5.2 for coding, and the Claude and Gemini 4 apps or APIs for the other functions. These reference runs are made by the developer in the vendors' own products, outside hearth; their answers are stored per suite version, so they are made once and local models re-run for free. Hearth itself never calls a cloud model. The harness-parity run (Claude Code driving the local model) measures hearth's harness itself.

### Judging and gating

Wherever possible, judging is executable: tests pass, the shell end state matches, the quoted span exists. Open chat is judged by a third model family with A/B order swapped and length controlled, because position bias is systematic ([Judging the Judges](https://arxiv.org/html/2406.07791v9)).

**The gate must respect noise.** A 50-task suite at about 50% solve rate has roughly ±7-point 95% bounds. "No merge on a score drop" therefore means no drop beyond the suite's measured run-to-run variance, with repeated trials for anything near the line. Every record stores the harness commit, runtime version, model digest, quant and sampling settings.

## Security and privacy: break the lethal trifecta by construction

### The lethal trifecta and taint tracking

The governing threat model is Simon Willison's lethal trifecta. An agent that combines untrusted content, private data and an outbound channel can be exploited ([Simon Willison](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)). Model awareness does not help: Claude Sonnet 5 was observed to "narrate-then-comply", naming an injection and then performing the exfiltration call anyway ([arXiv 2603.22489](https://arxiv.org/html/2603.22489v1)).

Hearth therefore tracks taint per session. Once a turn has read web pages, fetched files, RAG over downloads or MCP output, these actions require explicit approval:

- outbound network calls
- unsandboxed shell
- memory writes
- MCP actions with side effects

Research sub-agents hold only search and fetch tools and return structured findings. This is a lightweight version of CaMeL's separation, which kept 77% task success with security guarantees against 84% undefended ([CaMeL](https://css.csail.mit.edu/6.5660/2026/readings/camel.pdf)).

### Loopback APIs, DNS rebinding and SSRF

The code review of the guards turned up an unasked finding. Both the engine (`middleware.py`) and the window (`app.py` `_LocalGuard`) already validate the Host header and refuse cross-origin requests. That is the right DNS-rebinding mitigation, the same class as Ollama's CVE-2024-28224 ([NCC Group](https://www.nccgroup.com/research/technical-advisory-ollama-dns-rebinding-attack-cve-2024-28224/)).

**The live `allow_localhost: true` re-opens the door from the inside.** An injected page can steer `web_fetch` to `localhost`. Ollama's API on port 11434 has no authentication, and hearth's own endpoints pass the Host check because the request genuinely comes from localhost. A follow-up fetch with data in the query string then exfiltrates whatever was read. Setting `allow_localhost` to false (Phase 1) is a security fix, not a preference.

Later, per-client bearer tokens for finterm, stored in owner-only files, harden the API further. Secrets never enter model context or environment; the tool layer injects them after the model decides to call.

### Sandboxing and MCP supply chain

**Shell sandbox.** The coding agent's shell runs inside bubblewrap: network off by default, writes limited to the project and temp, and no access to `~/.ssh`, `~/.aws` or hearth's config and tokens. It does this before any code interpreter ships (plan rule). Sandbox-escape benchmarks exist ([AISI](https://www.aisi.gov.uk/blog/can-ai-agents-escape-their-sandboxes-a-benchmark-for-safely-measuring-container-breakout-capabilities)), so the sandbox is one layer among several, not a guarantee.

**MCP supply chain.** Known incidents include the GitHub MCP issue-injection that leaked private repos, the Supabase ticket injection, a cloned Oura server and a fake Postmark package ([UpGuard](https://www.upguard.com/blog/mcp-security-incidents)). They justify pinned versions or digests, hashed descriptions and re-approval on change.

### No cloud models: decided

Hearth runs 100% locally (user decision, 2026-12-07). Nothing is sent to Claude, Gemini or any other hosted model, so there is no consent dialog, redaction or provider data-terms problem to design. Two consequences: the unused `gemini` backend in the live `~/.hearth/config.yaml` should be removed, and `hearth provider add` (which can register a cloud OpenAI-compatible server today) should warn that this takes data off the machine, or be limited to servers on the local network. The remaining outbound traffic (web search and fetch, model and update downloads) keeps its current controls plus 1.5, 1.6 and 3.12.

## Laptop and operations: power, rollback and licences decide daily trust

### Power and thermals

Decoding is memory-bandwidth bound. On desktops, cutting the power limit cost under 1% throughput while saving 26-70 W ([InventiveHQ](https://inventivehq.com/blog/gpu-power-limit-tokens-per-watt)). Whether mobile drivers allow `nvidia-smi -pl` is unverified.

Hearth ships an AC/battery profile. On AC the model stays warm. On battery it unloads after a short idle period, so the dGPU can sleep, at the price of a cold load. The profile also reports joules per answer from nvidia-smi samples. No measured laptop thermals exist, so M0 records sustained tok/s over a 30-minute agent run.

### Updates, rollback and backups

Updates pin Ollama and models by digest, not by tag. A model or runtime upgrade passes the suites before it becomes the default. The previous model stays on disk for one-command rollback. That costs disk: about 37 GB per Qwen4 download, which is another unasked question.

Config drift is a demonstrated failure. Live config has differed from repo defaults twice: `allow_localhost`, and the 2-bit model trial. `hearth status` should report the drift. Chats and memory get scheduled SQLite snapshots plus export and import. A snapshot is mandatory before the Phase 4 DB migration. Crash bundles stay local and redacted.

### Licences

Hearth itself is Apache-2.0, so AGPL dependencies stay out of the core. Qwen4-35B-A3B is reported Apache-2.0, but the exact checkpoint card must be confirmed. One unverified report says the Qwen3.8 Flash Next licence asks coding-tool makers to obtain a licence ([AI in Plain English, paywalled](https://ai.plainenglish.io/qwen3-8-flash-next-asks-coding-tool-makers-for-a-license-01dabd983478)). That bears directly on any future model swap for the coding agent.

Parakeet and Canary are CC-BY-4.0, which needs attribution. Open WebUI has not been OSI open source since v0.6.6 ([Open WebUI licence](https://docs.openwebui.com/license/)). Weights are downloaded from the publisher at install time, with a NOTICE per model. The Smart Turn and Kokoro voice licences must be checked before bundling.

AMD, Windows and Mac remain untested, and every phase says so.

## The important questions nobody asked, with answers

| Question | Proposed answer or decision |
|---|---|
| Is hearth's harness or its model the bottleneck? | Run the same Claude model through hearth code and Claude Code (M0.8). The difference is the harness gap; the rest is the model. |
| Should hearth copy Claude Code's tool schemas? | No. Match Qwen's native tool format; co-trained formats gave +8 to +16 points on Terminal-Bench. Borrow behaviours, not schemas. |
| What silently destroys local speed? | Anything that rewrites the prompt prefix or changes options: compaction, mid-history trimming, a date in the system prompt, toggling MTP or num_batch. These cost 33 s against 1.6 s per turn. Treat the prefix as an invariant. |
| Compaction or reset for a 3B-active model? | Both, with progress files. Measure on long tasks in M0. A weaker model likely benefits more from resets than Opus does. |
| What really makes "fast chat" fast? | Being warm. A single 53 s cold load loses the day to Haiku 5.5. Use a keep-warm policy on AC and pre-warm when the window opens. |
| Can a web page make hearth read local services? | Yes, today, through `allow_localhost: true` and Ollama's unauthenticated port. Fixed in Phase 1. |
| Is memory an injection channel? | Yes, a persistent one. No silent memory writes from tainted turns; deletes cascade. |
| Is a free Gemini key safe for private data? | No. Block personal content by default and warn. |
| Will any of this break finterm? | Not if system prompts stay in clients, `/v1` stays stable, and response_format fixes ship with contract tests and a minor contract bump. |
| How noisy are hearth's own scores? | About ±7 points at 50 tasks. Gates use measured variance and repeated trials. |
| Is 1M context parity reachable? | Not usefully. KV memory is cheap (10.6 KiB/token), but cold prefill of 128K takes about 2 minutes. Offer 128K opt-in; concede 1M. |
| Who owns the GPU when the user asks for an image mid-coding? | The scheduler queues the job and states the chat re-warm cost of about 53 s. |
| Should hearth chase phone calls, Pay or Android Auto? | No. These are ecosystem lock-in features. |
| Should Claude Code's silent unsandboxed retry be copied? | No. Always ask. |
| Can `/undo` cover shell side effects? | Yes, with work-tree snapshots, which beats Claude Code, whose checkpoints skip Bash changes. |
| Where can hearth lead the open field? | Trifecta controls, a default sandbox, MCP pinning, power awareness, a secured local API, and published reproducible parity results with full configuration. |
| Multilingual parity with Gemini Live's 45+ languages? | Not today. Multilingual STT and TTS are placed in Phase 5. Qwen4's non-English quality is unmeasured. |
| Phone or remote access? | Later, only over a private overlay network with per-device tokens, never port forwarding. |

## The realigned roadmap keeps every agreed item and places the new ones

### How the roadmap is laid out

Items marked **NEW** come from this research. Everything else is verbatim from the agreed plan. Sizes are S, M or L; there are no time estimates. **Phase 2 grows from M to L** because it now carries the shared agent core (architecture item 1). This is a re-sizing, not a drop.

The plan's architecture items land as follows:

| Architecture item | Roadmap items |
|---|---|
| 1. Agent core | 2.1, 3.8 |
| 2. Test-time compute policy | 2.14 |
| 3. Router (local tiers only) | 2.14 |
| 4. Knowledge layer | 3.2, 3.5-3.7, 3.11, 5.2 |
| 5. Runtime abstraction | 3.13, 5.11 |
| 6. One-GPU scheduler | 4.12 |
| 7. Streaming modalities | 4.8, 4.11, 5.5 |
| 8. Window at the apps' standard | Phase 4, 5.3 |
| 9. Evaluation as infrastructure | M0.10 |

### M0: measure

| ID | Item | Size |
|---|---|---|
| M0.1 | Coding suite: private repo tasks with hidden tests, via `hearth code -p` | M |
| M0.2 | RAG retrieval accuracy suite | S |
| M0.3 | Citation-support suite | S |
| M0.4 | Tool checks via model_check (+ presence-penalty regression) | S |
| M0.5 | Latency budgets (warm/cold TTFT, prefill, decode, voice EoS→audio, barge-in) | S |
| M0.6 | Today's baseline + Claude/Gemini reference run (latest models), cached per suite version | M |
| M0.7 | **NEW** Terminal-Bench 2.x subset (20-30 tasks × 2-3 trials) via Harbor/inspect-harbor | M |
| M0.8 | **NEW** Harness-parity run, all local: Claude Code driving the local Qwen4 (Anthropic-compatible endpoint) vs hearth code with the same model | S |
| M0.9 | **NEW** Vision, LongMemEval, injection/rug-pull canaries, finterm contract tests, UX checklist | M |
| M0.10 | **NEW** Result records (harness, runtime, digest, quant, sampling) + noise-aware merge gate | S |
| M0.11 | **NEW** Hardware A/B: quants (Q4_K_M / UD-IQ4_XS / GSQ-RCO IQ3), MTP depth, num_batch, 64K vs 128K, thermals, joules/answer, peak RAM | M |

### Phase 1: fixes and defaults (S)

| ID | Item | Size |
|---|---|---|
| 1.1 | Native path passes response_format (json_object, json_schema), stop, tool_choice, stream usage; finterm contract tests + bump | S |
| 1.2 | Window drops its `web` MCP server when the engine's web tools are on | S |
| 1.3 | Total tool-result budget per turn and an un-raisable cap | S |
| 1.4 | A final tool-less round | S |
| 1.5 | Fetched text marked untrusted | S |
| 1.6 | allow_localhost false in the live config (**done 2026-12-07**, verified: loopback, LAN and ::1 fetches refused) | S |
| 1.7 | nomic prefixes + re-index | S |
| 1.8 | Images no longer turn thinking off | S |
| 1.9 | Thinking `low` for coding turns; per-question in the window (`high` when Think is on) | S |
| 1.10 | Default system prompt in the window and `hearth chat` (not the engine) | S |
| 1.11 | Window history budget ~60% of context in tokens | S |
| 1.12 | Coding agent loads AGENTS.md/CLAUDE.md + git status (after the stable prefix) | S |
| 1.13 | Precise tool-call errors (with JSON repair and schema validation) | S |
| 1.14 | Whole-line reads of 400 lines | S |
| 1.15 | Counts tool-call text when sizing context | S |
| 1.16 | **NEW** Binary/PDF fetch stopgap: never return raw bytes as text | S |
| 1.17 | **NEW** num_batch 2048 and MTP depth from M0.11, one fixed option set per request | S |
| 1.18 | **NEW** Config-drift report in `hearth status`; model digest pinning; one-command rollback | S |
| 1.19 | **NEW (audit 2026-12-07, HIGH)** Window markdown renderer: one tokenizing pass that escapes as it emits (no regex over generated HTML; fixes a verified stored XSS via `{{…}}` + autolink, index.html:713-717); strict CSP | S |
| 1.20 | **NEW (audit, HIGH)** `hearth -p`: require a trusted folder; shell and web off unless `--yolo` (cli.py:965-981) | S |
| 1.21 | **NEW (audit, MEDIUM)** Always re-ask for edits to `.git/**`, hooks, rc/config, `conftest.py`, `.envrc`; "always" scoped per file | S |
| 1.22 | **NEW (audit, MEDIUM)** SSRF: connect to the validated IP (no re-resolve → no DNS rebinding); block every non-global address incl. 100.64/10; same in the client `web` MCP server | S |
| 1.23 | **NEW (audit, MEDIUM)** ComfyUI behind a Host-checking proxy or unix socket/token (it answers rebinding today) | S |
| 1.24 | **NEW (audit, MEDIUM)** Seeded MCP: pin npm versions; filesystem server rooted at a chosen folder; rag `index` and web fetch to new hosts need approval | S |
| 1.25 | **NEW (audit, LOW)** Drop the "set allow_localhost: true" hint from model-facing errors; `hmac.compare_digest` and key from env/file for `--api-key`; config/DB/logs 600 and dirs 700; release actions pinned by SHA; signed update manifest | S |

### Phase 2: coding agent (L, re-sized)

| ID | Item | Size |
|---|---|---|
| 2.1 | **NEW** Agent core in the engine with `/agent/v1` event API; `hearth code` as first client | L |
| 2.2 | Compaction by summary (+ progress file, reset option, PreCompact hook point) | M |
| 2.3 | Todo tool (tasks) | S |
| 2.4 | multi_edit with read-before-edit (+ staleness check) | M |
| 2.5 | Verify step after edits | M |
| 2.6 | /undo checkpoints (work-tree snapshots) and --resume | M |
| 2.7 | ripgrep search (+ gitignore-aware glob/listing) | S |
| 2.8 | Persistent command allow-rules (+ deny→ask→allow, mode cycle) | S |
| 2.9 | Read-only explore sub-agent (serial) | M |
| 2.10 | Plan mode | S |
| 2.11 | **NEW** Sandboxed shell via a Python wrapper (bubblewrap on Linux, Seatbelt on macOS; sandbox-runtime's policy, network off, sensitive dirs denied, no silent unsandboxed retry; Windows: approvals only) | M |
| 2.12 | **NEW** Background shell + completion notifications | M |
| 2.13 | **NEW** Hooks (core event set) | M |
| 2.14 | **NEW** Test-time compute policy and local router tiers (thinking escalation, retry with feedback, opt-in best-of-N) | M |
| 2.15 | **NEW** Robustness: backend retries, missing-executable hints, fuzzy edit suggestions, tests for `_compact` and multi-round runs | S |
| 2.16 | **NEW** Headless `-p` JSON/stream-JSON output; image input in hearth code | S |

### Phase 3: chat answer quality (M)

| ID | Item | Size |
|---|---|---|
| 3.1 | Condensed tool results and sources kept in history | M |
| 3.2 | Numbered citations + sources panel | M |
| 3.3 | Query rewrite and merge across providers (dedupe, rerank; Brave fallback review) | M |
| 3.4 | Readable page and PDF extraction | M |
| 3.5 | Hybrid search with CPU reranker | M |
| 3.6 | Auto-retrieval | S |
| 3.7 | Store per project | M |
| 3.8 | **NEW** Gateway and window tool loops replaced by the agent core; parallel execution of IO-bound tools | M |
| 3.9 | **NEW** Verbatim-quote citation verification; ≥1,500-char excerpts | S |
| 3.10 | **NEW** Research mode (serial read-only sub-agents, synthesis, heavy option, time budget) | M |
| 3.11 | **NEW** Embedding upgrade evaluation (permissive models); optional idle-time contextual notes | M |
| 3.12 | **NEW** Per-session taint tracking (trifecta controls) | M |
| 3.13 | **NEW** Runtime interface with capability flags + llama-server backend (adopt on suite win) | M |

### Phase 4: window UX (M)

| ID | Item | Size |
|---|---|---|
| 4.1 | Incremental streaming render | M |
| 4.2 | Offline highlighting/math/diagrams | M |
| 4.3 | Edit/branch/regenerate any answer | M |
| 4.4 | Search/rename/export | S |
| 4.5 | Persist thinking/tool cards/images (with DB migration; snapshot first) | M |
| 4.6 | Downscale images (originals on disk, references in DB) | S |
| 4.7 | Accessibility pass (one live region, focus traps, keyboard reach) | M |
| 4.8 | Faster CPU STT with partial transcripts | M |
| 4.9 | **NEW** Approvals UI for tools and MCP | M |
| 4.10 | **NEW** Projects and custom instructions UI | M |
| 4.11 | **NEW** Semantic end-of-turn (Smart Turn), streaming TTS first chunk, eager reply, shared voice/chat transcript | M |
| 4.12 | **NEW** One-GPU scheduler with leases, yield to other GPU processes, GPU-mode detection | M |
| 4.13 | **NEW** Tray/hotkey; pushed model list instead of polling; no hover-only actions | S |
| 4.14 | **NEW** Power profile (AC/battery keep-alive); scheduled backups, export/import | S |
| 4.15 | **NEW (UX review)** Window composer controls, as in Claude's and Gemini's apps: thinking level (off / low / medium / high, not on/off), web search and per-chat tool toggles in a "+" menu, a context-usage meter, the model that answered shown on each answer | S |
| 4.16 | **NEW (UX review)** Chat list: pin/star, and search over message text (with 4.4); styles (concise / explanatory / custom) with 4.10 | S |
| 4.17 | **NEW (UX review)** Files the model makes (docx, xlsx, pptx, pdf, csv, charts) offered as downloads and previews, via the code interpreter (needs 5.4) | M |
| 4.18 | **NEW (UX review)** Terminal rendering for `hearth chat` and `hearth code`: markdown (headings, lists, tables, highlighted code), wrapped to the terminal, `NO_COLOR` respected; thinking shown collapsed with a key to expand | M |
| 4.19 | **NEW (UX review)** Terminal input, as in Claude Code and Gemini CLI: multi-line (Shift+Enter / `\`+Enter, bracketed paste), Tab completion of commands and paths, `@path` to put a file or folder in the turn, `!command` to run a shell line (approved as usual), persistent history (Ctrl-R), Esc to interrupt, image paste | M |
| 4.20 | **NEW (UX review)** Terminal status: a status line (model, context %, mode, folder, git branch), `/context` and `/stats` (tokens, time, tool calls), `/compact` by hand (with 2.2), `/init` writing an AGENTS.md (with 1.12), `/memory` (with 5.2) | S |
| 4.21 | **NEW (UX review)** Custom slash commands from `.hearth/commands/*.md` and `~/.hearth/commands/` (arguments substituted), shared by the CLI and the window | S |
| 4.22 | **NEW (UX review)** `-p` reads piped stdin as the task's material (`git diff \| hearth -p "review"`), with 2.16's JSON output and exit codes a script can rely on | S |

**UX review (2026-12-07).** The window and both terminals were compared with the current Claude apps and Claude Code, and the Gemini app and Gemini CLI. Already planned and still right: edit/branch (4.3), search/rename/export (4.4), highlighting/math/diagrams (4.2), approvals UI (4.9), projects and instructions (4.10), artifacts/canvas (5.3), memory (5.2), camera and screen share (5.5), research mode (3.10), citations panel (3.2), plan mode, todos, resume, checkpoints, hooks, sub-agents and JSON output (2.x). Missing from the plan, and added as 4.15-4.22: the composer's controls, pins and styles, files the model makes, and above all the terminal experience. The terminals today print raw markdown, take one line at a time, complete nothing, forget history on exit, and show no context use, while Claude Code and Gemini CLI do all of these. Two surfaces (`hearth chat`, `hearth code`) stay as one program with `/chat` and `/code`, as now: Claude Code and Gemini CLI are one agent that can also just talk, and 2.1's agent core makes that possible here.

### Phase 5 (L)

| ID | Item | Size |
|---|---|---|
| 5.1 | MCP client in `hearth code` (MCP Python SDK: HTTP, OAuth, resources, prompts, elicitation) | M |
| 5.2 | Memory across chats (search_past_chats, editable memory file, delete cascade, import/export, coding auto memory) | M |
| 5.3 | Artifacts/canvas | L |
| 5.4 | Sandboxed code interpreter | M |
| 5.5 | Video and camera input (+ screen share) | M |
| 5.6 | ~~Opt-in cloud escalation~~: dropped by decision 1 (hearth stays 100% local); replaced by removing the unused cloud backend and a warning on `provider add` | S |
| 5.7 | Ollama 0.40.22 when stable (suite-gated) | S |
| 5.8 | **NEW** MCP pinning/hashing and rug-pull re-approval; deferred tool loading; skills | M |
| 5.9 | **NEW** Local scheduled tasks | M |
| 5.10 | **NEW** Image model upgrade (Z-Image-Turbo / FLUX.2 klein) + editing | M |
| 5.11 | **NEW** Expert-cache engine trial (Strata) behind the backend interface | M |
| 5.12 | **NEW** Multilingual STT/TTS | M |
| 5.13 | **NEW** Per-client API tokens | S |
| 5.14 | **NEW** Remote access over a private overlay with per-device tokens | M |
| 5.15 | **NEW** Browser and computer-use sub-agent (in scope, decision 9): Qwen4's vision reads the screen; runs in its own sandboxed browser profile with no access to the user's files, memory or signed-in sessions; asks before submitting forms, purchases, sending messages or downloads; its page text is untrusted (3.12) | L |

**Every phase:** rerun the suites, write tests, update the README, and bump the contract where finterm could notice. State the security position per phase (untrusted content, MCP approvals in the UI, sandbox before any code interpreter, no cloud models). Note that other platforms (AMD, Windows, Mac) are untested.

### Traceability: every confirmed bug and review finding has an owner

| hearth_today finding | Resolved by |
|---|---|
| Bug 1: native path drops response_format/stop/tool_choice; no stream usage | 1.1 |
| Bug 2: mixed tool batch, "unknown tool" | 1.2 (fix), 3.8 (structural) |
| Bug 3: no total tool-result cap; `max_chars` overrides; silent oldest-message drop | 1.3, 1.11 |
| Bug 4: fetched text unmarked; live `allow_localhost: true` | 1.5, 1.6, 3.12 |
| Bug 5: "stopped after N tool rounds" with no answer | 1.4, 3.8 |
| Bug 6: PDF URL returns raw bytes | 1.16 (stopgap), 3.4 |
| Bug 7: RAG without nomic prefixes | 1.7 |
| Bug 8: `_compact` ignores tool-call args; read_file cuts mid-line, skips text | 1.15, 1.14, 2.15 (tests) |
| Bug 9: images force thinking off | 1.8 |
| Bug 10: presence_penalty with tools (fixed in 8cc92a4) | M0.4 regression test |
| Three separate tool loops | 2.1, 3.8 |
| Thinking off by default everywhere | 1.9, 2.14 |
| No system prompt in normal chat | 1.10 |
| Window history 48K chars, only final text kept | 1.11, 3.1, 4.5 |
| fast_chat = primary (by design; differ by thinking) | 2.14 (policy), 4.14 (warmth/power) |
| Coding: no project instructions / git-OS-date context | 1.12 |
| Coding: no compaction by summary | 2.2 |
| Coding: no todo/plan, no plan mode | 2.3, 2.10 |
| Coding: no sub-agents | 2.9 |
| Coding: no multi-edit, no read-before-edit/staleness | 2.4 |
| Coding: no undo/checkpoints, no session save/resume | 2.6 |
| Coding: no hooks | 2.13 |
| Coding: no MCP client | 5.1, 5.8 |
| Coding: no background shell | 2.12 |
| Coding: approvals per session only | 2.8, 4.9 |
| Coding: no retries on backend errors | 2.15 |
| Coding: malformed JSON → `{}` → misleading "missing path" | 1.13 |
| Coding: list_files ignores .gitignore; grep lacks context/-i/files mode | 2.7 |
| Coding: no image input | 2.16 |
| Coding: no automatic verification loop | 2.5, 2.14 |
| Coding: no tests for `_compact`, multi-round runs | 2.15 |
| Coding: unsandboxed shell (research finding) | 2.11 |
| Gateway: 6 sequential rounds | 3.8 |
| Search: first non-empty provider wins; no merge/dedupe/rerank | 3.3 |
| Search: 5 results, 400-char snippets; citations by prompt only | 3.2, 3.9 |
| Extraction: stdlib HTML, no readability, no JS | 3.4 |
| RAG: disabled; naive chunks; Python cosine; no BM25/rerank/MMR; no auto-retrieval; PDF/DOCX text only | 3.5, 3.6, 3.7, 3.11, 3.4 |
| No memory across chats | 5.2 |
| Gemini backend configured but unused | 5.6 (remove it) |
| MCP: stdio only; no approval UI; no resources/prompts; no remote/OAuth | 5.1, 4.9, 5.8 |
| STT: small model, beam 5, batch only, RMS endpointing, no partials | 4.8, 4.11 |
| TTS: whole-sentence synthesis; English only | 4.11, 5.12 |
| Vision: no downscaling; base64 rewritten to SQLite; re-sent every turn | 4.6, 4.5 |
| Vision: no camera/video; PDFs text only | 5.5, 3.4 |
| Image gen: off by default; images not persisted | 4.5, 5.10, 4.12 |
| Window: no highlighting/math/mermaid | 4.2 |
| Window: no edit/branch/regenerate-any; no search/rename/export | 4.3, 4.4 |
| Window: no projects/custom instructions; no artifacts | 4.10, 5.3 |
| Window: thinking/tool cards/images not persisted | 4.5 |
| Window: no tray/hotkey | 4.13 |
| Window: whole-message innerHTML re-render; unclosed fences jump | 4.1 |
| Window: aria-live spam; modals without focus trap; hover-only actions | 4.7, 4.13 |
| Window: /api/models polled every 5 s | 4.13 |
| Measured: MTP default depth 4 is ~1/3 slower; draft/batch changes reload | 1.17, M0.11 |
| Measured: num_batch 2048 triples prompt read | 1.17 |
| Measured: LLAMA_ARG_FIT_TARGET 512 OOM with vision buffer | M0.11 (load-test rule), 4.12 |
| Measured: history rewrites forfeit prefix reuse | 2.2 (design rule), 2.1 |
| Licences: CLI and TS SDK all rights reserved; MCP SDK and quickstarts MIT | Architecture reuse policy; 2.11, 5.1 |

## Open decisions for the user

The plan's two open decisions stand.

**Decision 1: cloud escalation. Decided 2026-12-07: no.** Hearth stays 100% local; reference runs of Claude and Gemini are made outside hearth.

**Decision 2: target hardware. Decided 2026-12-07:** the local machine (12 GB RTX 5070 Ti laptop, 32 GB RAM) is the reference.

This research adds ten more:

| # | Decision | Recommendation |
|---|---|---|
| 3 | Sandbox implementation | **Decided 2026-12-07: a Python wrapper** — bubblewrap on Linux, Seatbelt (sandbox-exec) on macOS, approvals only on Windows — applying sandbox-runtime's policy (writable folders, hidden sensitive paths, network off by default), copied with its Apache-2.0 notice. No Node dependency. |
| 4 | Quant switch | Switch only if UD-IQ4_XS (or GSQ-RCO IQ3_XXS) beats the installed Q4_K_M on the M0 suites. Plan the disk for two models during rollback. |
| 5 | Reference runs | Which Claude/Gemini products to run the suites in by hand (Claude Code with Opus 5.5 and Fable 5.2 for coding?), and how often to refresh them. |
| 6 | Licence policy for defaults | Permissive only (Apache/MIT/CC-BY), excluding Jina v5-small and FLUX.1 dev. |
| 7 | Window front end | Stay vanilla JS with incremental rendering, or move to React to use Streamdown. Recommended: vanilla. |
| 8 | Battery behaviour | Accept cold loads on battery in exchange for dGPU sleep, or stay warm. |
| 9 | Computer use | **Decided 2026-12-07: yes, in scope** (5.15), with the isolation and approvals listed there. |
| 10 | Publish results | Publish parity results with full configuration. Recommended: yes, since this is where hearth can lead the open field. |
| 11 | Engine switch criteria | Whether llama-server or Strata replaces Ollama by default once they win on the suites and pass model_check. |
| 12 | Remote access | Whether phone access over a private overlay network is wanted. |

## Conclusion

The research changes the question from "which model makes hearth as good as Claude" to "which measurements prove where it already is". Harness effects of 0-14 points, verifier-selected attempts worth 5-13 points, retrieval swaps worth 30 points on BrowseComp-Plus, and a 2× decode gain waiting in expert-caching engines all exceed anything prompt tuning can deliver. All of them are invisible without M0. The most useful new instrument is the local harness-parity run. Driving the same local Qwen4 with Claude Code and with hearth code separates hearth's engineering debt from the model gap, so effort can go where it moves scores.

Two findings deserve action before any feature work. Today's live configuration lets injected web content reach unauthenticated local services. And the real enemy of "instant" local chat is the 53 s cold load, not the model. The durable advantage is architectural: one agent core with taint tracking, sandboxing, MCP pinning and verifiable citations. Every future open model then plugs into a system that is already safer and more honest than the cloud apps, and needs only to be measured to show where it stands.
