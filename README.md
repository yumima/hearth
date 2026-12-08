# hearth

**Local AI engine.** Open-weight models (e.g. Qwen) on Ollama, fitted to local
hardware (GPU, VRAM, RAM), with an OpenAI-compatible API for chat, coding, voice,
agents and MCP tools. Free to use, no signup. Linux, Windows, macOS. `hearth` in a
folder starts the coding agent; **Hearth** in the app menu, the chat window.

This repository is all of it: `packages/hearth` (the engine and the command) and
`packages/client` (the [chat window](packages/client/README.md)). Two programs,
installed together, that speak over HTTP. [finterm](https://github.com/yumima/finterm) is one of hearth's
users; hearth knows nothing of finance.

## Today's commits (2026-12-07)

Latest first.

- [`dc095c6`](https://github.com/yumima/hearth/commit/dc095c6) agent: effort levels and best of N by the tests; retries and hints (2.14, 2.15)
- [`c68c8b7`](https://github.com/yumima/hearth/commit/c68c8b7) agent: summaries, test runs, helpers, sandbox, background jobs, hooks (2.2-2.13)
- [`ebe1655`](https://github.com/yumima/hearth/commit/ebe1655) site: one header row: the projects, hearth's name, its links
- [`074dfd7`](https://github.com/yumima/hearth/commit/074dfd7) site: the stylesheet's hash in its link, put in at the build
- [`7b97e3e`](https://github.com/yumima/hearth/commit/7b97e3e) site: finterm's title row, heading and width
- [`686aa78`](https://github.com/yumima/hearth/commit/686aa78) site: the projects bar as on finterm's and velorbit's pages
- [`540e26a`](https://github.com/yumima/hearth/commit/540e26a) site: each project in the bar in its own page's colour
- [`ddfabf3`](https://github.com/yumima/hearth/commit/ddfabf3) site: velorbit in the projects bar, as on the other pages
- [`ee3b7e9`](https://github.com/yumima/hearth/commit/ee3b7e9) site: Code mode in the window, the agent's 0.3.0 features, disk as measured
- [`318b177`](https://github.com/yumima/hearth/commit/318b177) window: Code mode, on the agent core; Think levels
- [`862cf6b`](https://github.com/yumima/hearth/commit/862cf6b) **ci:** the repository's own git config, paths as the model writes them, Windows
- [`30bd489`](https://github.com/yumima/hearth/commit/30bd489) release prep: the window says local, evals tidy up after themselves, R.1 suites
- [`c104e46`](https://github.com/yumima/hearth/commit/c104e46) agent: permission rules, modes and plan mode (2.8, 2.10); harness parity measured (M0.8)
- [`e97106d`](https://github.com/yumima/hearth/commit/e97106d) agent: checkpoints and /undo, --resume, JSON output, pictures (2.6, 2.16)
- [`8c19604`](https://github.com/yumima/hearth/commit/8c19604) agent: tasks, multi_edit with read-before-edit, ripgrep search (2.3, 2.4, 2.7)
- [`e9f0770`](https://github.com/yumima/hearth/commit/e9f0770) agent core: coding sessions in the engine, /agent/v1, hearth code its first client (2.1)
- [`d11b672`](https://github.com/yumima/hearth/commit/d11b672) evals: M0, the suites and the gate; MTP off (1.17)
- [`79415e6`](https://github.com/yumima/hearth/commit/79415e6) **ci:** on demand, not on every push
- [`56e4010`](https://github.com/yumima/hearth/commit/56e4010) status and rollback: what changed, and the way back
- [`f04b5ee`](https://github.com/yumima/hearth/commit/f04b5ee) agent: project instructions, git state, repaired arguments, whole lines
- [`7283d49`](https://github.com/yumima/hearth/commit/7283d49) chat: thinking that thinks, a system prompt, and history sized in tokens
- [`e5f8374`](https://github.com/yumima/hearth/commit/e5f8374) rag: the embedding model gets the task prefixes it was trained with
- [`6761342`](https://github.com/yumima/hearth/commit/6761342) engine: an answer's tool results share one budget, and the last round answers
- [`60386c0`](https://github.com/yumima/hearth/commit/60386c0) window: one set of web tools, not two
- [`5bb2665`](https://github.com/yumima/hearth/commit/5bb2665) engine: structured output, stop and tool_choice on every request
- [`cd0de35`](https://github.com/yumima/hearth/commit/cd0de35) tools: what comes from outside reaches the model marked as data
- [`7f6f79b`](https://github.com/yumima/hearth/commit/7f6f79b) engine: its files are its owner's; the API key stays out of ps
- [`f4abc88`](https://github.com/yumima/hearth/commit/f4abc88) window: the model's file tools see a folder, not the whole home
- [`2cca424`](https://github.com/yumima/hearth/commit/2cca424) cli: the help test knows a command can have a hyphen
- [`75800dd`](https://github.com/yumima/hearth/commit/75800dd) comfyui: refuse a request for a name that isn't this machine's
- [`4fd4cad`](https://github.com/yumima/hearth/commit/4fd4cad) web fetch: connect to the address that was checked
- [`40ed4a8`](https://github.com/yumima/hearth/commit/40ed4a8) code: one task without asking does only what needs no asking
- [`f55d0f8`](https://github.com/yumima/hearth/commit/f55d0f8) window: a reply can't put markup in the page
- [`bda7a71`](https://github.com/yumima/hearth/commit/bda7a71) **docs:** the design for parity with Claude and Gemini, and the plan to get there
- [`8cc92a4`](https://github.com/yumima/hearth/commit/8cc92a4) chat: no presence penalty on a request with tools

[See all commits →](https://github.com/yumima/hearth/commits/main)

## Install

Linux (x86-64) and macOS (Apple Silicon):

```bash
curl -fsSL https://yumima.github.io/hearth/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://yumima.github.io/hearth/install.ps1 | iex
```

For one user, without administrator rights, into one folder. An Ollama, Python or
hearth that is already there is not touched. The script fetches exactly the files
whose hashes it carries. Then the setup page opens: it says what the computer can
do, and lists the models that suit it. Options: `--no-client`, `--no-autostart`,
`--no-open`.

| | |
|---|---|
| `hearth update` | to the newest release; one that does not start is taken back by itself |
| `hearth update --rollback` | to the version before, with the settings and chats of then |
| `hearth uninstall` | removes it (`--keep-models`, `--keep-settings`) |

**What it runs on.** An NVIDIA or AMD card, or Apple Silicon; without one, a small
model on the processor, slowly. Run by us on NVIDIA under Linux; the others are
**experimental** until somebody has told us how they do. See
[what is installed, and its licences](THIRD_PARTY.md).

## The setup page

<http://127.0.0.1:11435/> — which models suit this computer, in order; install, use,
remove; natural voices and speech recognition. A model is downloaded, compared with
the build that was tested, loaded with as much context as stays on the GPU,
measured, and checked (JSON, tools, figures, long texts) before any program gets
it. What was in use stays in use if that fails.

## Commands

| Command | What it does |
|---|---|
| `hearth` | a coding agent for the folder you are in: it reads, and asks before it changes a file, runs a command or goes to the web. A file that runs things by itself is asked about each time, even after "always". It asks once whether you trust the folder, and starts the engine if need be. `hearth code FOLDER` for another. A long session is summarised before it outgrows the model's window (kept in `~/.hearth/agent/progress`); `/compact` does it by hand. Its commands run in a sandbox (no network, writes only in the project; `/sandbox`), long ones in the background; hooks (`~/.hearth/agent/hooks.json`, Claude Code's format) can check its steps. After its changes it runs the project's tests (`/verify` sets the command), and hands broad questions to a read-only helper (`explore`; more in `.hearth/agents/*.md`). `/help` lists the rest |
| `hearth -p "…"` | one task and its answer, for scripts: in a folder you trust, it edits without asking — not files that run things by themselves (git config and hooks, `.envrc`, editor, CI and test settings) — and runs no commands and uses no web. `--yolo` does all of it unasked |
| `hearth chat` | chat in the terminal, without files (`/chat` and `/code` go from one to the other) |
| `hearth client` | the chat window, with the engine started. `client install` builds it and adds **Hearth** to the app menu, `client uninstall` takes it out; `client --help` has its own commands |
| `hearth setup` | install the model that suits this computer, and natural voices |
| `hearth model list` · `suggest` | what is here and what it is used for · what suits this computer |
| `hearth model install M` · `use M` · `remove M` | download, check and use a model · use another (`--for ROLE`, `--provider P`) · delete its files |
| `hearth voice list` · `install V` · `remove V` | voices for reading aloud: `kokoro` (the natural ones) or a Piper voice |
| `hearth provider list` · `add` · `remove` | a cloud, or another server that speaks OpenAI's API |
| `hearth start` · `stop` · `restart` · `status` · `logs` | the engine (the service, where one is installed) |
| `hearth autostart on\|off` | start it at login |
| `hearth serve` | the engine in the foreground: what a service runs |
| `hearth search "…"` | the engine's web search, without a model |
| `hearth update` · `uninstall` | see above |

## API

OpenAI-compatible (point any `openai` client here):

| Endpoint | Notes |
|---|---|
| `POST /v1/chat/completions` | streaming SSE + tool calling; optional `think: bool` (hearth extension) toggles a reasoning model's chain-of-thought via the native API; `web_search: true` (also an extension) adds the engine's web tools |
| `POST /v1/embeddings` | text → vector |
| `GET /v1/models` | concrete models **+** role aliases |

Admin (off `/v1` so OpenAI clients never see it):

| Endpoint | Notes |
|---|---|
| `GET /admin/health` `GET /admin/ready` | liveness / readiness |
| `GET /admin/hardware` | GPU type, VRAM, RAM, best inference target |
| `GET /admin/backends` | installed backends + capability flags |
| `GET /admin/roles` · `PUT /admin/roles/{role}` | view / hot-rebind a role |
| `GET /admin/setup` · `POST /admin/jobs` · `POST /admin/jobs/{id}/stop` | the setup page's: the plan, what is installed; install a model or voices |
| `DELETE /admin/models/{id}` | remove a model no role uses |
| `POST /admin/shutdown` | end the gateway in order |

### Role registry

`model: "primary_chat"` → role registry → concrete `(model_id, backend)`. A
literal id (`qwen3.8:27b`) routes straight through, using the context of any
role bound to it. Config at `~/.hearth/config.yaml` (written on first
run); choose another with `hearth model use <model> --for <role> --context <tokens>` (persisted +
hot-applied). Omitting `--context` matches other roles on that model, or else
clears the role's context.

`hearth setup` and the setup page bind the chat roles to one model, so a hop from
one role to another does not swap models, and `embedding` to `nomic-embed-text` —
which they never change again: what other programs have embedded depends on it.

**Model fit.** The governing rule is to fit the model entirely in the GPU's memory.
One that spills runs its overflow layers on the processor and leaves the GPU
waiting: the full 27B managed 3 tokens a second on a 12 GB card, its 2-bit build
27. What is offered, with measured sizes, is in
[`catalog.json`](packages/hearth/src/hearth/catalog.json).

A mixture-of-experts model is the exception: Qwen4-35B-A3B uses 3B of its 35B
parameters for each word, so the experts the GPU has no room for can live in
system memory while the rest, and the context, stay on the GPU. Ollama places
them so by itself, and reads the model's 13 GB n-gram embedding table from disk
as it needs it. Such a model is offered ("split") where the GPU holds its dense
part and context and the system memory the experts left over, with room to
spare: from 8 GB of GPU memory with 32 GB of RAM. Each request gets Qwen's
recommended sampling for thinking or not (a request's own values win) and the
model's fixed options (`catalog.json`: `sampling`, `options`): one drafted word ahead
and a 2048-token batch, which read a 21K-token prompt 3.2 times as fast with the
experts in system memory. On a 12 GB RTX 5070 Ti laptop with 32 GB: 42 tokens a
second at 64K of context, where the 2-bit 27B managed 22 at 24K.

## Security

Single-user, single-host, **loopback-bound by default**. A Host-header guard and
no CORS mitigate DNS-rebinding, and a request sent by another web page is refused
(a browser names its origin; only hearth's own is accepted). Off-loopback needs
`--unsafe-bind`, which forces a key (`HEARTH_API_KEY`, or `--api-key`, which other
accounts can see in the process list). On a computer shared by several
accounts, any of them can reach the loopback port. What the engine writes (config, logs,
the folders you trust, the window's chats) only its owner can read.

**Other local services.** A web page can reach a loopback port by renaming
itself to 127.0.0.1 (DNS rebinding). hearth and its window refuse a foreign Host;
a ComfyUI that hearth starts for images is given a node that does the same, and
is asked with a foreign Host to see that it refuses. A ComfyUI run as a service of
its own is guarded by adding what `hearth comfyui-guard` prints to its command
line; `hearth logs` says when one answers a foreign Host. The model's web fetch
reaches public addresses only, connecting to the address it checked.

**Web search is only for requests that ask.** The engine adds `web_search` and
`web_fetch` when the request says `"web_search": true`, never on its own: a chat
holding private data plus tools that reach the internet is a way for a hostile
page to get that data out. `hearth chat` and the chat window ask, unless
`search.chat: false` is in config.yaml; `hearth code` carries the same tools
itself; `search.enabled: false` turns all of it off.

## Develop

With [uv](https://docs.astral.sh/uv):

```bash
make build     # the engine in .venv, the window in .venv-client
make test      # both, as CI runs them
hearth client install    # the window from this tree, in the app menu
make start     # the gateway; Ollama from vendor/ollama, or on PATH
HEARTH_E2E=1 .venv/bin/python -m pytest tests/test_install.py   # the install scripts, with real environments
python3 tools/release.py OUT                                    # a release's files
```

Dependencies are locked with hashes (`uv.lock`); `make lock` after changing one.
An installed hearth and a checkout do not replace each other: the installer steps
aside for a hearth it did not make.

The consumer contract (what finterm and the window rely on) is versioned:
`GET /admin/version` says `contract`. Its major number rises when a consumer has
to change; additions raise the minor one.

License: Apache-2.0.
