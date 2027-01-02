# hearth

**Run open-weight AI models on your own computer, fitted to its GPU, VRAM and RAM.**
Chat, coding agent, voice, MCP tools and an OpenAI-compatible API, on Ollama. Uncensored
by default, or the standard model if you choose. Free to use, no signup. Linux, Windows,
macOS.

![hearth's setup page: it names the computer's graphics card, then lists the chat models that suit it, with their size, licence and measured speed](docs/images/setup.png)

## Install

Linux (x86-64) and macOS (Apple Silicon):

```bash
curl -fsSL https://hanlexon.github.io/hearth/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://hanlexon.github.io/hearth/install.ps1 | iex
```

For one user, without administrator rights, into one folder. An Ollama, Python or
hearth that is already there is not touched. The script fetches exactly the files
whose hashes it carries. Then the setup page opens: it says what the computer can
do, and lists the models that suit it. Options: `--no-client`, `--no-autostart`,
`--no-open`.

hearth reports nothing.

| | |
|---|---|
| `hearth update` | to the newest release; one that does not start is taken back by itself |
| `hearth update --rollback` | to the version before, with the settings and chats of then |
| `hearth update ollama` | the Ollama that runs the models, to its newest release, when a new model needs it or you want it. Each hearth comes with one it was tested with; a newer one is compared with its published SHA-256, and stays only if your chat model answers with it. `--rollback` goes back |
| `hearth model update [MODEL]` | a model, or all of them, to a newer build; one that fails hearth's checks is not kept |
| `… --check` | with any of these: only says what is newer |
| `hearth uninstall` | removes it (`--keep-models`, `--keep-settings`) |

**What it runs on.** An NVIDIA or AMD card, or Apple Silicon; without one, a small
model on the processor, slowly. Run by us on NVIDIA under Linux; the others are
**experimental** until somebody has told us how they do. See
[what is installed, and its licences](THIRD_PARTY.md).

`hearth` in a folder starts the coding agent; **Hearth** in the app menu, the chat window.

## The setup page

<http://127.0.0.1:11435/> — which models suit this computer, in order; install, use,
remove; natural voices and speech recognition. A model is downloaded, compared with
the build that was tested, loaded with as much context as stays on the GPU,
measured, and checked (JSON, tools, figures, long texts) before any program gets
it. What was in use stays in use if that fails.

## Commands

| Command | What it does |
|---|---|
| `hearth` | a coding agent for the folder you are in: it reads, and asks before it changes a file, runs a command or goes to the web. A file that runs things by itself is asked about each time, even after "always". It asks once whether you trust the folder, and starts the engine if need be. `hearth code FOLDER` for another. A long session is summarised before it outgrows the model's window (kept in `~/.hearth/agent/progress`); `/compact` does it by hand. Its commands run in a sandbox (no network, writes only in the project; `/sandbox`), long ones in the background; hooks (`~/.hearth/agent/hooks.json`, Claude Code's format) can check its steps. After its changes it runs the project's tests (`/verify` sets the command), and hands broad questions to a read-only helper (`explore`; more in `.hearth/agents/*.md`), and pages that need clicking through to a browser helper (`browse`) with a browser of its own. Skills in `~/.hearth/skills` (and a trusted project's `.hearth/skills`) are loaded when a task fits them. Typing `/` lists the commands under the line (↑ ↓, Tab, Enter), `@` the files; `/model`, `/mode`, `/effort` and `/resume` open a list to choose from with the arrow keys, as approvals do; Shift+Tab goes to the next mode. The commands have Claude Code's names where hearth has the same thing (`/rewind`, `/permissions`, `/cost`, `/export`, `/review`, …). `/help` lists the rest |
| `hearth -p "…"` | one task and its answer, for scripts: in a folder you trust, it edits without asking — not files that run things by themselves (git config and hooks, `.envrc`, editor, CI and test settings) — and runs no commands and uses no web. `--yolo` does all of it unasked |
| `hearth chat` | chat in the terminal, without files (`/chat` and `/code` go from one to the other); the same line, menus and command names as the coding agent's (`/model` lists the models) |
| `hearth client` | the chat window, with the engine started. `client install` builds it and adds **Hearth** to the app menu, `client uninstall` takes it out; `client --help` has its own commands |
| `hearth setup` | install the model that suits this computer, and natural voices |
| `hearth model` · `model suggest` | what is here and what it is used for (`--json` for scripts) · what suits this computer |
| `hearth model install M` · `use M` · `remove M` | download, check and use a model · use another that is here (`--for ROLE`, `--provider P`) · delete it completely. `M` may be [an address](#a-model-from-a-url) |
| `hearth model update` · `rollback` | a newer build of a model · the models used before the last change |
| `hearth voice list` · `install V` · `remove V` | voices for reading aloud: `kokoro` (the natural ones) or a Piper voice |
| `hearth provider add NAME URL` · `list` · `remove` | another server that speaks OpenAI's API, on your network (its key: `--api-key-env VARIABLE`) |
| `hearth start` · `stop` · `restart` · `status` · `logs` | the engine (the service, where one is installed) |
| `hearth autostart on\|off` | start it at login |
| `hearth schedule add NAME --at 08:30 [--days mon-fri] \| --every 6h --dir D -- "…"` | a task the engine runs for you at a time, unattended, in plan mode (`--mode edits` in a folder you trust); `list` · `run` · `log` · `on`/`off` · `remove`. Answers are kept in `~/.hearth/schedules` and announced on the desktop |
| `hearth token add NAME` · `list` · `remove` · `require on\|off` | an API key per client (only its hash kept); with `require on`, a request without one is refused |
| `hearth client remote on\|off` · `client device add NAME` | the window from your phone or laptop over Tailscale, ZeroTier or WireGuard (off by default); a device pairs with a one-time code |
| `hearth serve` | the engine in the foreground: what a service runs |
| `hearth search "…"` | the engine's web search, without a model |
| `hearth update` · `uninstall` | see above |
| `hearth help COMMAND` | everything a command takes |

## A model from a URL

```bash
hearth model install https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF
hearth model use     Muse-Glimmer-1.5-30B-Uncensored-GGUF   # its short name, as `list` shows it; back to it later
hearth model remove  Muse-Glimmer-1.5-30B-Uncensored-GGUF   # not while it is used
```

A Hugging Face repository with GGUF files, or one of any git host that keeps them in
Git LFS (`https://github.com/OWNER/NAME`; this needs `git`). Public ones: no account or
token is used. hearth takes the largest file, up to Q4_K_M, that fits this computer; add
`:Q5_K_M` for another, or give the file's own address. It is fetched at one commit,
compared with its published SHA-256, given to Ollama, checked like any other model, and
then used. `--download-only` stops before the check. An image reader (mmproj) comes with
it where there is room; `--vision` insists on it (as a model of its own, `…-vision`). `use` and `remove` take the address, too.

A model whose chat template or system prompt has a command, a program or hidden text in it
is refused by `hearth model install`, by address or from ollama.com: such text can make an agent run a
stranger's program. The template of one from an address is looked at before the download.
One that is here already is looked at before `hearth model use` gives it a role; once you were
told what is in it and know it to be harmless, `--force` uses it, and updates with the same text
go on. This finds plain cases; it does not judge the weights. Where Ollama runs as a system
service whose files hearth can't read, only what Ollama tells of a model it got itself is looked
at, and hearth says so.

Whether Ollama can run a model's architecture shows when it is loaded: if it can't, what
was in use stays.

Not supported: models split into parts (`-00001-of-00002.gguf`), repositories with only
safetensors, and gated or private ones.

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
spare: from 8 GB of GPU memory with 32 GB of RAM. Each request to Ollama or llama-server gets Qwen's
recommended sampling for thinking or not (a request's own values win) and the
model's fixed options (`catalog.json`: `sampling`, `options`): one drafted word ahead
and a 2048-token batch, which read a 21K-token prompt 3.2 times as fast with the
experts in system memory. On a 12 GB RTX 5070 Ti laptop with 32 GB: 42 tokens a
second at 64K of context, where the 2-bit 27B managed 22 at 24K.

hearth also keeps the experts used most in the GPU's memory,
instead of a fixed set of layers: 67-84 tokens a second on the same laptop, with
no more GPU memory or RAM. It is one setting for every model Ollama loads and
slows some down, so it is on only while every chat model in use is marked in the
catalog as gaining (`expert_cache`; Qwen4-35B-A3B is, its uncensored build is not: it is faster too,
but failed two more tasks of the tools suite). After a switch to a model
that wants it otherwise, hearth starts its Ollama again by itself, once no reply or
download is under way; a message sent meanwhile waits. On Linux, with the memory to
spare, it also reads the experts into the file cache as Ollama starts, so the first
reply after a reboot is not slow (74 tokens a second instead of 18).
`HEARTH_MOE_CACHE=0` in the engine's environment turns all of this off, and a
`LLAMA_ARG_MOE_CACHE_FIT` or `LLAMA_ARG_LOAD_MODE` set there is kept.

## Security

Single-user, single-host, **loopback-bound by default**. A Host-header guard and
no CORS mitigate DNS-rebinding, and a request sent by another web page is refused
(a browser names its origin; only hearth's own is accepted). Off-loopback needs
`--unsafe-bind`, which forces a key (in `HEARTH_API_KEY`: on the command line, other
accounts could see it). On a computer shared by several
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

**Remote access is off, and stays on the overlay.** `hearth client remote on`
adds this computer's Tailscale, ZeroTier, WireGuard, Nebula or NetBird
addresses to the window's, never the LAN's or 0.0.0.0, and answers only requests
from those networks. A device gets in by pairing (`hearth client device add
phone`: a one-time code, good for 15 minutes) and keeps a token in an HttpOnly,
SameSite=Strict cookie; `device remove` ends it. A device chats, talks and reads
its chats; the coding agent, MCP servers, providers, tool rules, settings,
export and shutdown stay at the computer, and its "always" to a tool counts once.
A WireGuard tunnel to a company or a VPN provider counts as an overlay too: turn
remote access on only where the overlay's other members are yours.

**The browser helper has nothing of yours.** `browse` runs Chrome or Chromium
headless, in a profile made for the task and deleted after it: no sign-ins,
cookies, files or memory. Every request it makes is checked, and one to this
computer or the local network (by name, or by the address the name has) is
refused, as are other schemes and downloads. A click or Enter that would act for
you (sending a form, buying, posting, deleting) is asked each time; it types no
passwords; what it reads is untrusted (3.12), as web pages are. Scheduled tasks
and `hearth -p` have no browser.

## Develop

This repository is all of it: `packages/hearth` (the engine and the command) and
`packages/client` (the [chat window](packages/client/README.md)). Two programs,
installed together, that speak over HTTP. [finterm](https://github.com/hanlexon/finterm) is one of hearth's
users; hearth knows nothing of finance. To help: [CONTRIBUTING.md](CONTRIBUTING.md).

With [uv](https://docs.astral.sh/uv):

```bash
make build     # the engine in .venv, the window in .venv-client
make test      # both, as CI runs them
hearth client install    # the window from this tree, in the app menu
make start     # the gateway; Ollama from vendor/ollama, or on PATH
HEARTH_E2E=1 .venv/bin/python -m pytest tests/test_install.py   # the install scripts, with real environments
python3 tools/release.py OUT                                    # a release's files
python3 tools/release_notes.py VERSION                          # its notes, from docs/release-notes-VERSION.md
```

Dependencies are locked with hashes (`uv.lock`); `make lock` after changing one.
The version goes up only when hearth itself changes. A change of the website or of release
notes needs none: start the `site` workflow (`gh workflow run site.yml`).
An installed hearth and a checkout do not replace each other: the installer steps
aside for a hearth it did not make.

The consumer contract (what finterm and the window rely on) is versioned:
`GET /admin/version` says `contract`. Its major number rises when a consumer has
to change; additions raise the minor one.

License: Apache-2.0.
