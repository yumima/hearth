# hearth client

**Hearth's chat window — MCP-native, for the local hearth engine.**

Hearth is a clickable chat app for the **local [hearth](https://github.com/hanlexon/hearth)
engine** on loopback (or another OpenAI-compatible server you run yourself). It
hosts **MCP servers** so the model can use *your* tools — files, search,
databases, your own services — with **you** deciding which tools. Nothing is
sent to a cloud model: the network is used only for web search and fetch, and
for downloads.

> **Status:** a working desktop chat window that **hosts MCP servers** (the
> model uses *your* tools, deny-by-default), with a hearth-style management
> CLI, and **Code mode**: hearth's coding agent on a folder, with approvals,
> modes, plan mode and `/undo` (below).

## Why (vs. ChatGPT / Claude desktop)
- **Local, and yours.** The model runs on this machine: no training on your
  chats, no quotas, no per-token cost, works offline.
- **Your tools, via MCP.** The tools the model can use are *yours* to configure —
  not a vendor's curated connector list.
- **Private by default.** No keys, no egress beyond web search and fetch; remote
  MCP servers are explicit, labeled opt-ins.
- **Profiles** *(roadmap)* — one click swaps the whole stack: backend + model +
  MCP servers + system prompt.

## Quick start
It is part of [hearth](https://github.com/hanlexon/hearth) and comes with its
installer: https://hanlexon.github.io/hearth/. From a source checkout of it:

```bash
hearth client install       # builds it and adds it to the app menu
hearth client               # opens the desktop chat window
hearth client serve                # headless — open http://127.0.0.1:8765 in a browser
```
Without `[gui]`/pywebview, `hearth client` falls back to a Chromium/Edge `--app` window,
then your default browser.

## Commands
| Command | What it does |
|---|---|
| `hearth client` | open the desktop chat window (starts the client's local server) |
| `hearth client setup` | first-run wizard — find a backend, pick a model, seed MCP examples |
| `hearth client status` | backend reachability, model, MCP servers + tool counts |
| `hearth client doctor` | diagnose the environment (backend, MCP runtimes, window) |
| `hearth client models` | list models from the active backend |
| `hearth client config [show\|path\|edit]` | show / locate / edit the config file |
| `hearth client mcp list\|tools\|enable <n>\|disable <n>` | manage MCP servers |
| `hearth client provider list\|use <n>` | manage backends |
| `hearth client serve` | run the local server in the foreground (headless / dev) |
| `hearth client stop` / `restart` | stop / restart the local server |
| `hearth client logs [-f]` | show (or follow) the local server log |
| `hearth client install` / `uninstall` | add / remove the clickable desktop launcher |

## Code mode
`/code <folder>` in the window works on that folder with hearth's coding agent:
the same agent as `hearth` in a terminal (the engine's `/agent/v1`), with the
same sessions, rules and checkpoints. It asks before it edits, runs a command or
fetches a page, showing the diff; answer **Yes**, **Always** (this session),
**Always in this project**, or **No**. The bar above the input picks the mode
(Ask first · Accept edits · Plan only · Don't ask) and has **Undo**, which puts
the files and the conversation back as they were before the last request. Also
`/mode`, `/plan`, `/model`, `/effort`, `/rewind` (or `/undo`), `/review`, `/init`,
`/resume <folder>` and `/chat` (back to chat): the terminal's names. The
window's server adds the agent's token; the page never has it.

**Think** steps through low, medium and high reasoning, then off.

## Architecture
Hearth runs a tiny **local server** (FastAPI) that serves the chat UI and proxies
chat/models to the configured backend under `/api/*`. The UI is **same-origin**
with it, so streaming `fetch` works with no CORS; it talks to the backend
**server-to-server** (so a loopback-only engine like hearth, with no CORS, works
fine). That proxy is exactly where the **MCP host + tool-call loop** land (M2).

```
window (pywebview)  →  its server (FastAPI)  →  backend (hearth / OpenAI / …)
   UI at  /               /api/chat  /api/models      /v1/chat/completions
                          + MCP host + agent loop ───→ MCP servers (your tools)
```

## Tools (MCP)
Hearth is an **MCP host**: the enabled servers' tools are offered to the model,
and the client runs the **tool-calling loop** for you — executing calls, feeding
results back, looping until the model answers. Tool activity streams live into
the chat.

Execution is **deny-by-default**: a tool runs only if its name matches one of
its server's `auto_approve` globs — anything else is refused, so an autonomous
model can't touch files / shells / networks you didn't allow.

```bash
hearth client setup                  # seeds safe, *disabled* example servers (needs npx)
hearth client mcp list               # see configured servers
hearth client mcp enable filesystem  # turn one on
hearth client mcp tools              # what tools are now available
hearth client                 # (re)open the window to pick up the change
```

Add your own with `hearth client config edit`:
```yaml
mcp_servers:
  filesystem:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "~/projects"]
    enabled: true
    auto_approve: ["read_*", "list_*"]   # reads auto-run; writes are refused
    call_timeout: 600                    # seconds one tool call may take (default 600)
```
Any standard MCP **stdio** server works — `npx @modelcontextprotocol/server-*`,
`uvx mcp-server-*`, or one of your own.

**Manage it from the chat window** — no terminal needed. Type **`/`** for a
command palette that filters as you type; pick a command and it completes the
**argument too** — `/enable ` lists your servers (with on/off state), `/provider `
your backends, `/model ` the available models — so there's nothing to memorize.
↑/↓ to move, Enter/Tab to run, Esc to dismiss. Commands: `/tools`, `/servers`,
`/enable` / `/disable` (applied **live**, no restart), `/provider`, `/model`
(opens on the model in use, marked ✓), `/think`, `/research`, `/retry`, `/copy`,
`/export`, `/context`, `/status`, `/clear`, `/help` — the same names as in the
terminal.

## Voice
Press the waveform button (shown when the composer is empty) to talk. Hearth
answers when you pause, speaks sentence by sentence as the reply streams, and
stops the moment you start talking or tap the orb. **Hold to talk** (Space, or
press-and-hold the orb) suits noisy rooms or long pauses; **M** mutes, **Esc**
ends. The pause length and voice interruption are in Settings → Voice.
Spoken answers are kept short and plain. If speech, transcription or the
microphone fails, a note stays under the orb and the chat says why once.

Under the hood: one mic stream feeds an AudioWorklet, so speech that cuts in
keeps its first syllables (pre-roll), and it is sent to whisper as 16 kHz WAV.
Replies are synthesized ahead of playback and scheduled gaplessly on WebAudio;
hearth keeps a warm Piper process per voice (~50 ms per sentence instead of
~350 ms).

## Learn (language tutor)
**Learn** in the sidebar opens a language home: level, streak, goal, and what's
due. Lessons are spoken (or typed), and the tutor remembers you between them:

- **Guided lesson**: warm-up recall of due items, one new skill, practice,
  recap. **Free conversation** and **Role-play** (café, doctor, job
  interview, … or your own scenario) are the other modes.
- Target-language phrases are highlighted and read by a native voice, with
  English in an English voice. Click any phrase to hear it again, which also
  saves it to your words.
- Ending a lesson extracts new words, corrections and a summary into a
  **spaced-repetition** store (Leitner boxes). Each mistake becomes a review
  card, and repeating it makes the card due again sooner.
- **Review** quizzes you out loud: say the answer, and whisper checks it.
  **Pronunciation** compares what you said to the target phrase word by word.

## Config
`~/.config/hearth-client/config.yaml` (optional — absent ⇒ local hearth defaults):
```yaml
host: 127.0.0.1
port: 8765
provider: hearth
model: primary_chat
web_search: true      # let hearth search the web in chats; false keeps them off it
providers:
  hearth: { type: openai, base_url: http://127.0.0.1:11435/v1 }
```
If the file can't be read (a YAML mistake), the window says so in a banner,
runs on the defaults, and saves nothing until it is fixed — your file is never
written over. Changes made from the command line while the window runs are kept.

## Security
It binds **loopback only** and runs a **localhost guard** — a Host-header
allowlist plus cross-origin refusal — so a malicious web page in your browser
can't reach the server (DNS-rebinding / CSRF). That matters because the server
executes MCP tools and mutates config. Tool execution is **deny-by-default**;
note that `auto_approve` matches the **tool name the server reports**, so prefer
specific names over broad globs and use `*` only for servers you fully trust.
The config file (which may hold provider API keys) is written `0600`.

## Roadmap
- **M0 — scaffold + chat-to-hearth** ✅
- **M2 — MCP host + agent loop** ✅ — stdio servers, tool aggregation, the tool-calling loop, deny-by-default execution, live tool activity, a hearth-style management CLI (`setup` / `status` / `doctor` / `mcp` / `provider` / …).
- **M1 — multi-vendor backends** — Anthropic / Gemini adapters + key storage (any *OpenAI-compatible* backend already works via config).
- **M3 — profiles + settings UI** — profile switcher (backend + model + servers + prompt), server catalog, **interactive** tool approval.
- **M4 — connectors + packs** — credentialed servers (search / github / …), remote (SSE/HTTP) servers, domain packs.
- **M5 — distribution** — standalone bundles + GitHub releases.

## Develop
```bash
pip install -e ".[dev]"
pytest -q
```

## License
[Apache-2.0](LICENSE).
