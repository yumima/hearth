Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

## The coding agent (`hearth`, `hearth code`, `hearth -p`)
- **Long sessions**: summarised before they outgrow the model's window (`/compact` by hand); progress kept in `~/.hearth/agent/progress`.
- **Tests after its changes**: the project's tests run when it finishes (`/verify` sets the command); a failure goes back to it. **Effort** levels, and best of 2–4 tries chosen by the tests (`/effort deep`).
- **Helpers**: `explore` hands broad questions to a read-only sub-agent (more in `.hearth/agents/*.md`); **`browse`** hands pages that need clicking through to a browser helper with a browser of its own (headless Chrome or Chromium; no sign-ins, nothing of yours; internet only; anything that acts for you asked first).
- **Sandbox**: its commands run with no network and write only in the project (`/sandbox`); long ones in the background (`job`).
- **Hooks** in Claude Code's format (`~/.hearth/agent/hooks.json`), **skills** (`~/.hearth/skills`, and a trusted project's), and **MCP servers**, their tools pinned when first seen and asked about again when they change; many tools load on demand (`mcp_tool_search`).
- The terminal: rendered Markdown, a status line, multi-line input, commands of your own (`~/.hearth/commands`).

## Chat, search and knowledge
- Steps kept in the history; **numbered citations** and a sources panel; quotes checked against their sources; a **research mode**.
- Search merged and deduplicated across providers; readable pages and PDFs.
- **Your files**: hybrid retrieval with a reranker, contextual notes on chunks, projects with their own files and instructions, and auto-retrieval (only passages that clearly bear on the question).
- **Memory** across chats (remember, recall, forget; the past chats searchable), on by default, its file yours to read and edit.
- **Code interpreter**: Python in a sandbox (no network, no home), its files to download.

## The chat window
- Streaming Markdown, highlighting, versions of an answer, search, kept turns, pictures, keyboard and screen-reader use.
- **Voice**: talk it through, with barge-in; language practice.
- **Approval cards** for tools; **projects**; GPU leases so image and chat don't fight over the card.
- **Artifacts and the canvas**: a page, SVG or document the model makes opens beside the chat, sandboxed (no network); versions, editable, downloadable.
- **Camera, screen and video**: a photo; the camera or the screen shared, one frame going with each message when the view changed; a video as frames.
- Styles, pinned chats, backups and export, a power profile.
- **Remote access** (off by default): the window from your phone over Tailscale, ZeroTier or WireGuard, for devices you pair (`hearth client remote on`, `hearth client device add phone`).

## The engine
- **Scheduled tasks**: `hearth schedule add digest --at 08:30 --days mon-fri --dir ~/notes -- "…"`; run unattended, answers kept and announced.
- **API tokens per client** (`hearth token add NAME`, `hearth token require on`).
- A **llama-server** backend beside Ollama, with capability flags.
- No cloud provider is added unasked; `provider add` of a remote one says so and needs `--off-machine`.

## Safety
- **Taint tracking** per session: after a conversation has read something untrusted (a page, a search result, a tool's output), what could carry your data out is asked each time.
- Every new surface keeps hearth's rule: loopback by default, a foreign Origin or Host refused, what it writes private to its owner. See the README's Security section.

## Platforms
- Linux, macOS and Windows, tested on each. The coding agent's sandbox is bubblewrap on Linux and Seatbelt on macOS (its temp folders shared; git hooks and editor settings refused outright); Windows has approvals only, and no browser helper.
- Ollama stays at 0.40.21: 0.40.22 is still a release candidate.

## Upgrading from 0.3
- `hearth update`; `hearth rollback` goes back. Settings, chats and models stay.
- `hearth uninstall` now also removes tokens, scheduled tasks, trusted folders and MCP pins (unless `--keep-settings`).
