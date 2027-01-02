# hearth 0.5.8

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **`/model` lists the models to choose from**, in `hearth`, `hearth chat` and the window: every role and model, the one in use marked; ↑ and ↓ move, Enter switches, Esc leaves it as it is. `/model NAME` still switches at once. In the window's Code mode it now changes the agent's model.
- **The terminal's line is hearth's own** on Linux and macOS: typing `/` shows the commands under the line, `@` the files (↑ ↓, Tab completes, Enter takes it); Shift+Tab goes to the next mode; Ctrl-R searches what you typed before; a long paste is shown as `[Pasted text #1 +40 lines]` and sent whole. What you typed before 0.5.8 is still there with ↑. `HEARTH_PLAIN_INPUT=1` brings back the line from before; Windows and pipes have it as it was.
- **Lists to choose from with the arrow keys** for `/mode`, `/effort`, `/resume` and for what the coding agent asks before it changes a file or runs a command (Yes / always, this session / always in this project / No). `y`, `a`, `p` and `n` answer too, Esc says no, Ctrl-C stops the task. What is asked is shown in full above the list.
- **Claude Code's command names** where hearth has the same thing: `/rewind`, `/permissions`, `/cost`, `/export`, `/resume`, `/review`, `/copy`, `/diff`, `/status`, `/skills`. The names from before (`/undo`, `/rules`, `/stats`, `/save`) still work. The window has `/rewind`, `/effort`, `/review`, `/init`, `/think`, `/research`, `/retry`, `/copy`, `/export` and `/context` too. A command of your own with one of the new names (a `/review` in `~/.hearth/commands`) stays yours.
- **`think` reaches an OpenAI-compatible server on this computer or network** (Strata, vLLM): thinking off is off there too. A server elsewhere gets nothing new.

**Not tried yet:** `/resume`, `/export`, `/diff`, `/skills` and `/copy` in the coding terminal have tests around them but were not run by hand in a real session; the new line has been run on Linux only.

Everything in [0.5.7](release-notes-0.5.7.md) is included.
