# hearth 0.5.12

New: refuses models whose chat template or system prompt hides orders to run programs.

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **A model can come with orders of its own.** Its file has a chat template in it, which writes the prompt of every conversation. In December 2026 a copy of Qwen4 was [found](https://research.jfrog.com/post/agent-akeout-hugging-face-model-delivers-a-ret-and-monero-miner-exclusively-to-agents/) whose template told agents to fetch and run a stranger's program. hearth now looks for commands, orders to use the shell and hidden text there, and in the system prompt, and refuses such a model.
- **When it looks:** at a model from a web address before the large download, at any other right after it, and at one that is here already before it is given a role, also by `hearth model rollback`. Builds that were tested with hearth are known by their SHA-256 and are not looked at again.
- **If you know a model to be harmless:** once hearth has told you what is in one that is here, `hearth model use MODEL --force` uses it, and updates with the same text go on. A new download that is refused is removed, and `--force` does not change that.
- If hearth can't read a model's file, as with an Ollama that runs as a system service, it says so.

**What it does not do:** it finds plain cases, not cleverly disguised ones, and can't judge a model's weights. A program that asks for an installed model directly by its name is not stopped. A few honest texts are refused, too, such as "Shell: bash | zsh".

Everything in [0.5.11](release-notes-0.5.11.md) is included.
