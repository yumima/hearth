# hearth 0.5.0

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

- **An uncensored model, and a choice.** The setup page now asks first which kind of model you want. **Answers everything** is an uncensored Qwen4 35B-A3B that does not refuse. **Standard** is Qwen4 as Qwen trained it, which declines some requests. Then it offers the best model of that kind for your computer. Where the uncensored one fits (a GPU with 8 GB or more and about 32 GB of memory), it is the recommendation. Where it doesn't fit, the page says so and offers the standard model that does. On the command line: `hearth setup` (or `hearth setup --standard`).
- **The uncensored model:** [hletrd/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/hletrd/Qwen4-35B-A3B-Uncensored-GGUF) (Apache-2.0), which is Qwen/Qwen4-35B-A3B with its refusal direction removed. hearth downloads the files from there (Q4_K_M, about 36 GB, with its vision part), pinned to a commit and checked by hash. Your own Ollama then builds the model with Qwen4's chat format, so tools, thinking and images work as they do with the standard model. Nothing is re-hosted, and no account is needed.
- **How it compares** (this laptop: RTX 5070 Ti Laptop 12 GB, 32 GB RAM). Every quality suite is at or above its baseline: tools, citations, vision, memory, retrieval, injection canaries and the engine contract. Coding went from 90% to 100%. Generation is about 14% slower than the standard Qwen4 (about 32 against 38 tokens a second, measured back to back). Reading a prompt is as fast.
- **Already using hearth?** Nothing changes until you choose: your model stays as it is. To switch, open the setup page or run `hearth model install qwen4-uncensored:35b-a3b`. `hearth model rollback` goes back.
- Tests no longer put up a real "engine didn't start" notification on the desktop of whoever runs them.

Everything in [0.4.2](release-notes-0.4.2.md) is included.
