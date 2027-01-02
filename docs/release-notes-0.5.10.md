# hearth 0.5.10

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **Qwen4-35B-A3B answers faster where it does not fit in the GPU's memory**: 67-84 tokens a second instead of 43-48 on a 12 GB RTX 5070 Ti laptop, with the same GPU memory and RAM. The experts used most are kept in the GPU's memory, instead of a fixed set of layers. **It needs Ollama 0.40.24 or newer, and hearth comes with 0.40.21: run `hearth update ollama` to get it.** On a GTX 10 card stay with 0.40.21: Ollama 0.40.23 to 0.40.25 crash some models there.
- **Only for the model that is known to gain.** It is one setting for all that Ollama loads, and it made Nemotron Cascade 3 four to five times slower, so it is on while every chat model in use is Qwen4-35B-A3B. The uncensored Qwen4 gained unevenly and is left as it was. After a switch of models hearth starts its Ollama again by itself, once no reply or download is under way; a message sent meanwhile waits.
- **The first reply is not slow** (Linux, with the memory to spare): the model is read into memory as Ollama starts. After a reboot the first reply ran at 74 tokens a second instead of 18. A message sent in those seconds waits for it, 20 at most.
- `HEARTH_MOE_CACHE=0` in the engine's environment turns all of this off.

**Not tried yet:** the speed was measured on one computer, on Linux. On Windows, macOS and other GPUs only the tests were run. A program that talks to hearth's Ollama directly, not through hearth, is not seen: its reply can be cut off when a switch of models starts Ollama again.

Everything in [0.5.9](release-notes-0.5.9.md) is included.
