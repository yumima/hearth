# hearth 0.5.11

New: comes with Ollama 0.40.26, which makes Qwen4-35B-A3B faster.

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **hearth now comes with Ollama 0.40.26**, so the faster Qwen4-35B-A3B of [0.5.10](release-notes-0.5.10.md) needs no `hearth update ollama` first: 67-84 tokens a second instead of 43-48 on a 12 GB RTX 5070 Ti laptop. `hearth update` downloads it (1.8 GB on Linux and Windows, 1.1 or 0.3 GB more with an AMD card, 0.2 GB on a Mac).
- **GTX 10 cards**: Ollama 0.40.23 to 0.40.25 crashed some models there. 0.40.26 has llama.cpp's fix.
- **The uncensored Qwen4 stays as it was.** The same setting makes it about half as fast again, but it then failed two more of the fourteen tasks in the tools suite. The setting does not make a model worse in general: over 807 tokens of text, both Qwen4 builds predicted the next one as well with it as without. It does change the rounding, and on those two tasks this model was close to the wrong answer already. It stays off there for now.
- `HEARTH_MOE_CACHE=0` in the engine's environment turns the faster setting off.

**Not tried yet:** hearth has not been run with 0.40.26 on a GTX 10 or AMD card, and the speed was measured on one computer, on Linux. The refusals suite was not run again with the new Ollama.

Everything in [0.5.10](release-notes-0.5.10.md) is included.
