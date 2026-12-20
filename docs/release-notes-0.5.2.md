# hearth 0.5.2

Install: see https://yumima.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

- **Nemotron Cascade 3 30B-A3B can be chosen.** NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (OpenMDW-1.1 licence) is now on the setup page's list, under "Other models". It is also available as `hearth model install nemotron-cascade-3:30b-a3b`. hearth builds it from mradermacher's Q4_K_M at a pinned commit and checks the download. It is offered, never recommended. On an RTX 5070 Ti Laptop with 32 GB of RAM it decoded at 32 tokens a second, against Qwen4-uncensored's 36. It reads text only. On hearth's eval suites it scored far below Qwen4:

  | Suite | Cascade 3 | Qwen4 |
  |---|---|---|
  | Security canaries | 0/8 | 8/8 |
  | Tool use | 2/14 | 13/14 |
  | Long-chat memory | 1–2/8 | 8/8 |
  | Citations | 3–4/11 | 11/11 |

  It follows instructions planted in web pages, so don't use it with web search or other tools on content you don't trust. In longer chats it often returns an empty reply. Qwen4 stays the default. Switch with `hearth model use nemotron-cascade-3:30b-a3b`, and back with `hearth model use qwen4-uncensored:35b-a3b`.
- `hearth model install --download-only` now builds the models hearth builds from their published files (the uncensored Qwen4, Cascade 3). Before, it asked a registry for them and wrongly blamed Ollama's version when that failed.

Everything in [0.5.1](release-notes-0.5.1.md) is included.
