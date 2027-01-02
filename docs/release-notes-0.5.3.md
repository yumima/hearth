# hearth 0.5.3

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

- **Install a model from a URL.** `hearth model install https://huggingface.co/OWNER/MODEL` installs a Hugging Face repository's GGUF files. So does the address of any git host that keeps them in Git LFS (this needs `git`). hearth takes the largest file, up to Q4_K_M, that fits your computer; add `:Q5_K_M` to the address for another, or give a file's own address. The file is fetched at one commit, compared with its published SHA-256, and checked like any other model before it is used. The setup page's box for other models takes an address, too.
  - An image reader comes along where there is room for it; `--vision` insists on it, as a model of its own (`…-vision`).
  - `--download-only` installs without using it.
  - Not supported: models split into parts, repositories with only safetensors, and gated or private ones.
- **Use it like any other.** `hearth model use` takes its name or its address. For a model hearth has no figures for, how much context it gets, whether it reads images, and whether it is a mixture of experts now come from the model's own description. This also applies to models installed by name.
- **`hearth model purge` deletes a model completely**: its files, what is left of a download that was stopped, and what was measured. `hearth model remove` does the same. A model in use is refused, and the message says how to choose another first.

Tested from end to end with a small model from Hugging Face on Linux with an NVIDIA GPU. How well a model from a URL works depends on the model, and on whether Ollama can run its architecture.

Everything in [0.5.2](release-notes-0.5.2.md) is included.
