# hearth 0.5.6

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **`hearth update ollama`** gets the newest Ollama, for a model that needs it. It is put beside the one hearth came with, checked against its published SHA-256, and kept only if your chat model answers with it. `--rollback` goes back, `--check` only looks. hearth itself still comes with Ollama 0.40.21: from 0.40.23 to 0.40.25, some models crash on GTX 10-series cards, so stay with 0.40.21 on those.
- **`hearth model update`** gets the newer build of a model, or of all of them. One that fails hearth's checks is not kept: the one you had comes back.
- **The command line was gone over.** `hearth help COMMAND` and `--version`; a mistyped command says what may have been meant; `hearth model`, `provider`, `voice`, `schedule` and `token` alone list; `status` and `model list` have `--json`; `logs -n N`. `hearth model use` never starts a download.
- **Models show short names** in `hearth model list`, which `use` and `remove` take. A model whose image reader Ollama does not know is used without it. The command says when the engine that runs is of another version (restart hearth then).
- **Fixed:** `hearth serve` ended by a service manager could leave its Ollama running.

**Changed, if you use these in scripts or a service of your own:**

- `serve --api-key KEY` is gone: put the key in `HEARTH_API_KEY`, where other accounts can't read it. A service with the old option does not start.
- `--anyway` is `--force`; `provider add NAME --base-url URL` is `provider add NAME URL`, and its key is named with `--api-key-env`.
- `hearth model add` and `code --core` are gone. `model purge` is `model remove`; the old name still works.

Everything in [0.5.5](release-notes-0.5.5.md) is included.
