# hearth 0.5.7

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **Muse Glimmer 1.5 works**, with Ollama 0.40.25 or newer: get it with `hearth update ollama` first (hearth itself still comes with 0.40.21, and says so if it is too old). hearth gave the model the chat format of the Glimmer before it, so it failed the checks. One that is already here is put right without a new download: `hearth model use` it again.
- **The checks give a model room to think** that does so although told not to. It was cut off in the middle and taken for one that can't answer.
- **A repository with a drafter (`dflash`) beside its models** can be installed by its address alone again; the drafter was taken for another model of the same size.
- **`hearth update` adds one to the count of downloads by country** on https://hanlexon.github.io/, as the install command does: the country and nothing else is kept. `DO_NOT_TRACK=1` or `HEARTH_NO_COUNT=1` turns it off.

Everything in [0.5.6](release-notes-0.5.6.md) is included.
