# hearth 0.5.5

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth update --rollback` goes back).

- **Fixed: installing a model from Hugging Face could end with "http: no Location header in response"**, after its large file had arrived. Ollama fails at a small file, such as a licence, when Hugging Face's answer does not say where the file is, which happens from time to time. hearth now gets the small files itself, checks them against their published SHA-256, and gives them to Ollama; if that error comes anyway, the download is tried again, up to three times. What was already downloaded is kept: install the model again and it goes on from there.

  (Added later: a model installed by its web address was not affected. hearth has fetched those files itself since 0.5.3. It was seen with an engine older than the `hearth` command, still running after an update, which handed the address to Ollama; restart hearth after updating it.)

Everything in [0.5.4](release-notes-0.5.4.md) is included.
