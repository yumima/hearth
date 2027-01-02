# hearth 0.4.2

A fix to 0.4.1, found by its readiness check.
Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

- **Speech for API clients is as it was.** In 0.4.1, a request to `/v1/audio/speech` naming neither a model nor a voice was given Kokoro instead of Piper, which changed the engine's default under its clients and made the first audio about ten times slower. It is Piper again. The chat window is not affected: it names your voice, and a Kokoro voice is spoken by Kokoro.
- The window's README documents `call_timeout` for MCP servers, what happens when `config.yaml` can't be read, and how voice reports a failure.

Everything in [0.4.1](release-notes-0.4.1.md) is included.
