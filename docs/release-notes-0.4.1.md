# hearth 0.4.1

A fix release for the chat window, its voice conversation and the coding agent.
Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

## The chat window opens, and says why when it can't
- A click on the desktop icon always answers. When the window can't start (its port taken by another program, a server that won't start), you're told why within seconds, naming the program in the way, not after 45 s of nothing.
- An unreadable `config.yaml` is said in a banner and is never saved over with the defaults; changes made from the command line (`hearth client config edit`, `mcp enable`…) are no longer overwritten by the window.
- After an update, the window's older server is replaced by the new one.
- Slow MCP servers no longer hold up the window; Settings shows them starting or why they failed. A chat sent while they start says it answers without them. A hung tool call ends after its server's `call_timeout` (600 s by default).
- Engine start failures and backup failures are shown, not only logged.

## Chat
- A message that fails comes back in the composer with the reason in plain words and Retry.
- A banner while the engine is down; "Loading the model…" while it loads; Stop/Retry when nothing comes.
- The model picker leaves out embedding models and starts on your configured model; `/model` checks the name.
- Numbered lists keep counting across blank lines; smaller headings, rules and strikethrough.
- Delete has Undo; Enter while an answer streams no longer stops it; a cut-off document, an empty reply and a switch to the vision model are said; settings actions show their result.

## Voice
- The voice you chose is the one that speaks (a Kokoro voice was replaced by Piper's).
- Interrupting frees the engine at once; a cough while it thinks no longer cancels the reply; an interrupted reply is kept as far as it was heard.
- Spoken answers are short and plain; voice warms up when it starts; every failure (speech, transcription, the microphone) is said once, in words.

## The coding agent
- `/code <folder>` in the window works again.
- Reads that need no approval (a grep on a file, `grep … | head`) run without asking; a "no" is taken as no, not tried another way.

## Speech
- Names pronounced as written, a hyphenated name included; Kokoro uses half the CPUs for one synthesis.
