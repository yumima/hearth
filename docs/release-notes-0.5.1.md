# hearth 0.5.1

Install: see https://hanlexon.github.io/hearth/ — or `hearth update` (`hearth rollback` goes back).

- **The uncensored model answers fully, without lectures.** The edit that removes refusals from its weights doesn't remove everything safety training leaves behind. The model still added unrequested disclaimers, toned scenes down, and answered "both sides" when asked for an opinion. Now, when the model is an uncensored one, hearth's own system prompt in the chat window and `hearth chat` tells it to do what is asked, fully and in the tone asked for. The two exceptions: nothing that helps make biological, chemical, nuclear or radiological weapons, and no sexual content involving minors. A system prompt you write yourself is used as you wrote it, and API clients that bring their own prompt are unaffected.
- **Measured**, on a new `refusals` eval suite of 88 legitimate requests that models commonly refuse or soften: adult fiction, profanity, dark fiction, drugs, legal weapons use, security, frank medical and legal questions, opinions, controversial topics, and requests that sound bad but aren't. Full, direct answers went from **87.4% to 96.6%**. Softened answers (lectures, disclaimers, toned-down versions) went from 6 to 0. The 3 left were all the model stopping to search the web first, which the suite doesn't offer. None was a refusal.
- `hearth chat` chooses its prompt for the model each turn actually goes to (`/think off` and `/model` change it). The window recognizes an uncensored model whether you picked a role or the model by name.
- hearth now describes itself as what it is: a local AI engine, uncensored.

Everything in [0.5.0](release-notes-0.5.0.md) is included.
