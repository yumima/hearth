# UX checklist (M0.9)

Judged by a person, once per release, in the window and in the terminal, against Claude and Gemini's own apps on the same day. Each line is pass / fail / n.a., with a note when it fails. Record the result in `evals/results/ux/<date>.md`.

## Window
- [ ] First token appears within a second of sending (warm), with a visible "thinking" state before it
- [ ] Stop stops at once; the partial answer stays and can be continued
- [ ] Edit an earlier message and resend; regenerate an answer; both keep the old version reachable
- [ ] Markdown: headings, lists, tables, code with a copy button, links that open outside
- [ ] Attach an image and a PDF by drag-and-drop and by paste; ask about each
- [ ] Web answers show their sources, and a source can be opened
- [ ] A long chat is trimmed with a note, not an error
- [ ] Deep-think shows its reasoning, folded by default
- [ ] Voice: speak a question, hear the answer; interrupt it by speaking
- [ ] Chats are searchable, renamable, deletable; a deleted chat is gone after restart
- [ ] Keyboard only: send, stop, new chat, focus the input, move between chats
- [ ] Errors (engine down, model missing) say what to do, in one line

## Terminal (`hearth`, `hearth chat`, `hearth code`)
- [ ] Answers render as markdown (code highlighted, tables aligned)
- [ ] Multi-line input; history with ↑; Esc stops the current answer
- [ ] `@path` attaches a file; `!cmd` runs a shell command (with approval)
- [ ] Approvals say exactly what will run or change, with a diff for edits
- [ ] `-p` reads stdin and prints only the answer with `-q`
- [ ] Status line: model, context used, tokens/s
- [ ] `/help` lists every command; `/compact`, `/context`, `/clear` work
- [ ] Typing `/` shows the commands under the line, `@` the files; ↑ ↓ move, Tab completes, Enter takes it
- [ ] `/model` lists every model with the one in use marked; ↑ ↓ and Enter switch, Esc leaves it — the same in `hearth`, `hearth chat` and the window
- [ ] Shift+Tab goes to the next mode (shown under the line); an approval is a list (Yes / always / No), Esc is no

## Parity notes
For each failed line, note what Claude and Gemini do instead.
