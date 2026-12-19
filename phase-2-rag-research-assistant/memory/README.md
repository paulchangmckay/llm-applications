# memory/

Two tiers of memory for `python -m answering.chat`.

| | Session memory | Long-term memory |
|---|---|---|
| File | `session.py` | `store.py` |
| Lives in | RAM | `memory.db` (git ignores it) |
| Holds | The last 4 exchanges: your question and the answer's definition | Preferences: key, value, source, time |
| Ends | When you quit | When you `/forget` it |

## Why `memory.db` is not `audit.db`

The audit log is append-only: triggers block every UPDATE and DELETE. A preference must change and disappear. Different jobs, different database.

## How a preference gets saved

1. You say it in chat: "keep your answers very short."
2. Gemini fills the hidden `preference_updates` field in its answer.
3. Chat asks: `Save preference "answer_length = very short"? [y/n]`.
4. On `y`, it is saved. On the next prompt, saved preferences appear under "User preferences".

Nothing is saved without your yes.

## Commands in chat

| Command | Does |
|---|---|
| `/prefs` | List saved preferences |
| `/forget KEY` | Delete one |
| `/history` | Show this session's remembered exchanges |
| `/quit` | Leave |
