# Phase 3 notes

Observations from running the agent. Add your own below.

## First live runs

- **Happy path works.** Search HF, download 2005.11401, index it, search it, answer with `p.2` and `p.9`. Five steps, four tool calls.
- **Denial changes behavior, and not always well.** When I denied the download, the model did not stop. It answered from its own knowledge of the paper, which breaks the instruction "answer ONLY from the excerpts". A prompt rule is a request, not a control. Code that refuses to produce an answer without retrieved excerpts would be a control.
- **Malformed tool calls.** The model sent `hf_fs` arguments in the wrong shape twice before it got one right. The server returned errors, and the model corrected itself. Errors that come back as results are what make that recovery possible.
- **A bug I found by reading the log.** MCP errors were first logged as `ok`, because I returned the error text instead of raising. The audit log showed three "ok" calls where two had failed. Logging is how you find this.
