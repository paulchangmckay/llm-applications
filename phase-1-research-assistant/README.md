# Phase 1: Research Assistant

Ask a technical question. Get four parts back: Definition, Concrete Example, Limitations, Suggested Follow-up Questions.

## Run it

See the root `README.md` for setup. Then:

    python ask.py "What is an embedding?"

## The problem

Programs need predictable data. A model replies in free text. If you ask it nicely for four sections, it will often comply, and sometimes it won't. Your code then breaks in ways you can't predict.

## The concept: structured output

You give the API a schema: a description of the exact shape you want. The API constrains the model's reply to that shape. Your code receives a typed object, not text to parse.

In this project:

- `schema.py` defines the shape as a Pydantic model.
- `ask.py` passes it as `response_schema` and reads `response.parsed`.
- Each field's `description` is sent to the model. It works as an instruction for that field.
- `min_length=3, max_length=3` on the follow-ups makes "exactly three" a rule, not a request.

This idea works on any provider. Names differ. The problem and the fix stay the same.

## What it can't do yet

- It knows only its training data. It can't read your documents or the web.
- It can't cite sources or check its own facts.
- It forgets everything between runs.
- A schema guarantees the shape of the answer, not that the answer is true.

These limits lead to Phase 2.

## Suggested exercise: the `--naive` flag

Add a `--naive` flag, about 15 lines:

1. Send a prompt-only request: "reply in JSON with keys definition, concrete_example, limitations, follow_up_questions".
2. Parse the reply text with `json.loads`.
3. Run it 20 times. Log each failure: markdown fences, missing keys, extra text.
4. Compare with the schema version. Write what you found in `NOTES.md`.
