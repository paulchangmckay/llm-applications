# Phase 1 Notes

My learning log. Write in your own words.

## What this setup is

This is a basic setup where an LLM with a role definition takes an input. It loads a defined schema, which guides how the LLM responds. It also checks the LLM's response against the schema, so the output sent back to the user is structured.

## What it doesn't have

- There is no memory between runs initiated by the user.
- There is no outside research or knowledge base. The LLM uses only its training data.
- There is no real validation. Schema checking confirms the shape of the answer, not whether it's true.

## Conversation management

**Concept:** An LLM API is stateless. It never remembers a past call. A chat that "remembers" is the application resending earlier turns with every new question. That resending is conversation management. Phase 1 sends `contents=question`, a single string, so memory is missing. That makes the problem easy to see.

**Experiment:** Run `ask.py "What is an embedding?"`, then `ask.py "Give me a second example of that"`. The second run does not know what "that" means.

**Exercises to try:**

1. Print `response.usage_metadata` after the call. Note the input and output token counts.
2. Build memory by hand. Change `contents` to a list of turns with roles `user` and `model`. Loop, or save history to a local JSON file between runs.
3. Ask 5 follow-ups with history on. Log the input tokens each turn. They climb because everything is resent.
4. Keep only the last N turns (a sliding window). Ask something that depends on turn 1. The model forgets it. Trade-off: more history costs more and can overflow the context window. Less history loses context.
5. The model's earlier answers are schema-shaped JSON. Decide whether to store the JSON or just the text, and note what changes.

**Where it leads:** sliding windows, summarizing old turns, and retrieving only the relevant past turns. Retrieval is the same idea as pulling from a knowledge base.

**Open question:** do these exercises as a stretch inside Phase 1, or make conversation management its own phase?

## What surprised me?

## What broke?

## What would I change?

## Questions I still have

## `--naive` experiment results (optional)
