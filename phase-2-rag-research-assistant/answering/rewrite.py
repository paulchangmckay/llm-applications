"""Turn a follow-up question into a standalone search query.

"How does it detect that?" means nothing to a retriever. With the recent
conversation, Gemini can rewrite it as "How does the DarkSide experiment
detect dark matter?" before the search runs.
"""

from google.genai import errors, types
from pydantic import BaseModel, Field

REWRITE_MODEL = "gemini-3.5-flash-lite"

REWRITE_INSTRUCTION = (
    "You rewrite a user's latest message as one standalone search query. "
    "Use the conversation only to replace words like 'it', 'that' or 'they' with what they refer to. "
    "Do not answer the question. Do not add facts. If the message is already standalone, return it unchanged."
)


class RewrittenQuery(BaseModel):
    query: str = Field(description="The standalone version of the user's latest message.")


def build_rewrite_prompt(question: str, history: str) -> str:
    return f"Conversation so far:\n{history}\n\nLatest message: {question}"


def rewrite_query(client, question: str, history: str) -> str:
    """Return a standalone query. Falls back to the original on any failure."""
    if not history:
        return question
    try:
        response = client.models.generate_content(
            model=REWRITE_MODEL,
            contents=build_rewrite_prompt(question, history),
            config=types.GenerateContentConfig(
                system_instruction=REWRITE_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=RewrittenQuery,
            ),
        )
    except errors.APIError:
        return question
    parsed = response.parsed
    if parsed is None or not parsed.query.strip():
        return question
    return parsed.query.strip()
