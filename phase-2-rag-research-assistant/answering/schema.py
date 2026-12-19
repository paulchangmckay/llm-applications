from pydantic import BaseModel, Field


class PreferenceUpdate(BaseModel):
    key: str = Field(description="A short name for the preference, like 'answer_length' or 'tone'.")
    value: str = Field(description="The preference, like 'short' or 'formal'.")


class ResearchAnswer(BaseModel):
    """The structured answer the model must return.

    The descriptions below are sent to the model with the schema.
    They work as instructions for each field.
    """

    definition: str = Field(
        description=(
            "A clear, accurate definition in two to four sentences, based only on the "
            "retrieved excerpts. If the excerpts do not contain the answer, say "
            "'Not found in the provided papers.'"
        )
    )
    concrete_example: str = Field(
        description="One concrete example taken from the excerpts. Empty text if none applies."
    )
    limitations: list[str] = Field(
        description="Caveats, limits or gaps in what the excerpts say. Two to four short items."
    )
    follow_up_questions: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three questions a curious learner should ask next.",
    )
    sources: list[str] = Field(
        description=(
            "The excerpts the answer relied on, written like '2601.00183 p.4'. "
            "Empty list if the excerpts do not contain the answer."
        )
    )
    answerable: bool = Field(
        description="True if the excerpts contain enough information to answer the question."
    )
    used_excerpts: list[int] = Field(
        description=(
            "The numbers (1 to 5) of the excerpts the answer relied on. "
            "Empty list if the excerpts do not contain the answer."
        )
    )
    preference_updates: list[PreferenceUpdate] = Field(
        default_factory=list,
        description=(
            "Only when the user's latest message states a lasting preference about how "
            "answers should look (length, tone, format, level of detail), list it here. "
            "Otherwise an empty list. Never put facts about the papers here."
        ),
    )
