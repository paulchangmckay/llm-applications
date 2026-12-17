from pydantic import BaseModel, Field


class ResearchAnswer(BaseModel):
    """The four-part answer the model must return.

    The descriptions below are sent to the model with the schema.
    They work as instructions for each field.
    """

    definition: str = Field(
        description="A clear, accurate definition in two to four sentences. Plain language."
    )
    concrete_example: str = Field(
        description="One concrete, specific example that shows the concept in use."
    )
    limitations: list[str] = Field(
        description="Known limits, caveats or common misunderstandings. Two to four short items."
    )
    follow_up_questions: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Exactly three questions a curious learner should ask next.",
    )
