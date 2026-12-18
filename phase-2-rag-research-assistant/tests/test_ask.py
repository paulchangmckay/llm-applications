from types import SimpleNamespace

from answering.ask import (
    PROMPT_VERSION,
    build_prompt,
    finish_reason_name,
    format_answer,
    raw_text,
    usage_counts,
)
from answering.schema import ResearchAnswer


def _answer():
    return ResearchAnswer(
        definition="DEF TEXT",
        concrete_example="EXAMPLE TEXT",
        limitations=["lim one"],
        follow_up_questions=["a?", "b?", "c?"],
        sources=["2601.00183 p.6"],
        answerable=True,
        used_excerpts=[1, 2],
    )


def test_format_answer_shows_five_sections_and_hides_audit_fields():
    text = format_answer(_answer())
    for heading in ("DEFINITION", "CONCRETE EXAMPLE", "LIMITATIONS", "SUGGESTED FOLLOW-UP QUESTIONS", "SOURCES"):
        assert heading in text
    assert "answerable" not in text.lower() and "used_excerpts" not in text
    assert "2601.00183 p.6" in text


def test_build_prompt_numbers_and_labels_each_excerpt():
    prompt = build_prompt("Q?", [{"paper": "2601.00183", "page": 6, "text": "AAA"},
                                 {"paper": "2601.01503", "page": 4, "text": "BBB"}])
    assert "Question: Q?" in prompt
    assert "[1] (paper 2601.00183, page 6)\nAAA" in prompt
    assert "[2] (paper 2601.01503, page 4)\nBBB" in prompt


def test_usage_counts_tolerates_missing_values():
    usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=None)
    assert usage_counts(SimpleNamespace(usage_metadata=usage)) == {
        "prompt_tokens": 10, "output_tokens": 5, "thinking_tokens": None,
    }
    assert usage_counts(SimpleNamespace(usage_metadata=None)) == {
        "prompt_tokens": None, "output_tokens": None, "thinking_tokens": None,
    }


def test_finish_reason_name_returns_the_enum_name():
    reason = SimpleNamespace(name="STOP")
    assert finish_reason_name(SimpleNamespace(candidates=[SimpleNamespace(finish_reason=reason)])) == "STOP"
    assert finish_reason_name(SimpleNamespace(candidates=[])) is None


def test_raw_text_returns_none_when_text_is_unavailable():
    class Broken:
        @property
        def text(self):
            raise ValueError("no text")

    assert raw_text(Broken()) is None
    assert raw_text(SimpleNamespace(text="{}")) == "{}"


def test_prompt_version_is_set():
    assert PROMPT_VERSION == "2026-12-17-v1"
