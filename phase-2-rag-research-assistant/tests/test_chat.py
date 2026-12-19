import numpy as np
import pytest

from answering import chat
from answering.rewrite import build_rewrite_prompt, rewrite_query
from answering.schema import PreferenceUpdate, ResearchAnswer
from memory import Session, all_prefs, set_pref


class FakeResponse:
    def __init__(self, parsed):
        self.parsed = parsed
        self.text = "{}"
        self.candidates = []
        self.usage_metadata = None
        self.prompt_feedback = None


class FakeClient:
    """Returns queued parsed objects, and records every prompt it was sent."""

    def __init__(self, *parsed):
        self.queue = list(parsed)
        self.prompts = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        return FakeResponse(self.queue.pop(0))


def answer(**over):
    base = dict(definition="DarkSide looks for dark matter.", concrete_example="x",
                limitations=["l"], follow_up_questions=["a", "b", "c"], sources=["p p.1"],
                answerable=True, used_excerpts=[1])
    return ResearchAnswer(**{**base, **over})


def test_rewrite_skips_the_call_when_there_is_no_history():
    client = FakeClient()
    assert rewrite_query(client, "What is X?", "") == "What is X?"
    assert client.prompts == []


def test_rewrite_returns_the_standalone_query():
    from answering.rewrite import RewrittenQuery
    client = FakeClient(RewrittenQuery(query="How does DarkSide detect dark matter?"))
    out = rewrite_query(client, "How does it detect that?", "User: q\nAssistant: a")
    assert out == "How does DarkSide detect dark matter?"
    assert "How does it detect that?" in client.prompts[0]


def test_rewrite_falls_back_when_the_model_returns_nothing():
    assert rewrite_query(FakeClient(None), "follow up?", "User: q\nAssistant: a") == "follow up?"


def test_chat_prompt_contains_preferences_history_and_excerpts():
    hits = [{"paper": "p1", "page": 3, "text": "EXCERPT TEXT"}]
    prompt = chat.build_chat_prompt("Q?", hits, {"tone": "formal"}, "User: a\nAssistant: b")
    assert "- tone: formal" in prompt and "User: a" in prompt
    assert "[1] (paper p1, page 3)" in prompt and "Question: Q?" in prompt


def test_chat_prompt_marks_empty_memory_as_none():
    prompt = chat.build_chat_prompt("Q?", [], {}, "")
    assert "User preferences:\n(none)" in prompt and "Recent conversation:\n(none)" in prompt


def test_commands(tmp_path):
    db, session = tmp_path / "m.db", Session()
    set_pref("tone", "formal", path=db)
    assert "tone: formal" in chat.handle_command("/prefs", session, db)
    assert chat.handle_command("/forget tone", session, db) == "Forgot tone."
    assert chat.handle_command("/forget tone", session, db) == "No preference named tone."
    assert chat.handle_command("/history", session, db).strip() == "(no history yet)"
    assert chat.handle_command("What is X?", session, db) is None
    assert "Commands" in chat.handle_command("/nonsense", session, db)


def test_preference_is_saved_only_after_yes(tmp_path):
    db = tmp_path / "m.db"
    updates = [PreferenceUpdate(key="answer_length", value="short"),
               PreferenceUpdate(key="tone", value="casual")]
    replies = iter(["y", "n"])
    saved = chat.confirm_preferences(updates, lambda _: next(replies), db)
    assert saved == ["answer_length"]
    assert all_prefs(db) == {"answer_length": "short"}


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setattr(chat, "embed_texts", lambda texts: np.array([[1.0, 0.0]] * len(texts)))
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    chunks = [{"paper": "p1", "page": 1, "text": "alpha"}, {"paper": "p2", "page": 2, "text": "beta"}]
    return matrix, chunks


def test_turn_remembers_the_exchange_and_logs_the_session(tmp_path, index, monkeypatch):
    logged = []
    monkeypatch.setattr(chat, "record", lambda run, hits: logged.append(run))
    matrix, chunks = index
    session, client = Session(), FakeClient(answer())
    ok = chat.run_turn("What is DarkSide?", client=client, matrix=matrix, chunks=chunks, meta={},
                       session=session, session_id="s1", input_fn=lambda _: "n",
                       prefs_path=tmp_path / "m.db")
    assert ok and session.exchanges == [("What is DarkSide?", "DarkSide looks for dark matter.")]
    assert logged[0]["session_id"] == "s1" and logged[0]["rewritten_query"] == "What is DarkSide?"
    assert "(none)" in client.prompts[0]


def test_second_turn_rewrites_and_sends_history(tmp_path, index, monkeypatch):
    from answering.rewrite import RewrittenQuery
    logged = []
    monkeypatch.setattr(chat, "record", lambda run, hits: logged.append(run))
    matrix, chunks = index
    session = Session()
    session.add("What is DarkSide?", "DarkSide looks for dark matter.")
    client = FakeClient(RewrittenQuery(query="How does DarkSide detect dark matter?"), answer())
    chat.run_turn("How does it detect that?", client=client, matrix=matrix, chunks=chunks, meta={},
                  session=session, session_id="s1", input_fn=lambda _: "n", prefs_path=tmp_path / "m.db")
    assert logged[0]["rewritten_query"] == "How does DarkSide detect dark matter?"
    assert "User: What is DarkSide?" in client.prompts[1]
    assert len(session.exchanges) == 2


def test_detected_preference_goes_through_confirmation(tmp_path, index, monkeypatch, capsys):
    monkeypatch.setattr(chat, "record", lambda run, hits: None)
    matrix, chunks = index
    db = tmp_path / "m.db"
    reply = answer(preference_updates=[PreferenceUpdate(key="answer_length", value="short")])
    chat.run_turn("Keep answers short. What is X?", client=FakeClient(reply), matrix=matrix,
                  chunks=chunks, meta={}, session=Session(), session_id="s", input_fn=lambda _: "y",
                  prefs_path=db)
    assert all_prefs(db) == {"answer_length": "short"}
    assert "preference_updates" not in capsys.readouterr().out
