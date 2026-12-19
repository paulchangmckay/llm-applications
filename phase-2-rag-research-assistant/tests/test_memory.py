import pytest

from memory import Session, all_prefs, delete_pref, set_pref


def test_preference_is_saved_and_listed(tmp_path):
    db = tmp_path / "m.db"
    set_pref("Answer  Length", "short", path=db)
    assert all_prefs(db) == {"answer length": "short"}


def test_setting_a_key_again_replaces_the_value(tmp_path):
    db = tmp_path / "m.db"
    set_pref("tone", "formal", path=db)
    set_pref("tone", "casual", source="user_said", path=db)
    assert all_prefs(db) == {"tone": "casual"}


def test_delete_reports_whether_it_existed(tmp_path):
    db = tmp_path / "m.db"
    set_pref("tone", "formal", path=db)
    assert delete_pref("TONE", path=db) is True
    assert delete_pref("tone", path=db) is False
    assert all_prefs(db) == {}


def test_empty_key_or_value_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        set_pref("  ", "x", path=tmp_path / "m.db")
    with pytest.raises(ValueError):
        set_pref("k", " ", path=tmp_path / "m.db")


def test_preferences_survive_a_new_connection(tmp_path):
    db = tmp_path / "m.db"
    set_pref("format", "bullets", path=db)
    assert all_prefs(db)["format"] == "bullets"


def test_session_keeps_only_the_last_exchanges():
    s = Session(max_exchanges=2)
    for i in range(3):
        s.add(f"q{i}", f"a{i}")
    assert [q for q, _ in s.exchanges] == ["q1", "q2"]
    assert "q0" not in s.format()


def test_empty_session_is_falsy_and_formats_empty():
    s = Session()
    assert not s and s.format() == ""
    s.add("q", "a")
    assert s and "User: q\nAssistant: a" in s.format()
