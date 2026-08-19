"""Tests for persisted review decisions."""

import json

from tibetan_text_inserter.review import ReviewState, prompt


def test_missing_state_file_starts_empty(tmp_path):
    state = ReviewState.load(tmp_path / "nope.json")
    assert state.mismatches == {} and state.outliers == {}


def test_decisions_are_saved_immediately(tmp_path):
    """Regression: decisions must survive a run that completes normally.

    The original code only wrote the state file when the operator chose
    'Save & Quit', so finishing a review discarded every answer and the next
    run asked all the same questions again.
    """
    path = tmp_path / "review.json"
    state = ReviewState.load(path)
    state.record_mismatch("page_1_line_1", {"action": "fallback"})

    assert path.exists(), "answering a question must persist it right away"
    assert ReviewState.load(path).mismatches == {"page_1_line_1": {"action": "fallback"}}


def test_outlier_and_mismatch_decisions_are_kept_apart(tmp_path):
    path = tmp_path / "review.json"
    state = ReviewState.load(path)
    state.record_outlier("page_1_line_1", {"action": "split", "parts": 2})
    state.record_mismatch("page_1_line_1", {"action": "edit", "new_text": "ཀ"})

    reloaded = ReviewState.load(path)
    assert reloaded.outliers["page_1_line_1"]["action"] == "split"
    assert reloaded.mismatches["page_1_line_1"]["action"] == "edit"


def test_legacy_flat_state_file_is_migrated(tmp_path):
    """Old files were a flat {key: decision} map of mismatch decisions."""
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"page_1_line_1": {"action": "fallback"}}), encoding="utf-8")

    state = ReviewState.load(path)
    assert state.mismatches == {"page_1_line_1": {"action": "fallback"}}
    assert state.outliers == {}


def test_corrupt_state_file_does_not_crash(tmp_path):
    path = tmp_path / "review.json"
    path.write_text("{not json", encoding="utf-8")
    assert ReviewState.load(path).mismatches == {}


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "review.json"
    state = ReviewState.load(path)
    state.record_mismatch("page_1_line_1", {"action": "fallback"})
    assert list(tmp_path.iterdir()) == [path]


def test_prompt_returns_none_without_stdin(monkeypatch):
    """Regression: a non-interactive run must not die with EOFError.

    Both original scripts called input() unconditionally, so any run without a
    TTY -- cron, CI, a pipe -- crashed as soon as it hit the first anomaly.
    """
    def raise_eof(_message):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    assert prompt("anything: ") is None


def test_prompt_returns_none_on_interrupt(monkeypatch):
    def raise_interrupt(_message):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", raise_interrupt)
    assert prompt("anything: ") is None


def test_prompt_strips_whitespace(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _m: "  k  ")
    assert prompt("x") == "k"
