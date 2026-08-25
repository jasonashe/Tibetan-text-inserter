"""Tests for the transcription mapping format."""

import pytest

from tibetan_text_inserter.transcriptions import (
    line_key,
    load_transcriptions,
    parse_key,
    save_transcriptions,
    sort_keys,
)


def test_loads_pipe_separated(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("page_1_line_1|ཀཁག\npage_1_line_2|ངཅཆ\n", encoding="utf-8")
    assert load_transcriptions(path) == {"page_1_line_1": "ཀཁག", "page_1_line_2": "ངཅཆ"}


def test_loads_colon_separated(tmp_path):
    """The older converter emitted ':'; both spellings must round-trip."""
    path = tmp_path / "t.txt"
    path.write_text("page_1_line_1:ཀཁག\n", encoding="utf-8")
    assert load_transcriptions(path) == {"page_1_line_1": "ཀཁག"}


def test_ignores_blank_and_malformed_lines(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("\npage_1_line_1|ཀ\nnot a mapping line\n\n", encoding="utf-8")
    assert load_transcriptions(path) == {"page_1_line_1": "ཀ"}


def test_missing_file_is_empty_not_an_error(tmp_path):
    assert load_transcriptions(tmp_path / "nope.txt") == {}


def test_round_trip(tmp_path):
    path = tmp_path / "t.txt"
    data = {"page_2_line_1": "ཀ", "page_10_line_3": "ཁ"}
    save_transcriptions(path, data)
    assert load_transcriptions(path) == data


def test_saved_file_is_in_reading_order(tmp_path):
    """Page 10 must come after page 2, not after page 1."""
    path = tmp_path / "t.txt"
    save_transcriptions(path, {"page_10_line_1": "c", "page_2_line_1": "a", "page_2_line_2": "b"})
    keys = [line.split("|")[0] for line in path.read_text(encoding="utf-8").splitlines()]
    assert keys == ["page_2_line_1", "page_2_line_2", "page_10_line_1"]


def test_sort_keys_is_numeric_not_lexicographic():
    assert sort_keys(["page_10_line_1", "page_2_line_1"]) == ["page_2_line_1", "page_10_line_1"]
    assert sort_keys(["page_1_line_10", "page_1_line_2"]) == ["page_1_line_2", "page_1_line_10"]


def test_key_round_trip():
    assert parse_key(line_key(3, 7)) == (3, 7)
    assert line_key(0, 1) == "page_1_line_1"


def test_parse_key_rejects_junk():
    with pytest.raises(ValueError):
        parse_key("banana")
