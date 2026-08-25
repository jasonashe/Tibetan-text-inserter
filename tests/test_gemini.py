"""Tests for the Gemini dump converter."""

from pathlib import Path

from tibetan_text_inserter.gemini import (
    DEFAULT_RUNNING_TITLE,
    batch_sort_key,
    convert_directory,
    find_batch_files,
    line_counts,
    parse_dump,
    to_mapping,
)

TITLE = DEFAULT_RUNNING_TITLE


def dump(*pages) -> str:
    """Build a dump: each page is (folio_number, [body lines])."""
    out = []
    for folio, body in pages:
        out.append(str(folio))
        out.append(TITLE)
        out.extend(body)
    return "\n".join(out) + "\n"


def test_parses_pages_and_bodies():
    text = dump((2, ["ཀ", "ཁ"]), (3, ["ག"]))
    assert parse_dump(text, TITLE) == {2: ["ཀ", "ཁ"], 3: ["ག"]}


def test_running_title_is_not_body_text():
    pages = parse_dump(dump((2, ["ཀ"])), TITLE)
    assert TITLE not in pages[2]


def test_header_material_between_folio_and_title_is_dropped():
    text = "\n".join(["2", "junk header", "more junk", TITLE, "ཀ", "ཁ"])
    assert parse_dump(text, TITLE) == {2: ["ཀ", "ཁ"]}


def test_blank_lines_are_ignored():
    text = "\n".join(["2", TITLE, "ཀ", "", "   ", "ཁ"])
    assert parse_dump(text, TITLE) == {2: ["ཀ", "ཁ"]}


def test_page_break_signalled_by_title_alone():
    """Some pages have no folio number, only the running title."""
    text = "\n".join(["2", TITLE, "ཀ", TITLE, "ཁ"])
    pages = parse_dump(text, TITLE)
    assert pages == {2: ["ཀ"], 3: ["ཁ"]}


def test_folio_number_after_the_title_is_honoured():
    text = "\n".join([TITLE, "7", "ཀ"])
    assert parse_dump(text, TITLE) == {7: ["ཀ"]}


def test_empty_dump():
    assert parse_dump("", TITLE) == {}


def test_to_mapping_applies_the_page_offset():
    mapping = to_mapping({2: ["ཀ", "ཁ"]}, page_offset=-1)
    assert mapping == {"page_1_line_1": "ཀ", "page_1_line_2": "ཁ"}


def test_to_mapping_drops_pages_before_the_start_of_the_pdf():
    assert to_mapping({1: ["ཀ"]}, page_offset=-1) == {}


def test_to_mapping_with_no_offset():
    assert to_mapping({1: ["ཀ"]}, page_offset=0) == {"page_1_line_1": "ཀ"}


def test_batch_files_sort_numerically_not_lexicographically():
    """Regression: '101-110' must not sort before '11-20'.

    String ordering here silently shifts every page after the mistake.
    """
    names = ["101-110.txt", "11-20.txt", "21-30.txt", "1-10.txt"]
    assert sorted(names, key=lambda n: batch_sort_key(Path(n))) == [
        "1-10.txt", "11-20.txt", "21-30.txt", "101-110.txt",
    ]


def test_find_batch_files_ignores_non_batch_names(tmp_path):
    for name in ("11-20.txt", "1-10.txt", "notes.txt", "transcriptions.txt"):
        (tmp_path / name).write_text("", encoding="utf-8")
    assert [p.name for p in find_batch_files(tmp_path)] == ["1-10.txt", "11-20.txt"]


def test_convert_directory_merges_batches_in_order(tmp_path):
    (tmp_path / "1-10.txt").write_text(dump((2, ["ཀ"])), encoding="utf-8")
    (tmp_path / "11-20.txt").write_text(dump((11, ["ཁ"])), encoding="utf-8")
    mapping = convert_directory(tmp_path, TITLE, page_offset=-1)
    assert mapping["page_1_line_1"] == "ཀ"
    assert mapping["page_10_line_1"] == "ཁ"


def test_convert_directory_with_no_batches(tmp_path):
    assert convert_directory(tmp_path, TITLE) == {}


def test_line_counts():
    mapping = {"page_1_line_1": "a", "page_1_line_2": "b", "page_3_line_1": "c"}
    assert line_counts(mapping) == {1: 2, 3: 1}
