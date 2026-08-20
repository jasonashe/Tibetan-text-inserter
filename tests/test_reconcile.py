"""Tests for reconciling transcribed line counts with printed line counts."""

from tibetan_text_inserter.detect import LineBox
from tibetan_text_inserter.reconcile import detected_counts, reconcile_pages


def page(lines, page_num=0):
    return [LineBox(0, 10, 0, 10, page_num=page_num, line_num=i) for i in range(1, lines + 1)]


def test_detected_counts_are_one_based():
    assert detected_counts(page(3, page_num=0) + page(2, page_num=1)) == {1: 3, 2: 2}


def test_matching_counts_are_left_alone():
    transcriptions = {"page_1_line_1": "a" * 40, "page_1_line_2": "b" * 40}
    outcome = reconcile_pages(transcriptions, {1: 2})
    assert outcome.transcriptions == transcriptions
    assert outcome.merged == 0


def test_a_short_fragment_is_merged_back(  ):
    """A transcriber's spurious line break leaves a short fragment.

    This is the real failure from the sample scan: page 6 has 19 printed lines
    but 20 transcribed, because one line was broken in two.
    """
    transcriptions = {
        "page_6_line_1": "x" * 50,
        "page_6_line_2": "y" * 50,
        "page_6_line_3": "z" * 8,     # the stray fragment
    }
    outcome = reconcile_pages(transcriptions, {6: 2})
    assert outcome.merged == 1
    assert len(outcome.transcriptions) == 2
    assert outcome.transcriptions["page_6_line_2"] == "y" * 50 + "z" * 8


def test_a_page_of_uniformly_short_lines_is_not_touched():
    """Verse pages have genuinely short lines; they must not be merged."""
    transcriptions = {f"page_1_line_{i}": "short" for i in range(1, 5)}
    outcome = reconcile_pages(transcriptions, {1: 3})
    assert outcome.merged == 0
    assert outcome.unresolved_pages == [1]


def test_too_few_transcribed_lines_is_reported_not_guessed():
    """Fewer transcribed than printed means a missing line -- do not invent one."""
    transcriptions = {"page_1_line_1": "a" * 40}
    outcome = reconcile_pages(transcriptions, {1: 3})
    assert outcome.merged == 0
    assert outcome.unresolved_pages == [1]
    assert outcome.transcriptions == transcriptions


def test_pages_without_a_detected_count_are_skipped():
    transcriptions = {"page_9_line_1": "a" * 40}
    outcome = reconcile_pages(transcriptions, {1: 3})
    assert outcome.transcriptions == transcriptions
    assert outcome.unresolved_pages == []


def test_merging_keeps_lines_renumbered_densely():
    transcriptions = {
        "page_1_line_1": "a" * 50,
        "page_1_line_2": "b" * 6,
        "page_1_line_3": "c" * 50,
        "page_1_line_4": "d" * 50,
    }
    outcome = reconcile_pages(transcriptions, {1: 3})
    assert sorted(outcome.transcriptions) == [
        "page_1_line_1", "page_1_line_2", "page_1_line_3",
    ]


def test_note_describes_what_happened():
    outcome = reconcile_pages({"page_1_line_1": "a" * 40}, {1: 3})
    assert "disagree" in outcome.note()
