"""Tests for anomaly detection and the actions taken on flagged lines."""

import numpy as np
import pytest

from tibetan_text_inserter.detect import LineBox
from tibetan_text_inserter.outliers import (
    LineMetrics,
    apply_decisions,
    find_split_rows,
    flag_outliers,
    measure_lines,
    parse_action,
)


def metric(height=100, ratio=3.5, size_kb=20.0, page=0, line=1, path=None):
    return LineMetrics(
        line=LineBox(0, height, 0, 500, page_num=page, line_num=line),
        path=path or __import__("pathlib").Path(f"page_{page + 1}_line_{line}.png"),
        height=height,
        width=500,
        white_black_ratio=ratio,
        file_size_kb=size_kb,
    )


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("k", {"action": "keep"}),
        ("keep", {"action": "keep"}),
        ("d", {"action": "discard"}),
        ("discard", {"action": "discard"}),
        ("s", {"action": "split", "parts": 2}),
        ("s 3", {"action": "split", "parts": 3}),
        ("split 4", {"action": "split", "parts": 4}),
        ("  K  ", {"action": "keep"}),
    ],
)
def test_parse_action(answer, expected):
    assert parse_action(answer) == expected


@pytest.mark.parametrize("answer", ["", "   ", "banana", "x 3"])
def test_parse_action_rejects_junk(answer):
    assert parse_action(answer) is None


def test_split_below_two_is_clamped():
    assert parse_action("s 1") == {"action": "split", "parts": 2}


def test_normal_lines_are_not_flagged(settings):
    metrics = [metric(line=i) for i in range(1, 11)]
    assert flag_outliers(metrics, settings) == []


def test_tall_line_is_flagged(settings):
    metrics = [metric(line=i) for i in range(1, 11)]
    metrics.append(metric(height=250, line=11))
    flagged = flag_outliers(metrics, settings)
    assert len(flagged) == 1
    assert flagged[0][1].height


def test_tiny_file_is_flagged(settings):
    metrics = [metric(line=i) for i in range(1, 11)]
    metrics.append(metric(size_kb=0.5, line=11))
    flagged = flag_outliers(metrics, settings)
    assert len(flagged) == 1 and flagged[0][1].file_size


def test_density_outlier_is_flagged(settings):
    metrics = [metric(ratio=3.5 + i * 0.01, line=i) for i in range(1, 11)]
    metrics.append(metric(ratio=40.0, line=11))
    flagged = flag_outliers(metrics, settings)
    assert any(flags.density for _, flags in flagged)


def test_no_metrics_yields_no_flags(settings):
    assert flag_outliers([], settings) == []


def test_find_split_rows_cuts_in_the_gap():
    ink = np.zeros((100, 50), dtype=bool)
    ink[10:30] = True   # first line of text
    ink[70:90] = True   # second line of text
    cuts = find_split_rows(ink, 2)
    assert cuts[0] == 0 and cuts[-1] == 100
    assert 30 <= cuts[1] <= 70, "the cut must land in the blank band between the lines"


def test_find_split_rows_three_parts():
    ink = np.zeros((120, 50), dtype=bool)
    for top in (5, 45, 85):
        ink[top : top + 20] = True
    cuts = find_split_rows(ink, 3)
    assert len(cuts) == 4
    assert cuts == sorted(cuts)


def test_find_split_rows_refuses_impossible_splits():
    assert find_split_rows(np.zeros((3, 5), dtype=bool), 4) == [0, 3]


def test_apply_decisions_keeps_by_default(settings):
    metrics = [metric(line=1), metric(line=2)]
    result = apply_decisions(metrics, {}, lambda p: None, settings)
    assert len(result) == 2
    assert [line.line_num for line in result] == [1, 2]


def test_apply_decisions_discards(settings):
    metrics = [metric(line=1), metric(line=2)]
    decisions = {"page_1_line_1": {"action": "discard"}}
    result = apply_decisions(metrics, decisions, lambda p: None, settings)
    assert len(result) == 1
    assert result[0].line_num == 1, "remaining lines must be renumbered densely"


def test_apply_decisions_splits_and_offsets_rows(settings):
    """A split line's pieces must stay in the parent's page coordinates."""
    parent = LineBox(start_row=200, end_row=300, left_pos=0, right_pos=500, page_num=0, line_num=1)
    m = LineMetrics(line=parent, path=settings.lines_dir / "page_1_line_1.png",
                    height=100, width=500, white_black_ratio=3.0, file_size_kb=10.0)

    gray = np.full((100, 500), 255, dtype=np.uint8)
    gray[5:25, :] = 0
    gray[75:95, :] = 0

    result = apply_decisions(
        [m], {"page_1_line_1": {"action": "split", "parts": 2}}, lambda p: gray, settings
    )
    assert len(result) == 2
    assert result[0].start_row == 200
    assert result[1].end_row == 300
    assert result[0].end_row == result[1].start_row
    assert [line.line_num for line in result] == [1, 2]


def test_apply_decisions_split_falls_back_when_image_is_unreadable(settings):
    metrics = [metric(line=1)]
    result = apply_decisions(
        metrics, {"page_1_line_1": {"action": "split", "parts": 2}}, lambda p: None, settings
    )
    assert len(result) == 1, "an unreadable crop must be kept, not lost"


def test_measure_lines_skips_unreadable_crops(settings):
    lines = [LineBox(0, 10, 0, 10, page_num=0, line_num=1)]
    assert measure_lines(lines, settings, lambda p: None) == []
