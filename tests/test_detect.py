"""Tests for line detection."""

import numpy as np

from tibetan_text_inserter.detect import (
    LineBox,
    detect_lines_in_page,
    find_runs,
    merge_runs,
    renumber_lines,
    to_grayscale,
)


def test_find_runs_on_empty_array():
    assert find_runs(np.array([], dtype=bool)).shape == (0, 2)


def test_find_runs_all_false():
    assert len(find_runs(np.zeros(10, dtype=bool))) == 0


def test_find_runs_half_open_bounds():
    mask = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    assert find_runs(mask).tolist() == [[1, 3], [4, 5]]


def test_find_runs_includes_trailing_run():
    """A run touching the end of the array must not be dropped."""
    mask = np.array([0, 1, 1], dtype=bool)
    assert find_runs(mask).tolist() == [[1, 3]]


def test_merge_runs_joins_small_gaps():
    runs = np.array([[0, 10], [15, 25], [200, 210]])
    assert merge_runs(runs, max_gap=10) == [(0, 25), (200, 210)]


def test_merge_runs_empty():
    assert merge_runs(np.empty((0, 2), dtype=int), max_gap=5) == []


def test_detects_expected_lines(settings, page_image):
    lines = detect_lines_in_page(page_image, settings, page_num=0)
    assert len(lines) == 3
    assert [(line.start_row, line.end_row) for line in lines] == [(150, 180), (250, 280), (350, 380)]
    assert all(line.left_pos == 150 and line.right_pos == 650 for line in lines)


def test_line_numbers_are_one_based_and_consecutive(settings, page_image):
    lines = detect_lines_in_page(page_image, settings, page_num=4)
    assert [line.line_num for line in lines] == [1, 2, 3]
    assert all(line.page_num == 4 for line in lines)


def test_ink_inside_the_margin_is_ignored(settings, make_page_fn):
    page = make_page_fn(line_rows=((150, 180),))
    page[10:20, 10:60] = 0  # speck in the top-left margin
    lines = detect_lines_in_page(page, settings, 0)
    assert len(lines) == 1


def test_page_smaller_than_its_margins_yields_nothing(settings):
    assert detect_lines_in_page(np.full((50, 50), 255, np.uint8), settings, 0) == []


def test_blank_page_yields_nothing(settings):
    assert detect_lines_in_page(np.full((600, 800), 255, np.uint8), settings, 0) == []


def test_frame_rule_discards_the_running_head(settings, make_page_fn):
    """A solid horizontal rule marks the top of the text block.

    The running head above it must not become a line of text.
    """
    page = make_page_fn(height=900, line_rows=((150, 180), (400, 430), (520, 550), (640, 670)))
    page[250:256, 110:690] = 0  # solid rule under the running head
    lines = detect_lines_in_page(page, settings, 0)
    assert [(line.start_row, line.end_row) for line in lines] == [
        (400, 430), (520, 550), (640, 670),
    ]


def test_narrow_speckle_is_filtered(settings, make_page_fn):
    page = make_page_fn(line_rows=((150, 180),))
    page[250:280, 300:305] = 0  # 5 px wide, under artifact_width_limit
    lines = detect_lines_in_page(page, settings, 0)
    assert len(lines) == 1


def test_to_grayscale_passes_through_2d():
    arr = np.full((4, 4), 7, dtype=np.uint8)
    assert np.array_equal(to_grayscale(arr), arr)


def test_to_grayscale_handles_rgb_and_single_channel():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[..., :] = 255
    assert to_grayscale(rgb).shape == (2, 2)
    assert to_grayscale(np.full((2, 2, 1), 9, np.uint8)).tolist() == [[9, 9], [9, 9]]


def test_renumber_lines_is_per_page_and_dense():
    lines = [
        LineBox(0, 10, 0, 10, page_num=0, line_num=5),
        LineBox(20, 30, 0, 10, page_num=0, line_num=9),
        LineBox(0, 10, 0, 10, page_num=1, line_num=3),
    ]
    assert [line.line_num for line in renumber_lines(lines)] == [1, 2, 1]


def test_line_box_dimensions():
    box = LineBox(start_row=10, end_row=40, left_pos=5, right_pos=105)
    assert box.height == 30
    assert box.width == 100
