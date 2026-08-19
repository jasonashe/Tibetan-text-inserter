"""Tests for deskew, ink segmentation and transcription alignment."""

import numpy as np
import pytest

from tibetan_text_inserter.segment import (
    analyse_line,
    binarize,
    deskew,
    evaluate_alignment,
    find_headline_row,
    find_ink_segments,
    get_best_rotation_angle,
)


def make_line(height=40, width=200, headline_row=10, marks=((10, 30), (50, 70), (90, 110))):
    """A line crop: a set of vertical strokes hanging from a headline."""
    image = np.full((height, width), 255, dtype=np.uint8)
    for left, right in marks:
        image[headline_row : headline_row + 3, left:right] = 0  # headline segment
        image[headline_row : height - 5, left : left + 4] = 0  # descending stroke
    return image


def test_binarize_inverts_ink_to_white():
    image = np.array([[0, 255]], dtype=np.uint8)
    assert binarize(image).tolist() == [[255, 0]]


def test_headline_row_is_the_densest_row():
    image = make_line(headline_row=12)
    row = find_headline_row(binarize(image))
    assert 12 <= row <= 14


def test_ink_segments_match_the_marks():
    image = make_line(marks=((10, 30), (50, 70)))
    thresh = binarize(image)
    segments = find_ink_segments(thresh, find_headline_row(thresh), window_half=2)
    assert segments == [(10, 29), (50, 69)]


def test_ink_segments_are_inclusive_bounds():
    thresh = np.zeros((5, 10), dtype=np.uint8)
    thresh[2, 3:6] = 255
    assert find_ink_segments(thresh, headline_row=2, window_half=0) == [(3, 5)]


def test_ink_segments_at_top_of_image_do_not_wrap():
    """Regression: a headline in row 0 must not sample rows from the bottom.

    ``thresh[row - 2 : row + 3]`` with row=0 is ``thresh[-2:3]``, which numpy
    evaluates as an empty slice, silently producing no segments -- or, for
    other small rows, rows taken from the wrong end of the image.  The strip
    bounds have to be clamped.
    """
    thresh = np.zeros((20, 10), dtype=np.uint8)
    thresh[0, 2:5] = 255   # headline on the very first row
    thresh[18, 7:9] = 255  # unrelated ink near the bottom

    segments = find_ink_segments(thresh, headline_row=0, window_half=2)
    assert segments == [(2, 4)], "top-row headline must be read from the top of the image"


def test_ink_segments_at_bottom_of_image_are_clamped():
    thresh = np.zeros((20, 10), dtype=np.uint8)
    thresh[19, 1:4] = 255
    assert find_ink_segments(thresh, headline_row=19, window_half=3) == [(1, 3)]


def test_no_ink_yields_no_segments():
    assert find_ink_segments(np.zeros((10, 10), dtype=np.uint8), 5, 2) == []


def test_deskew_by_zero_is_a_no_op():
    image = make_line()
    thresh = binarize(image)
    out_image, out_thresh = deskew(image, thresh, 0.0)
    assert out_image is image and out_thresh is thresh


def make_tilt_fixture(height=40, width=300, headline=15):
    """A line with a single-row headline, so the level angle is unambiguous.

    A thicker headline makes several nearby angles score almost identically,
    which is fine in production but too noisy to assert on.
    """
    image = np.full((height, width), 255, dtype=np.uint8)
    image[headline, 20:280] = 0
    for x in range(20, 280, 25):
        image[headline : headline + 8, x : x + 3] = 0
    return image


@pytest.mark.parametrize("applied", [-1.5, -0.8, 0.8, 1.5])
def test_best_rotation_angle_corrects_the_tilt(applied):
    """A tilted line is levelled by rotating the opposite way.

    ``getRotationMatrix2D`` takes counter-clockwise-positive angles, so an
    image tilted by ``applied`` is corrected by roughly ``-applied``.
    """
    import cv2

    image = make_tilt_fixture()
    matrix = cv2.getRotationMatrix2D((150, 20), applied, 1.0)
    tilted = cv2.warpAffine(image, matrix, (300, 40), flags=cv2.INTER_LINEAR, borderValue=255)

    angle = get_best_rotation_angle(binarize(tilted))
    assert angle == pytest.approx(-applied, abs=0.3)


def test_best_rotation_angle_leaves_a_level_line_alone():
    angle = get_best_rotation_angle(binarize(make_tilt_fixture()))
    assert angle == pytest.approx(0.0, abs=0.25)


def test_coarse_search_agrees_with_exhaustive_on_a_clean_tilt():
    import cv2

    image = make_tilt_fixture()
    matrix = cv2.getRotationMatrix2D((150, 20), -1.0, 1.0)
    tilted = binarize(cv2.warpAffine(image, matrix, (300, 40),
                                     flags=cv2.INTER_LINEAR, borderValue=255))
    exhaustive = get_best_rotation_angle(tilted)
    coarse = get_best_rotation_angle(tilted, coarse_step=1.0)
    assert exhaustive == pytest.approx(coarse, abs=0.4)


# --- alignment ------------------------------------------------------------


def test_alignment_succeeds_when_counts_agree():
    # ཀ and ཁ are one peak each -> two segments consume both stacks exactly.
    alignment = evaluate_alignment("ཀཁ", [(0, 9), (20, 29)])
    assert alignment.matched
    assert alignment.positions == [("ཀ", 0, 9), ("ཁ", 20, 29)]


def test_multi_peak_stack_consumes_several_segments():
    # པ is a two-peak base, so it spans both segments as one stack.
    alignment = evaluate_alignment("པ", [(0, 9), (20, 29)])
    assert alignment.matched
    assert alignment.positions == [("པ", 0, 29)]


def test_alignment_fails_with_leftover_segments():
    alignment = evaluate_alignment("ཀ", [(0, 9), (20, 29)])
    assert not alignment.matched
    assert alignment.expected_peaks == 1
    assert alignment.observed_peaks == 2


def test_alignment_fails_when_segments_run_out():
    alignment = evaluate_alignment("ཀཁག", [(0, 9)])
    assert not alignment.matched


def test_alignment_of_empty_text_against_ink_fails():
    assert not evaluate_alignment("", [(0, 9)]).matched


def test_alignment_of_empty_text_against_no_ink_succeeds():
    assert evaluate_alignment("", []).matched


def test_alignment_summary_reports_both_counts():
    summary = evaluate_alignment("ཀ", [(0, 9), (20, 29)]).summary()
    assert "1" in summary and "2" in summary


def test_analyse_line_handles_a_missing_image(settings):
    alignment = analyse_line(None, "ཀཁ", settings)
    assert not alignment.matched
    assert alignment.positions == []


def test_analyse_line_handles_an_empty_image(settings):
    alignment = analyse_line(np.zeros((0, 0), dtype=np.uint8), "ཀ", settings)
    assert not alignment.matched


def test_analyse_line_end_to_end(settings):
    """Three single-peak stacks over three ink marks should align."""
    image = make_line(marks=((10, 30), (50, 70), (90, 110)))
    alignment = analyse_line(image, "ཀཁག", settings)
    assert alignment.matched
    assert [cluster for cluster, _, _ in alignment.positions] == ["ཀ", "ཁ", "ག"]
