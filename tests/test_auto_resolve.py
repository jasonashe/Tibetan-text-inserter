"""Tests for resolving flagged crops without asking a human."""

import cv2
import fitz
import numpy as np
import pytest

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.detect import LineBox
from tibetan_text_inserter.outliers import (
    LineMetrics,
    OutlierFlags,
    count_headline_peaks,
    decide_automatically,
)
from tibetan_text_inserter.pipeline import run


def line_image(headlines, height=120, width=400):
    """A crop containing one heavy horizontal bar per headline row."""
    image = np.full((height, width), 255, dtype=np.uint8)
    for row in headlines:
        image[row : row + 6, 20:380] = 0          # headline
        for x in range(20, 380, 30):              # descending strokes
            image[row : row + 30, x : x + 4] = 0
    return image


def metric(tmp_path, name="page_1_line_1.png", height=120):
    return LineMetrics(
        line=LineBox(0, height, 0, 400, page_num=0, line_num=1),
        path=tmp_path / name,
        height=height,
        width=400,
        white_black_ratio=3.0,
        file_size_kb=10.0,
    )


def test_counts_one_headline(settings):
    assert count_headline_peaks(line_image([20]), settings) == 1


def test_counts_two_headlines(settings):
    """Two headlines in one crop means two printed lines were merged."""
    assert count_headline_peaks(line_image([20, 75]), settings) == 2


def test_blank_crop_has_no_headlines(settings):
    assert count_headline_peaks(np.full((120, 400), 255, np.uint8), settings) == 0


def test_two_headlines_are_split_automatically(settings, tmp_path):
    image = line_image([20, 75])
    decision = decide_automatically(
        metric(tmp_path), OutlierFlags(height=True), settings, lambda p: image
    )
    assert decision["action"] == "split"
    assert decision["parts"] == 2


def test_a_tall_line_with_one_headline_is_kept(settings, tmp_path):
    """Height alone is not evidence of a merged line.

    A line carrying many tall vowel signs is legitimately tall; splitting it
    would cut a real line in half, so it must be kept without asking anyone.
    """
    decision = decide_automatically(
        metric(tmp_path), OutlierFlags(height=True), settings, lambda p: line_image([20])
    )
    assert decision["action"] == "keep"


def test_a_nearly_blank_crop_is_discarded(settings, tmp_path):
    almost_blank = np.full((120, 400), 255, dtype=np.uint8)
    almost_blank[5:7, 5:8] = 0
    decision = decide_automatically(
        metric(tmp_path), OutlierFlags(file_size=True), settings, lambda p: almost_blank
    )
    assert decision["action"] == "discard"


def test_an_unreadable_crop_is_kept_not_dropped(settings, tmp_path):
    decision = decide_automatically(
        metric(tmp_path), OutlierFlags(density=True), settings, lambda p: None
    )
    assert decision["action"] == "keep"


def test_density_flag_alone_is_left_unresolved(settings, tmp_path):
    """No evidence either way means no automatic decision."""
    decision = decide_automatically(
        metric(tmp_path), OutlierFlags(density=True), settings, lambda p: line_image([20])
    )
    assert decision is None


# --- end to end -----------------------------------------------------------


@pytest.fixture
def merged_line_pdf(tmp_path, make_page_fn):
    """A page whose lines are evenly spaced, plus one crop-worthy anomaly."""
    page = make_page_fn(height=900, line_rows=((200, 230), (320, 350), (440, 470), (560, 590)))
    png = tmp_path / "page.png"
    cv2.imwrite(str(png), page)
    doc = fitz.open()
    pdf_page = doc.new_page(width=400, height=450)
    pdf_page.insert_image(pdf_page.rect, filename=str(png))
    path = tmp_path / "scan.pdf"
    doc.save(str(path))
    doc.close()
    return path


def test_run_never_prompts_when_auto_resolving(tmp_path, merged_line_pdf, monkeypatch):
    """A full run must complete without a human, even with anomalies present."""
    def explode(_message):
        raise AssertionError("automatic resolution should not need input()")

    monkeypatch.setattr("builtins.input", explode)

    settings = Settings(
        target_pdf=merged_line_pdf,
        output_pdf=tmp_path / "out.pdf",
        lines_dir=tmp_path / "lines",
        transcriptions_file=tmp_path / "t.txt",
        review_state_file=tmp_path / "review.json",
        debug_dir=tmp_path / "debug",
        mismatch_dir=tmp_path / "mismatches",
        font_path=tmp_path / "missing.ttf",
        min_file_size_kb=0.0,
        interactive=True,          # even so, nothing should be asked
    )
    report = run(settings)
    assert report.lines_detected == 4
    assert settings.output_pdf.exists()


def test_a_nearly_perfect_line_is_not_raised_for_review(tmp_path, merged_line_pdf, monkeypatch):
    """One stray segment in a long line should not summon a human.

    The aligner still places every other stack exactly, so the line is fine;
    only lines whose confidence falls to the review threshold are worth asking
    about.
    """
    from tibetan_text_inserter.transcriptions import save_transcriptions

    def explode(_message):
        raise AssertionError("a high-confidence line must not be raised for review")

    monkeypatch.setattr("builtins.input", explode)
    monkeypatch.setattr("tibetan_text_inserter.pipeline.open_image", lambda path: None)

    settings = Settings(
        target_pdf=merged_line_pdf,
        output_pdf=tmp_path / "out.pdf",
        lines_dir=tmp_path / "lines",
        transcriptions_file=tmp_path / "t.txt",
        review_state_file=tmp_path / "review.json",
        debug_dir=tmp_path / "debug",
        mismatch_dir=tmp_path / "mismatches",
        font_path=tmp_path / "missing.ttf",
        min_file_size_kb=0.0,
        interactive=True,
        mismatch_review_threshold=0.0,   # nothing is bad enough to ask about
    )
    save_transcriptions(settings.transcriptions_file, {"page_1_line_1": "ཀཁགངཅཆ"})
    run(settings)
