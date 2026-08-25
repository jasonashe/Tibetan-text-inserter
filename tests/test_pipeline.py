"""End-to-end tests: synthetic PDF in, searchable PDF out."""

from pathlib import Path

import fitz
import numpy as np
import pytest

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.detect import LineBox
from tibetan_text_inserter.insert import FontHandle, insert_search_layer, resolve_text
from tibetan_text_inserter.pipeline import RunReport, run
from tibetan_text_inserter.transcriptions import save_transcriptions

LINE_ROWS = ((150, 180), (250, 280), (350, 380))

# The project's Tibetan font.  Helvetica has no Tibetan glyphs, so any test
# asserting on Tibetan text round-tripping needs the real font; tests that only
# exercise the injection mechanism use Latin text and do not.
REPO_FONT = Path(__file__).resolve().parent.parent / "TibetanFont.ttf"
needs_tibetan_font = pytest.mark.skipif(
    not REPO_FONT.exists(), reason="TibetanFont.ttf not available"
)


@pytest.fixture
def tibetan(configured) -> Settings:
    configured.font_path = REPO_FONT
    return configured


@pytest.fixture
def scanned_pdf(tmp_path, make_page_fn):
    """A two-page PDF whose pages are images of dashed 'text' lines."""
    page_array = make_page_fn(line_rows=LINE_ROWS)
    png_path = tmp_path / "page.png"
    import cv2

    cv2.imwrite(str(png_path), page_array)

    doc = fitz.open()
    for _ in range(2):
        # Half the array size, so render_scale=2.0 maps back to these pixels.
        page = doc.new_page(width=400, height=300)
        page.insert_image(page.rect, filename=str(png_path))
    pdf_path = tmp_path / "scan.pdf"
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def configured(tmp_path, scanned_pdf) -> Settings:
    return Settings(
        target_pdf=scanned_pdf,
        output_pdf=tmp_path / "out.pdf",
        lines_dir=tmp_path / "lines",
        transcriptions_file=tmp_path / "transcriptions.txt",
        review_state_file=tmp_path / "review.json",
        debug_dir=tmp_path / "debug",
        mismatch_dir=tmp_path / "mismatches",
        font_path=tmp_path / "missing.ttf",
    )


def test_extract_only_writes_one_crop_per_line(configured):
    report = run(configured)
    assert report.pages == 2
    assert report.lines_detected == 6  # 3 lines x 2 pages
    assert len(list(configured.lines_dir.glob("page_*_line_*.png"))) == 6


def test_run_produces_an_output_pdf(configured):
    report = run(configured)
    assert configured.output_pdf.exists()
    assert report.output_path == configured.output_pdf


def test_run_without_transcriptions_still_succeeds(configured):
    """No transcriptions is a valid state: crops are produced, no text layer."""
    report = run(configured)
    assert report.lines_transcribed == 0
    assert configured.output_pdf.exists()


def test_run_is_non_interactive_by_default(configured, monkeypatch):
    """Regression: a run without a TTY must not raise EOFError."""
    def explode(_message):
        raise AssertionError("the pipeline must not prompt when interactive=False")

    monkeypatch.setattr("builtins.input", explode)
    run(configured)


def test_missing_input_pdf_raises_a_clear_error(configured):
    configured.target_pdf = configured.target_pdf.with_name("absent.pdf")
    with pytest.raises(FileNotFoundError):
        run(configured)


def test_text_is_injected_and_extractable(configured):
    """The whole point: text put in must come back out of the PDF."""
    save_transcriptions(
        configured.transcriptions_file,
        {f"page_{p}_line_{line}": "alpha" for p in (1, 2) for line in (1, 2, 3)},
    )
    report = run(configured)
    assert report.lines_transcribed == 6

    doc = fitz.open(configured.output_pdf)
    try:
        assert "alpha" in doc[0].get_text()
        assert "alpha" in doc[1].get_text()
    finally:
        doc.close()


@needs_tibetan_font
def test_tibetan_text_round_trips_with_the_real_font(tibetan):
    """Tibetan survives the round trip only when the Tibetan font is embedded.

    With the Helvetica fallback the same text extracts as replacement dots,
    which is why the pipeline warns loudly when the font is missing.
    """
    save_transcriptions(tibetan.transcriptions_file, {"page_1_line_1": "ཀཁག"})
    run(tibetan)

    doc = fitz.open(tibetan.output_pdf)
    try:
        assert "ཀཁག" in doc[0].get_text()
    finally:
        doc.close()


@needs_tibetan_font
def test_missing_font_mangles_tibetan(configured):
    """Documents the failure mode the font warning is about."""
    save_transcriptions(configured.transcriptions_file, {"page_1_line_1": "ཀཁག"})
    run(configured)  # configured has no usable font

    doc = fitz.open(configured.output_pdf)
    try:
        assert "ཀཁག" not in doc[0].get_text()
    finally:
        doc.close()


def test_injected_text_is_invisible(configured):
    """Text render mode 3 draws nothing, so the page must look unchanged."""
    save_transcriptions(
        configured.transcriptions_file, {"page_1_line_1": "alpha"}
    )
    before = fitz.open(configured.target_pdf)
    before_pixels = np.frombuffer(before[0].get_pixmap().samples, dtype=np.uint8).copy()
    before.close()

    run(configured)

    after = fitz.open(configured.output_pdf)
    after_pixels = np.frombuffer(after[0].get_pixmap().samples, dtype=np.uint8).copy()
    after.close()

    assert np.array_equal(before_pixels, after_pixels)


def test_search_layer_puts_hits_on_their_own_page(configured):
    """Page scope keeps a search hit on the page that shows the text."""
    save_transcriptions(
        configured.transcriptions_file,
        {"page_1_line_1": "alpha", "page_2_line_1": "bravo"},
    )
    run(configured)

    doc = fitz.open(configured.output_pdf)
    try:
        assert "bravo" in doc[1].get_text()
        assert "bravo" not in doc[0].get_text()
    finally:
        doc.close()


def test_document_scope_puts_everything_on_page_one(configured):
    """Document scope trades hit location for cross-page matching."""
    configured.search_layer_scope = "document"
    save_transcriptions(
        configured.transcriptions_file,
        {"page_1_line_1": "alpha", "page_2_line_1": "bravo"},
    )
    run(configured)

    doc = fitz.open(configured.output_pdf)
    try:
        assert "bravo" in doc[0].get_text()
    finally:
        doc.close()


def test_search_layer_can_be_disabled(configured):
    configured.search_layer = False
    save_transcriptions(configured.transcriptions_file, {"page_1_line_1": "alpha"})
    report = run(configured)
    assert report.search_layer_chars == 0


def test_unknown_search_layer_scope_is_rejected(configured):
    font = FontHandle.load(None)
    doc = fitz.open(configured.target_pdf)
    try:
        with pytest.raises(ValueError):
            insert_search_layer(
                doc,
                [LineBox(0, 10, 0, 10, page_num=0, line_num=1)],
                {"page_1_line_1": "ཀ"},
                {},
                font,
                scope="sideways",
            )
    finally:
        doc.close()


def test_search_layer_on_an_empty_document_is_skipped():
    doc = fitz.open()
    try:
        assert insert_search_layer(doc, [], {}, {}, FontHandle.load(None)) == 0
    finally:
        doc.close()


def test_reuse_lines_regenerates_a_stale_cache(configured):
    """A cache that disagrees with detection must be rebuilt, not trusted.

    Pairing transcriptions with the wrong crop is silent and corrupts the whole
    output, so a mismatch has to invalidate the cache.
    """
    run(configured)
    stale = sorted(configured.lines_dir.glob("page_*_line_*.png"))[0]
    stale.unlink()

    configured.reuse_lines = True
    report = run(configured)
    assert len(list(configured.lines_dir.glob("page_*_line_*.png"))) == 6
    assert report.lines_detected == 6


# --- report and text resolution -------------------------------------------


def test_accuracy_with_no_lines():
    assert RunReport().stack_accuracy == 0.0
    assert RunReport().line_accuracy == 0.0


def test_stack_accuracy():
    report = RunReport(stacks_placed=4, stacks_exact=3)
    assert report.stack_accuracy == 75.0


def test_line_accuracy():
    report = RunReport(lines_transcribed=4, lines_exact=2)
    assert report.line_accuracy == 50.0


def test_record_alignment_counts_exact_lines():
    from tibetan_text_inserter.align import align_text

    report = RunReport(lines_transcribed=1)
    alignment = align_text("ཀཁ", [(0, 9), (20, 29)])
    report.record_alignment(alignment, alignment.confidence)
    assert report.stacks_placed == 2
    assert report.stacks_exact == 2
    assert report.lines_exact == 1


def test_record_alignment_counts_unplaced_lines():
    from tibetan_text_inserter.align import align_text

    report = RunReport()
    report.record_alignment(align_text("ཀ", []), 0.0)
    assert report.lines_unplaced == 1
    assert report.stacks_placed == 0


def test_report_summary_mentions_the_output(tmp_path):
    report = RunReport(pages=1, output_path=tmp_path / "out.pdf")
    assert "out.pdf" in report.summary()


def test_resolve_text_prefers_a_reviewed_edit():
    text = resolve_text(
        "page_1_line_1",
        {"page_1_line_1": "original"},
        {"page_1_line_1": {"action": "edit", "new_text": "corrected"}},
    )
    assert text == "corrected"


def test_resolve_text_ignores_a_fallback_decision():
    text = resolve_text(
        "page_1_line_1", {"page_1_line_1": "original"}, {"page_1_line_1": {"action": "fallback"}}
    )
    assert text == "original"


def test_resolve_text_strips_soft_hyphens():
    assert resolve_text("page_1_line_1", {"page_1_line_1": "a\xadb"}, {}) == "ab"


def test_resolve_text_for_an_unknown_key():
    assert resolve_text("page_9_line_9", {}, {}) is None


def test_font_falls_back_to_helvetica_when_missing(tmp_path):
    font = FontHandle.load(tmp_path / "absent.ttf")
    assert font.key == "helv"


def test_baseline_offset_is_within_the_line_box(tmp_path):
    font = FontHandle.load(tmp_path / "absent.ttf")
    offset = font.baseline_offset(30.0)
    assert 0 < offset < 30.0
