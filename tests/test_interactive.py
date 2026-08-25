"""Tests for the interactive review paths.

These are the paths that historically crashed (EOFError on a non-TTY) or lost
work (decisions discarded on a successful run), so they are worth driving
directly with a scripted operator.
"""


import cv2
import fitz
import pytest

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.pipeline import run
from tibetan_text_inserter.review import QuitReview, ReviewState
from tibetan_text_inserter.transcriptions import save_transcriptions


@pytest.fixture
def answers(monkeypatch):
    """Script the operator's answers; fail loudly if more are requested."""
    scripted = []

    def install(*responses):
        scripted.extend(responses)
        iterator = iter(scripted)

        def fake_input(_message):
            try:
                return next(iterator)
            except StopIteration:
                raise AssertionError(
                    "the pipeline asked more questions than expected"
                ) from None

        monkeypatch.setattr("builtins.input", fake_input)
        # Never try to pop an image viewer during tests.
        monkeypatch.setattr("tibetan_text_inserter.pipeline.open_image", lambda path: None)

    return install


@pytest.fixture
def odd_page_pdf(tmp_path, make_page_fn):
    """A page whose second 'line' is twice as tall, so it gets flagged."""
    page = make_page_fn(line_rows=((150, 180), (250, 310), (380, 410), (450, 480)))
    png = tmp_path / "page.png"
    cv2.imwrite(str(png), page)

    doc = fitz.open()
    pdf_page = doc.new_page(width=400, height=300)
    pdf_page.insert_image(pdf_page.rect, filename=str(png))
    pdf = tmp_path / "scan.pdf"
    doc.save(str(pdf))
    doc.close()
    return pdf


@pytest.fixture
def interactive(tmp_path, odd_page_pdf) -> Settings:
    return Settings(
        target_pdf=odd_page_pdf,
        output_pdf=tmp_path / "out.pdf",
        lines_dir=tmp_path / "lines",
        transcriptions_file=tmp_path / "transcriptions.txt",
        review_state_file=tmp_path / "review.json",
        debug_dir=tmp_path / "debug",
        mismatch_dir=tmp_path / "mismatches",
        font_path=tmp_path / "missing.ttf",
        interactive=True,
        # Synthetic crops are only ~1.5 KB, so the real-world size threshold
        # would flag every one of them; the tall line is the intended outlier.
        min_file_size_kb=0.0,
        # These tests are about the prompts, so the automatic rules that would
        # normally answer for us are switched off.
        auto_resolve_outliers=False,
    )


def test_keeping_an_outlier_leaves_the_line_set_alone(interactive, answers):
    answers("k")
    report = run(interactive)
    assert report.outliers_resolved == 1
    assert report.lines_detected == 4


def test_discarding_an_outlier_removes_the_line(interactive, answers):
    answers("d")
    report = run(interactive)
    assert report.lines_detected == 3


def test_splitting_an_outlier_adds_a_line(interactive, answers):
    answers("s 2")
    report = run(interactive)
    assert report.lines_detected == 5


def test_invalid_answers_are_re_prompted(interactive, answers):
    answers("what?", "k")
    report = run(interactive)
    assert report.lines_detected == 4


def test_quitting_saves_progress_and_raises(interactive, answers):
    answers("q")
    with pytest.raises(QuitReview):
        run(interactive)
    assert interactive.review_state_file.exists()


def test_end_of_input_is_treated_as_quit(interactive, monkeypatch):
    """A closed stdin must stop cleanly, not raise EOFError."""
    def raise_eof(_message):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    monkeypatch.setattr("tibetan_text_inserter.pipeline.open_image", lambda path: None)
    with pytest.raises(QuitReview):
        run(interactive)


def test_decisions_are_reused_on_the_next_run(interactive, answers, monkeypatch):
    """Regression: a completed review must not ask the same question again."""
    answers("d")
    first = run(interactive)
    assert first.lines_detected == 3

    # Any further question is an error -- the decision is already on record.
    def explode(_message):
        raise AssertionError("already-answered outlier was re-asked")

    monkeypatch.setattr("builtins.input", explode)
    second = run(interactive)
    assert second.lines_detected == 3


def test_recorded_outlier_decision_is_on_disk(interactive, answers):
    answers("d")
    run(interactive)
    state = ReviewState.load(interactive.review_state_file)
    assert any(d["action"] == "discard" for d in state.outliers.values())


def test_mismatch_edit_is_recorded_and_applied(interactive, answers):
    """Correcting a line during review must persist and be used."""
    save_transcriptions(
        interactive.transcriptions_file,
        {f"page_1_line_{i}": "ཀཁགངཅ" for i in range(1, 5)},
    )
    # First answer resolves the outlier; the rest resolve mismatches.
    answers("k", *["e", "ཀ"] * 4)
    run(interactive)

    state = ReviewState.load(interactive.review_state_file)
    edits = [d for d in state.mismatches.values() if d["action"] == "edit"]
    assert edits and edits[0]["new_text"] == "ཀ"


def test_mismatch_accept_records_a_fallback(interactive, answers):
    save_transcriptions(
        interactive.transcriptions_file,
        {f"page_1_line_{i}": "ཀཁགངཅ" for i in range(1, 5)},
    )
    answers("k", *["a"] * 4)
    run(interactive)

    state = ReviewState.load(interactive.review_state_file)
    assert all(d["action"] == "fallback" for d in state.mismatches.values())
