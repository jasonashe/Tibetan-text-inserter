"""The three-pass pipeline, from scanned PDF to searchable PDF.

1. **Detect** -- rasterise each page and find its text lines.
2. **Extract** -- crop each line to its own PNG (the unit a transcriber works
   with, and the unit alignment is measured against).
3. **Inject** -- align transcriptions to the detected ink and write an
   invisible text layer.

Between 2 and 3 there is an optional review step for lines whose geometry looks
wrong.

Memory note: pages are rasterised, used and released one at a time.  The
original kept every page's pixmap in a dict for the whole run -- about 19 MB
per page, so roughly 5.7 GB for a 300-page book -- purely so that pass 2 could
crop from them afterwards.  Interleaving detection and cropping keeps only one
page in memory at a time.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import fitz
import numpy as np

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.detect import LineBox, detect_lines_in_page, to_grayscale
from tibetan_text_inserter.insert import (
    FontHandle,
    insert_line_text,
    insert_search_layer,
    resolve_text,
)
from tibetan_text_inserter.outliers import (
    apply_decisions,
    describe,
    flag_outliers,
    measure_lines,
    parse_action,
)
from tibetan_text_inserter.review import QuitReview, ReviewState, open_image, prompt
from tibetan_text_inserter.segment import analyse_line
from tibetan_text_inserter.transcriptions import line_key, load_transcriptions

log = logging.getLogger(__name__)


@dataclass
class RunReport:
    """What happened during a run."""

    pages: int = 0
    lines_detected: int = 0
    lines_transcribed: int = 0
    strategy_a: int = 0
    strategy_b: int = 0
    missing_images: int = 0
    outliers_flagged: int = 0
    search_layer_chars: int = 0
    output_path: Path | None = None

    @property
    def alignment_rate(self) -> float:
        placed = self.strategy_a + self.strategy_b
        return (self.strategy_a / placed * 100.0) if placed else 0.0

    def summary(self) -> str:
        lines = [
            f"Pages processed       : {self.pages}",
            f"Lines detected        : {self.lines_detected}",
            f"Lines transcribed     : {self.lines_transcribed}",
            f"  precise placement   : {self.strategy_a} ({self.alignment_rate:.1f}%)",
            f"  stretched fallback  : {self.strategy_b}",
        ]
        if self.missing_images:
            lines.append(f"Missing line crops    : {self.missing_images}")
        if self.outliers_flagged:
            lines.append(f"Outliers flagged      : {self.outliers_flagged}")
        if self.search_layer_chars:
            lines.append(f"Search layer          : {self.search_layer_chars} characters")
        if self.output_path:
            lines.append(f"Output                : {self.output_path}")
        return "\n".join(lines)


def read_gray(path: Path) -> np.ndarray | None:
    """Read an image as grayscale, or None if it cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return image


def _page_gray(page: fitz.Page, scale: float) -> np.ndarray:
    """Rasterise one page to a grayscale array."""
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    samples = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
    return to_grayscale(samples)


def extract_lines(doc: fitz.Document, settings: Settings, report: RunReport) -> list[LineBox]:
    """Passes 1 and 2: detect lines and write one PNG per line."""
    settings.lines_dir.mkdir(parents=True, exist_ok=True)
    all_lines: list[LineBox] = []

    for page_num in range(doc.page_count):
        gray = _page_gray(doc[page_num], settings.render_scale)
        page_lines = detect_lines_in_page(gray, settings, page_num)

        for line in page_lines:
            right = min(gray.shape[1], line.right_pos + settings.crop_right_padding)
            crop = gray[line.start_row : line.end_row, line.left_pos : right]
            if crop.size == 0:
                continue
            path = settings.lines_dir / f"{line_key(line.page_num, line.line_num)}.png"
            cv2.imwrite(str(path), crop)

        all_lines.extend(page_lines)
        # Release the page's raster before moving on to the next one.
        del gray

    report.pages = doc.page_count
    report.lines_detected = len(all_lines)
    log.info("Detected %d lines across %d pages.", len(all_lines), doc.page_count)
    return all_lines


def review_outliers(
    lines: Sequence[LineBox],
    settings: Settings,
    state: ReviewState,
    report: RunReport,
) -> list[LineBox]:
    """Flag geometrically odd line crops and apply decisions about them."""
    metrics = measure_lines(lines, settings, read_gray)
    if not metrics:
        return list(lines)

    flagged = flag_outliers(metrics, settings)
    report.outliers_flagged = len(flagged)
    if not flagged:
        log.info("No layout anomalies detected.")
        return list(lines)

    log.info("Found %d line crops to inspect.", len(flagged))
    decisions: dict[str, dict] = dict(state.outliers)

    for index, (metric, flags) in enumerate(flagged, start=1):
        if metric.key in decisions:
            continue
        if not settings.interactive:
            # Keeping the line is the conservative default: a false positive
            # then costs nothing, whereas discarding would lose real text.
            log.info("[%s] %s -- keeping (non-interactive).", metric.key, ", ".join(flags.reasons()))
            continue

        print(f"\n--- Outlier {index} of {len(flagged)} ---")
        print(describe(metric, flags, settings))
        open_image(metric.path)

        while True:
            answer = prompt("Action -> [k]eep, [d]iscard, [s]plit N, [q]uit: ")
            if answer is None or answer.lower() in ("q", "quit"):
                raise QuitReview
            decision = parse_action(answer)
            if decision is None:
                print("Enter 'k', 'd', 's N', or 'q'.")
                continue
            decisions[metric.key] = decision
            state.record_outlier(metric.key, decision)
            break

    if not any(d.get("action", "keep") != "keep" for d in decisions.values()):
        return list(lines)

    updated = apply_decisions(metrics, decisions, read_gray, settings)
    _rewrite_crops(updated, settings)
    log.info("Line set rebuilt: %d lines after review.", len(updated))
    return updated


def _rewrite_crops(lines: Sequence[LineBox], settings: Settings, doc: fitz.Document | None = None) -> None:
    """Regenerate line crops after the line set changed.

    Old crops are removed first so that a shrinking line set cannot leave stale
    files behind that later passes would happily read as real lines.
    """
    for stale in settings.lines_dir.glob("page_*_line_*.png"):
        stale.unlink()

    doc_opened = doc is None
    if doc is None:
        doc = fitz.open(settings.target_pdf)

    try:
        by_page: dict[int, list[LineBox]] = {}
        for line in lines:
            by_page.setdefault(line.page_num, []).append(line)

        for page_num in sorted(by_page):
            gray = _page_gray(doc[page_num], settings.render_scale)
            for line in by_page[page_num]:
                right = min(gray.shape[1], line.right_pos + settings.crop_right_padding)
                crop = gray[line.start_row : line.end_row, line.left_pos : right]
                if crop.size == 0:
                    continue
                path = settings.lines_dir / f"{line_key(line.page_num, line.line_num)}.png"
                cv2.imwrite(str(path), crop)
            del gray
    finally:
        if doc_opened:
            doc.close()


def inject_text(
    doc: fitz.Document,
    lines: Sequence[LineBox],
    settings: Settings,
    state: ReviewState,
    report: RunReport,
) -> None:
    """Pass 3: align each transcription to its line and write the text layer."""
    transcriptions = load_transcriptions(settings.transcriptions_file)
    if not transcriptions:
        log.warning(
            "No transcriptions in %s; the output will have no text layer.",
            settings.transcriptions_file,
        )
        return

    font = FontHandle.load(settings.font_path)

    for line in lines:
        key = line_key(line.page_num, line.line_num)
        text = resolve_text(key, transcriptions, state.mismatches)
        if not text:
            continue
        report.lines_transcribed += 1

        image = read_gray(settings.lines_dir / f"{key}.png")
        if image is None:
            report.missing_images += 1

        alignment = analyse_line(image, text, settings)

        reviewed = False
        if not alignment.matched and image is not None and settings.interactive:
            text, alignment, reviewed = _review_mismatch(
                key, text, image, alignment, settings, state
            )

        if alignment.matched:
            if settings.write_debug_images:
                _write_debug_image(key, image, alignment, settings.debug_dir)
        elif image is not None and not reviewed:
            # Interactive review already wrote its own annotated crop.
            _write_debug_image(key, image, alignment, settings.mismatch_dir, suffix="_mismatch")

        strategy = insert_line_text(doc[line.page_num], line, text, alignment, font, settings)
        if strategy == "A":
            report.strategy_a += 1
        else:
            report.strategy_b += 1

    if settings.search_layer:
        report.search_layer_chars = insert_search_layer(
            doc,
            lines,
            transcriptions,
            state.mismatches,
            font,
            scope=settings.search_layer_scope,
        )


def _review_mismatch(key, text, image, alignment, settings: Settings, state: ReviewState):
    """Ask the operator about a line whose text does not match its ink.

    Returns ``(text, alignment, reviewed)``.  ``reviewed`` is True when this
    call wrote its own annotated crop, so the caller does not write a second
    near-identical one.
    """
    if key in state.mismatches:
        # Already answered on an earlier run; resolve_text applied any edit.
        return text, alignment, False

    path = settings.mismatch_dir / f"{key}_review.png"
    _write_debug_image(key, image, alignment, settings.mismatch_dir, suffix="_review")

    print(f"\n[!] Alignment mismatch: {key}")
    print(f"    {alignment.summary()}")
    print(f"    Text: {text}")
    open_image(path)

    while True:
        answer = prompt("    Action -> [a]ccept fallback, [e]dit text, [q]uit: ")
        if answer is None or answer.lower() in ("q", "quit"):
            raise QuitReview
        choice = answer.lower()
        if choice in ("a", "accept"):
            state.record_mismatch(key, {"action": "fallback"})
            return text, alignment, True
        if choice in ("e", "edit"):
            corrected = prompt("    Corrected text: ")
            if corrected is None:
                raise QuitReview
            state.record_mismatch(key, {"action": "edit", "new_text": corrected})
            new_alignment = analyse_line(image, corrected, settings)
            if new_alignment.matched:
                print("    [ok] Aligned; using precise placement.")
            else:
                print("    [!] Still mismatched; using stretched fallback.")
            return corrected, new_alignment, True
        print("    Enter 'a', 'e', or 'q'.")


def _write_debug_image(key, image, alignment, directory: Path, suffix: str = "_debug") -> None:
    """Save a line crop annotated with the headline and segment boundaries."""
    if image is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    height, width = image.shape
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.line(canvas, (0, alignment.headline_row), (width, alignment.headline_row), (0, 255, 0), 1)
    for start, end in alignment.segments:
        cv2.line(canvas, (start, 0), (start, height), (0, 0, 255), 1)
        cv2.line(canvas, (end, 0), (end, height), (255, 0, 0), 1)
    canvas = cv2.copyMakeBorder(canvas, 0, 30, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(
        canvas, alignment.summary(), (10, height + 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
    )
    cv2.imwrite(str(directory / f"{key}{suffix}.png"), canvas)


def run(settings: Settings) -> RunReport:
    """Run the whole pipeline and return a report."""
    if not settings.target_pdf.exists():
        raise FileNotFoundError(f"Input PDF not found: {settings.target_pdf}")

    settings.ensure_directories()
    report = RunReport()
    state = ReviewState.load(settings.review_state_file)

    doc = fitz.open(settings.target_pdf)
    try:
        if settings.reuse_lines and settings.lines_dir.exists():
            log.info("Reusing existing line crops in %s.", settings.lines_dir)
            lines = _lines_from_existing(doc, settings, report)
        else:
            lines = extract_lines(doc, settings, report)

        if not lines:
            log.warning("No text lines detected; nothing to do.")
            return report

        lines = review_outliers(lines, settings, state, report)
        report.lines_detected = len(lines)

        inject_text(doc, lines, settings, state, report)

        settings.output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(settings.output_pdf))
        report.output_path = settings.output_pdf
    except QuitReview:
        state.save()
        log.info("Review interrupted; progress saved to %s.", settings.review_state_file)
        raise
    finally:
        state.save()
        doc.close()

    return report


def _lines_from_existing(doc: fitz.Document, settings: Settings, report: RunReport) -> list[LineBox]:
    """Re-derive line boxes when reusing a cached lines_dir.

    Detection is cheap relative to the rest of the run, so the geometry is
    recomputed rather than trusted from filenames; the cached PNGs are only
    reused to skip the re-encode.  If the counts disagree the cache is stale
    and gets rebuilt, which prevents transcriptions from being paired with the
    wrong crop.
    """
    lines: list[LineBox] = []
    for page_num in range(doc.page_count):
        gray = _page_gray(doc[page_num], settings.render_scale)
        lines.extend(detect_lines_in_page(gray, settings, page_num))
        del gray

    cached = len(list(settings.lines_dir.glob("page_*_line_*.png")))
    if cached != len(lines):
        log.warning(
            "Cached crops (%d) do not match detected lines (%d); regenerating.",
            cached, len(lines),
        )
        _rewrite_crops(lines, settings, doc)

    report.pages = doc.page_count
    report.lines_detected = len(lines)
    return lines
