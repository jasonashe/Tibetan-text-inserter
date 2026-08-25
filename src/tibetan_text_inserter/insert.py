"""Pass 3b: write the invisible text layer into the PDF.

Nothing here changes what the page looks like.  Every insertion uses PDF text
render mode 3 ("neither fill nor stroke"), so the glyphs are present in the
content stream -- and therefore in the viewer's text index, in copy-paste and
in ``pdftotext`` -- while remaining completely transparent over the scan.

Two placement strategies:

Each Tibetan stack is drawn over the span
:mod:`tibetan_text_inserter.align` assigned to it, so selecting a word in a
viewer highlights the matching part of the image.  Stacks the aligner could
not match exactly are interpolated between their placed neighbours rather than
triggering a whole-line fallback.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import fitz

from tibetan_text_inserter.align import Alignment
from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.detect import LineBox
from tibetan_text_inserter.transcriptions import line_key

log = logging.getLogger(__name__)

CUSTOM_FONT_KEY = "F0"
FALLBACK_FONT_KEY = "helv"

# Glyph advance below which a stretch factor cannot be computed.
_MIN_WIDTH = 1e-6


class FontHandle:
    """A font plus the name it is registered under inside the PDF."""

    def __init__(self, font: fitz.Font, key: str, path: Path | None):
        self.font = font
        self.key = key
        self.path = path
        self._registered_pages: set = set()

    @classmethod
    def load(cls, font_path: Path | None) -> FontHandle:
        """Load the Tibetan font, falling back to Helvetica with a warning.

        The fallback keeps the pipeline running, but Helvetica has no Tibetan
        glyphs: the text layer will be searchable only for whatever the viewer
        maps the code points to, and copy-paste fidelity suffers.
        """
        if font_path and Path(font_path).exists():
            return cls(fitz.Font(fontfile=str(font_path)), CUSTOM_FONT_KEY, Path(font_path))
        log.warning(
            "No Tibetan font at %s -- falling back to Helvetica. Complex scripts "
            "will not copy or search correctly.",
            font_path,
        )
        return cls(fitz.Font(fontname=FALLBACK_FONT_KEY), FALLBACK_FONT_KEY, None)

    def register(self, page: fitz.Page) -> None:
        """Make the font available on *page* (idempotent, once per page)."""
        if self.key != CUSTOM_FONT_KEY or self.path is None:
            return
        if page.number in self._registered_pages:
            return
        page.insert_font(fontname=self.key, fontfile=str(self.path))
        self._registered_pages.add(page.number)

    def measure(self, text: str, fontsize: float = 100.0) -> float:
        """Advance width of *text*, used as a weak hint by the aligner."""
        return self.font.text_length(text, fontsize=fontsize)

    def baseline_offset(self, box_height: float) -> float:
        """Distance from the top of a line box down to the text baseline."""
        span = self.font.ascender - self.font.descender
        if span == 0:
            return box_height * 0.8
        return box_height * (self.font.ascender / span)


def _insert_stretched(
    page: fitz.Page,
    text: str,
    origin: fitz.Point,
    target_width: float,
    fontsize: float,
    font: FontHandle,
) -> bool:
    """Draw *text* invisibly at *origin*, scaled horizontally to *target_width*.

    Returns False when the text cannot be placed meaningfully -- a glyph run of
    zero natural width, or a target box of zero width.  Scaling by zero would
    collapse the text matrix and can make the run undiscoverable, so those are
    skipped rather than emitted.
    """
    natural_width = font.font.text_length(text, fontsize=fontsize)
    if natural_width <= _MIN_WIDTH or target_width <= _MIN_WIDTH:
        return False

    scale = target_width / natural_width
    page.insert_text(
        origin,
        text,
        fontsize=fontsize,
        fontname=font.key,
        render_mode=3,
        morph=(origin, fitz.Matrix(scale, 1.0)),
    )
    return True


def insert_line_text(
    page: fitz.Page,
    line: LineBox,
    text: str,
    alignment: Alignment,
    font: FontHandle,
    settings: Settings,
) -> float:
    """Insert one line's text. Returns the alignment confidence (0.0-1.0).

    Every stack is drawn over the span the aligner gave it. There is no longer
    a separate whole-line fallback: a stack the aligner could not match exactly
    is interpolated between its neighbours, which keeps it inside the right
    word instead of pushing the entire line onto a uniform stretch.
    """
    font.register(page)

    top = settings.px_to_pt(line.start_row)
    bottom = settings.px_to_pt(line.end_row)
    box_height = bottom - top
    baseline_y = top + font.baseline_offset(box_height)

    if not alignment.placements:
        # Nothing could be located at all (no ink, or no transcription); fall
        # back to spreading the text across the line's box so that it is at
        # least searchable.
        x0 = settings.px_to_pt(line.left_pos)
        x1 = settings.px_to_pt(line.right_pos + settings.crop_right_padding)
        origin = fitz.Point(x0, baseline_y)
        _insert_stretched(page, text, origin, x1 - x0, box_height, font)
        return 0.0

    for placement in alignment.placements:
        x0 = settings.px_to_pt(line.left_pos + placement.start_x)
        x1 = settings.px_to_pt(line.left_pos + placement.end_x)
        origin = fitz.Point(x0, baseline_y)
        _insert_stretched(page, placement.cluster, origin, x1 - x0, box_height, font)

    return alignment.confidence


# ---------------------------------------------------------------------------
# Search layer
# ---------------------------------------------------------------------------
# A phrase that straddles a line ending is stored by the viewer as two separate
# tokens, so searching for it fails even though both halves are present.  Soft
# hyphens do not help: viewers strip them before building the text index.
#
# The fix is an additional invisible run holding the text joined back together
# with no line boundaries inside it.  It is anchored to a 1x1 pt box in the
# page corner and squashed horizontally, so it occupies effectively no space
# and -- being render mode 3 -- draws nothing.  Because it is a single text
# object, the viewer indexes it as one contiguous character run.


def _anchor_rect(page: fitz.Page) -> fitz.Point:
    """A point just inside the page's top-left corner.

    Text outside the MediaBox may be clipped away by some viewers before it
    reaches the text index, so the anchor stays safely inside the page.
    """
    return fitz.Point(page.rect.x0 + 1.0, page.rect.y0 + 2.0)


def _insert_stream(page: fitz.Page, text: str, font: FontHandle) -> None:
    font.register(page)
    origin = _anchor_rect(page)
    page.insert_text(
        origin,
        text,
        fontsize=0.1,
        fontname=font.key,
        render_mode=3,
        morph=(origin, fitz.Matrix(0.01, 1.0)),
    )


def resolve_text(
    key: str,
    transcriptions: Mapping[str, str],
    review_state: Mapping[str, dict],
) -> str | None:
    """The effective text for a line, honouring any edit made during review."""
    if key not in transcriptions:
        return None
    text = transcriptions[key]
    decision = review_state.get(key)
    if decision and decision.get("action") == "edit" and decision.get("new_text"):
        text = decision["new_text"]
    # Soft hyphens were used by an earlier attempt at cross-line search; they
    # are noise for the index now.
    return text.replace("\xad", "")


def insert_search_layer(
    doc: fitz.Document,
    lines: Sequence[LineBox],
    transcriptions: Mapping[str, str],
    review_state: Mapping[str, dict],
    font: FontHandle,
    scope: str = "page",
) -> int:
    """Insert the continuous-text search layer.

    Returns the number of characters inserted.  With ``scope="page"`` each page
    gets its own stream, so a hit lands on the page that actually shows the
    text.  With ``scope="document"`` the whole book goes onto page 1, which
    also catches phrases spanning a page break at the cost of every hit being
    reported on page 1.
    """
    if doc.page_count == 0:
        log.warning("Document has no pages; search layer skipped.")
        return 0

    by_page: dict[int, list[str]] = {}
    for line in lines:
        text = resolve_text(line_key(line.page_num, line.line_num), transcriptions, review_state)
        if text:
            by_page.setdefault(line.page_num, []).append(text)

    if not by_page:
        log.warning("No transcriptions available; search layer skipped.")
        return 0

    if scope == "document":
        combined = " ".join(" ".join(by_page[p]) for p in sorted(by_page))
        _insert_stream(doc[0], combined, font)
        log.info("Search layer: %d characters on page 1 (document scope).", len(combined))
        return len(combined)

    if scope != "page":
        raise ValueError(f"Unknown search layer scope: {scope!r} (expected 'page' or 'document')")

    total = 0
    for page_num in sorted(by_page):
        if page_num >= doc.page_count:
            continue
        combined = " ".join(by_page[page_num])
        _insert_stream(doc[page_num], combined, font)
        total += len(combined)
    log.info("Search layer: %d characters across %d pages (page scope).", total, len(by_page))
    return total
