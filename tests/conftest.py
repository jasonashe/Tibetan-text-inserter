"""Shared fixtures.

The synthetic page generator lets the detection tests assert exact line
geometry without depending on a checked-in scan.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tibetan_text_inserter.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        target_pdf=tmp_path / "in.pdf",
        output_pdf=tmp_path / "out.pdf",
        lines_dir=tmp_path / "lines",
        transcriptions_file=tmp_path / "transcriptions.txt",
        review_state_file=tmp_path / "review.json",
        debug_dir=tmp_path / "debug",
        mismatch_dir=tmp_path / "mismatches",
        font_path=tmp_path / "missing.ttf",
    )


def make_page(
    height: int = 600,
    width: int = 800,
    line_rows: tuple = ((150, 180), (250, 280), (350, 380)),
    ink_cols: tuple = (150, 650),
    dash: int = 40,
    gap: int = 20,
) -> np.ndarray:
    """A white page with dashed black bars standing in for lines of text.

    The bars are dashed on purpose.  A solid full-width bar is exactly what the
    detector treats as the printed frame around the text block, so solid bars
    would be discarded rather than detected as text.  Dashes with a gap smaller
    than ``max_char_gap`` merge back into one line, which is how real glyphs on
    a line behave.
    """
    page = np.full((height, width), 255, dtype=np.uint8)
    for top, bottom in line_rows:
        for left in range(ink_cols[0], ink_cols[1], dash + gap):
            right = min(left + dash, ink_cols[1])
            page[top:bottom, left:right] = 0
    return page


@pytest.fixture
def make_page_fn():
    """The synthetic page builder, as a fixture.

    Exposed this way so test modules never have to ``import tests.conftest``,
    which only resolves when the repository root happens to be on sys.path.
    """
    return make_page


@pytest.fixture
def page_image() -> np.ndarray:
    return make_page()
