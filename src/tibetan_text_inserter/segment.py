"""Pass 3a: deskew a line image and find the ink segments along its headline.

Every Tibetan stack hangs from a horizontal headline, so a thin strip sampled
along the densest row of a line image cuts through every stack in it, and the
runs of ink in that strip correspond -- mostly -- to the visual units the
transcription describes.

Matching those runs to the transcription lives in
:mod:`tibetan_text_inserter.align`.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from tibetan_text_inserter.align import Alignment, align_text
from tibetan_text_inserter.config import Settings

Segment = tuple[int, int]


def binarize(image: np.ndarray) -> np.ndarray:
    """Threshold a grayscale line image to white-ink-on-black."""
    _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    return thresh


def _peak_projection(thresh: np.ndarray, angle: float) -> float:
    """Strength of the strongest horizontal ink row after rotating by *angle*."""
    if angle == 0.0:
        return float(np.max(thresh.sum(axis=1)))
    height, width = thresh.shape
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    rotated = cv2.warpAffine(
        thresh, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0
    )
    return float(np.max(rotated.sum(axis=1)))


def _scan_angles(thresh: np.ndarray, angles) -> tuple[float, float]:
    """Return the ``(angle, peak)`` with the strongest projection."""
    best_angle, best_peak = 0.0, -1.0
    for angle in angles:
        peak = _peak_projection(thresh, float(angle))
        if peak > best_peak:
            best_peak, best_angle = peak, float(angle)
    return best_angle, best_peak


def get_best_rotation_angle(
    thresh: np.ndarray,
    min_angle: float = -3.0,
    max_angle: float = 3.0,
    step: float = 0.2,
    coarse_step: float = 0.0,
) -> float:
    """Find the rotation that makes the headline as horizontal as possible.

    A perfectly level headline concentrates all of its ink into one image row,
    which maximises that row's projection sum.  Scanning the angle range and
    keeping the strongest peak therefore straightens the line.

    With *coarse_step* > 0 the range is scanned at that coarser resolution
    first and only the neighbourhood of the winner is refined at *step*.  That
    assumes the projection curve is single-peaked; when it is not, the refined
    search can settle on a different angle than an exhaustive scan would.
    """
    if coarse_step and coarse_step > step:
        coarse_best, coarse_peak = _scan_angles(
            thresh, np.arange(min_angle, max_angle + coarse_step, coarse_step)
        )
        window = np.arange(coarse_best - coarse_step, coarse_best + coarse_step + step, step)
        window = window[(window >= min_angle) & (window <= max_angle)]
        fine_best, fine_peak = _scan_angles(thresh, window)
        return fine_best if fine_peak >= coarse_peak else coarse_best

    return _scan_angles(thresh, np.arange(min_angle, max_angle + step, step))[0]


def deskew(
    image: np.ndarray, thresh: np.ndarray, angle: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate both the grayscale and binarised image by *angle*."""
    if angle == 0.0:
        return image, thresh
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    rotated_gray = cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=255
    )
    rotated_thresh = cv2.warpAffine(
        thresh, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0
    )
    return rotated_gray, rotated_thresh


def find_headline_row(thresh: np.ndarray) -> int:
    """Index of the image row carrying the most ink."""
    return int(np.argmax(thresh.sum(axis=1)))


def find_ink_segments(
    thresh: np.ndarray, headline_row: int, window_half: int = 2
) -> list[Segment]:
    """Runs of ink in a strip centred on the headline.

    The strip bounds are clamped to the image.  Without clamping a headline
    detected in the top two rows produces a negative slice start, and numpy
    quietly returns rows from the *bottom* of the image instead -- segments
    would then be read from the wrong part of the line, with no error raised.
    """
    height, width = thresh.shape
    top = max(0, headline_row - window_half)
    bottom = min(height, headline_row + window_half + 1)
    strip = thresh[top:bottom, :]

    is_ink = strip.sum(axis=0) > 0
    # Segments are inclusive ``[start, end]`` pixel indices, matching how they
    # are used to position text.
    padded = np.concatenate(([False], is_ink, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
    return [(int(start), int(end - 1)) for start, end in edges]


def analyse_line(
    image: np.ndarray | None,
    text: str,
    settings: Settings,
    measure_width: Callable[[str], float] | None = None,
) -> Alignment:
    """Deskew a line image, find its ink segments, and align *text* to them.

    A missing image yields an empty alignment rather than an exception, so a
    single unreadable crop cannot abort a multi-hundred-page run.
    """
    if image is None or image.size == 0:
        return align_text(text, [], measure_width)

    thresh = binarize(image)
    angle = get_best_rotation_angle(
        thresh,
        min_angle=-settings.deskew_max_angle,
        max_angle=settings.deskew_max_angle,
        step=settings.deskew_step,
        coarse_step=settings.deskew_coarse_step,
    )
    _, thresh = deskew(image, thresh, angle)

    headline_row = find_headline_row(thresh)
    segments = find_ink_segments(thresh, headline_row, settings.headline_window_half)
    return align_text(text, segments, measure_width, headline_row)
