"""Pass 3a: deskew a line image, find its ink segments, align the transcription.

Every Tibetan stack hangs from a horizontal headline.  Sampling a thin strip
along the densest row of a line image therefore cuts through every stack, and
the resulting runs of ink correspond (mostly) one-to-one with the visual units
the transcription describes.  :mod:`tibetan_text_inserter.tibetan` predicts how
many runs each unit should produce; if prediction and observation agree, every
stack can be given its own x-position.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.tibetan import get_expected_peaks, group_tibetan_characters

Segment = tuple[int, int]


@dataclass
class Alignment:
    """Outcome of matching a transcription against a line's ink."""

    matched: bool
    #: ``(cluster, start_x, end_x)`` in line-image pixel coordinates.
    positions: list[tuple[str, int, int]]
    clusters: list[str]
    segments: list[Segment]
    headline_row: int
    expected_peaks: int

    @property
    def observed_peaks(self) -> int:
        return len(self.segments)

    def summary(self) -> str:
        return f"Expected: {self.expected_peaks} peaks | Detected: {self.observed_peaks} segments"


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


def evaluate_alignment(
    text: str,
    segments: Sequence[Segment],
    headline_row: int = 0,
) -> Alignment:
    """Walk the transcription's stacks across the observed ink segments.

    Alignment succeeds only when the stacks consume every segment exactly:
    running out of segments early, or having segments left over, both mean the
    transcription and the image disagree about this line.
    """
    clusters = group_tibetan_characters(text)
    expected = sum(get_expected_peaks(c) for c in clusters)

    positions: list[tuple[str, int, int]] = []
    index = 0
    matched = True

    for cluster in clusters:
        peaks = get_expected_peaks(cluster)
        if index + peaks > len(segments):
            matched = False
            break
        assigned = segments[index : index + peaks]
        index += peaks
        positions.append((cluster, assigned[0][0], assigned[-1][1]))

    if index != len(segments):
        matched = False

    return Alignment(
        matched=matched,
        positions=positions,
        clusters=clusters,
        segments=list(segments),
        headline_row=headline_row,
        expected_peaks=expected,
    )


def analyse_line(
    image: np.ndarray | None,
    text: str,
    settings: Settings,
) -> Alignment:
    """Full analysis of one line image against its transcription.

    A missing image yields an unmatched alignment rather than an exception, so
    a single unreadable crop cannot abort a multi-hundred-page run.
    """
    if image is None or image.size == 0:
        clusters = group_tibetan_characters(text)
        return Alignment(
            matched=False,
            positions=[],
            clusters=clusters,
            segments=[],
            headline_row=0,
            expected_peaks=sum(get_expected_peaks(c) for c in clusters),
        )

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
    return evaluate_alignment(text, segments, headline_row)
