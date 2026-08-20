"""Pass 1: find the text lines on a rasterised page.

Tibetan is written hanging from a **headline** (dbu) -- a heavy horizontal bar
across the top of every stack.  Summing ink along each image row therefore
produces a strong, regular peak per line of text, and those peaks are the most
reliable thing on the page.  This module anchors detection to them.

Why not band the rows by "does this row contain any ink at all"?  That was the
previous approach and it is extremely fragile: one speck of dust starts a band,
and a single descender touching the next line's vowel sign merges two lines
into one.  On this project's sample scan it produced 26-49 bands per page for
pages that hold 19 lines of text.  Counting headline peaks instead gives 19-20
on the same pages.

The other thing worth exploiting is that print is *regular*: the sample scan
has a line pitch of 121 px on every page.  Estimating that pitch from the row
profile turns it into a prior that rejects spurious peaks (too close to a real
one) and recovers missed ones (a gap of about twice the pitch) -- but only
where there is genuinely ink to support a line, since a page may legitimately
contain a blank band between a prose block and a verse block.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from tibetan_text_inserter.config import Settings


@dataclass
class LineBox:
    """A detected line of text, in detection-space pixels."""

    start_row: int
    end_row: int
    left_pos: int
    right_pos: int
    page_num: int = 0
    line_num: int = 0
    #: Row of the headline this line was anchored to, relative to the page.
    headline_row: int = -1

    @property
    def height(self) -> int:
        return self.end_row - self.start_row

    @property
    def width(self) -> int:
        return self.right_pos - self.left_pos

    def to_dict(self) -> dict[str, int]:
        data = asdict(self)
        data["height"] = self.height
        data["width"] = self.width
        return data


# ---------------------------------------------------------------------------
# Small array helpers
# ---------------------------------------------------------------------------


def find_runs(mask: np.ndarray) -> np.ndarray:
    """Return the half-open ``[start, end)`` runs of True in a 1-D bool array."""
    if mask.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges.reshape(-1, 2)


def merge_runs(runs: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Merge runs separated by a gap of at most *max_gap*."""
    if len(runs) == 0:
        return []
    merged: list[tuple[int, int]] = []
    current_start, current_end = int(runs[0][0]), int(runs[0][1])
    for start, end in runs[1:]:
        start, end = int(start), int(end)
        if start - current_end <= max_gap:
            current_end = end
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


def to_grayscale(samples: np.ndarray) -> np.ndarray:
    """Convert an RGB(A) or grayscale sample array to 8-bit luma."""
    if samples.ndim == 2:
        return samples
    if samples.shape[2] >= 3:
        return np.dot(samples[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
    return samples[..., 0]


def smooth(profile: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average, used to stop pixel noise creating spurious peaks."""
    if window <= 1 or profile.size < window:
        return profile.astype(float)
    kernel = np.ones(window) / window
    return np.convolve(profile.astype(float), kernel, mode="same")


# ---------------------------------------------------------------------------
# Page furniture
# ---------------------------------------------------------------------------


def find_frame_rule(ink: np.ndarray, settings: Settings) -> int | None:
    """Row of the printed rule that separates the running head from the body.

    Telling the rule apart from a dense text headline is the tricky part: on
    the sample scan a headline reaches about 0.78 "fill" (inked columns as a
    fraction of the row's span) while the printed rule sits at 0.93-1.00, so
    fill is the discriminator rather than span.

    The span must be measured against the *usable* width, not the full page
    width -- a rule that has faded at one end still marks the header boundary,
    and measuring it against the full page silently misses it.  That single
    mistake caused a whole page's running head to be treated as a line of text.
    """
    height, width = ink.shape
    margin = settings.edge_margin
    usable = width - 2 * margin
    if usable <= 0:
        return None

    lowest = None
    for row in range(margin, int(height * settings.frame_rule_search_fraction)):
        columns = np.flatnonzero(ink[row])
        if columns.size == 0:
            continue
        span = int(columns[-1] - columns[0] + 1)
        if span < settings.frame_rule_width_ratio * usable:
            continue
        if columns.size >= settings.frame_rule_min_fill * span:
            lowest = row
    return lowest


def estimate_line_pitch(profile: np.ndarray, settings: Settings) -> int | None:
    """Dominant line spacing, from the autocorrelation of the row ink profile.

    Printed text repeats at a fixed pitch, so the profile correlates most
    strongly with itself shifted by exactly one line.  This is more robust than
    taking the median gap between detected peaks, because it does not depend on
    having found the right peaks first.
    """
    centred = profile - profile.mean()
    correlation = np.correlate(centred, centred, mode="full")[len(centred) - 1 :]
    low = settings.line_pitch_min
    high = min(settings.line_pitch_max, len(correlation) - 1)
    if high <= low:
        return None
    return int(low + np.argmax(correlation[low:high]))


# ---------------------------------------------------------------------------
# Headline peaks
# ---------------------------------------------------------------------------


def find_headline_peaks(profile: np.ndarray, pitch: int, settings: Settings) -> list[int]:
    """Rows carrying a text headline.

    Local maxima are taken strongest-first and suppressed within a fraction of
    the line pitch, so a lumpy headline contributes one peak rather than three.
    """
    if profile.size == 0 or profile.max() <= 0:
        return []

    threshold = settings.headline_peak_ratio * profile.max()
    candidates = [
        row
        for row in range(1, len(profile) - 1)
        if profile[row] >= threshold
        and profile[row] >= profile[row - 1]
        and profile[row] > profile[row + 1]
    ]

    min_separation = settings.headline_min_separation * pitch
    peaks: list[int] = []
    for row in sorted(candidates, key=lambda r: -profile[r]):
        if all(abs(row - kept) >= min_separation for kept in peaks):
            peaks.append(row)
    return sorted(peaks)


def recover_missed_peaks(
    peaks: Sequence[int], profile: np.ndarray, pitch: int, settings: Settings
) -> list[int]:
    """Insert peaks where the spacing implies a line was missed.

    A gap of roughly twice the pitch means a headline was too faint to clear
    the threshold.  A peak is only inserted where the profile actually shows
    ink, because a page may hold a genuine blank band -- the sample scan's
    first page has one between its prose and its verse -- and inventing a line
    there would place text over nothing.
    """
    if len(peaks) < 2:
        return list(peaks)

    threshold = settings.headline_peak_ratio * profile.max()
    recovered = list(peaks)

    for left, right in zip(peaks, peaks[1:]):
        distance = right - left
        if distance <= settings.headline_gap_tolerance * pitch:
            continue
        missing = int(round(distance / pitch)) - 1
        for index in range(1, missing + 1):
            guess = left + int(round(distance * index / (missing + 1)))
            low = max(0, guess - int(0.3 * pitch))
            high = min(len(profile), guess + int(0.3 * pitch))
            if high <= low:
                continue
            local = int(low + np.argmax(profile[low:high]))
            if profile[local] >= settings.headline_recovery_ratio * threshold:
                recovered.append(local)

    return sorted(recovered)


def _line_bounds(peaks: Sequence[int], profile: np.ndarray, pitch: int, top: int, bottom: int
                 ) -> list[tuple[int, int]]:
    """Row range owned by each headline peak.

    Consecutive lines are split at the profile *minimum* between their
    headlines. That puts the cut at the thinnest point, so two lines whose
    descenders and vowel signs touch are still separated -- which is what makes
    merged lines resolve automatically instead of needing a human to split them.
    """
    dividers = [
        int(left + 1 + np.argmin(profile[left + 1 : right]))
        for left, right in zip(peaks, peaks[1:])
    ]
    bounds = []
    for index, peak in enumerate(peaks):
        upper = dividers[index - 1] if index > 0 else max(top, peak - int(0.55 * pitch))
        lower = dividers[index] if index < len(dividers) else min(bottom, peak + int(0.75 * pitch))
        bounds.append((upper, lower))
    return bounds


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect_lines_in_page(
    gray: np.ndarray,
    settings: Settings,
    page_num: int = 0,
) -> list[LineBox]:
    """Detect the text lines on a single grayscale page image."""
    height, width = gray.shape
    margin = settings.edge_margin
    if height <= 2 * margin or width <= 2 * margin:
        return []

    ink = np.zeros((height, width), dtype=bool)
    ink[margin : height - margin, margin : width - margin] = (
        gray[margin : height - margin, margin : width - margin] < settings.black_threshold
    )

    # Everything above the printed rule is a running head, not body text.
    rule_row = find_frame_rule(ink, settings)
    top = rule_row + settings.frame_rule_clearance if rule_row is not None else margin
    bottom = height - margin

    profile = ink.sum(axis=1).astype(float)
    profile[:top] = 0.0
    profile = smooth(profile, settings.profile_smoothing)
    if profile.max() <= 0:
        return []

    pitch = estimate_line_pitch(profile[top:], settings) or settings.line_pitch_default
    peaks = find_headline_peaks(profile, pitch, settings)
    peaks = recover_missed_peaks(peaks, profile, pitch, settings)
    if not peaks:
        return []

    lines: list[LineBox] = []
    for peak, (upper, lower) in zip(peaks, _line_bounds(peaks, profile, pitch, top, bottom)):
        band = ink[upper:lower]
        rows_with_ink = np.flatnonzero(band.any(axis=1))
        if rows_with_ink.size == 0:
            continue
        start_row = upper + int(rows_with_ink[0])
        end_row = upper + int(rows_with_ink[-1]) + 1

        left, right = _horizontal_extent(ink[start_row:end_row], settings)
        if left is None:
            continue

        lines.append(
            LineBox(
                start_row=start_row,
                end_row=end_row,
                left_pos=left,
                right_pos=right,
                page_num=page_num,
                headline_row=peak,
            )
        )

    for index, line in enumerate(lines, start=1):
        line.line_num = index
    return lines


def _horizontal_extent(band: np.ndarray, settings: Settings) -> tuple[int | None, int | None]:
    """Left and right edge of the text in a line band.

    Narrow runs are discarded as speckle and near-touching runs are merged, so
    that a fleck in the margin does not stretch the line's box across the page.
    """
    columns = band.any(axis=0)
    runs = find_runs(columns)
    if len(runs) == 0:
        return None, None
    widths = runs[:, 1] - runs[:, 0]
    runs = runs[widths > settings.artifact_width_limit]
    if len(runs) == 0:
        return None, None
    merged = merge_runs(runs, settings.max_char_gap)
    left, right = max(merged, key=lambda run: run[1] - run[0])
    return int(left), int(right)


def renumber_lines(lines: Sequence[LineBox]) -> list[LineBox]:
    """Reassign consecutive per-page line numbers, preserving order."""
    counters: dict[int, int] = {}
    result: list[LineBox] = []
    for line in lines:
        counters[line.page_num] = counters.get(line.page_num, 0) + 1
        line.line_num = counters[line.page_num]
        result.append(line)
    return result
