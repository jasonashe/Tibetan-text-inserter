"""Pass 1: find the text lines on a rasterised page.

The approach is projection profiling.  Rows that contain ink are grouped into
horizontal bands (one band per line of text); within each band the columns
containing ink are grouped into runs, near-touching runs are merged, and the
widest merged run becomes the line's horizontal extent.

The original implementation walked every row and every column in a Python
``for`` loop.  On a 2126x2978 page that is millions of interpreter steps per
page.  Everything here is expressed as numpy run-length operations instead,
which is where the bulk of the speedup comes from while producing byte-identical
line boxes.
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


def find_runs(mask: np.ndarray) -> np.ndarray:
    """Return the half-open ``[start, end)`` runs of True in a 1-D bool array.

    Result shape is ``(n_runs, 2)``.  An empty input yields an empty ``(0, 2)``
    array so callers can index it without special-casing.
    """
    if mask.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    # Pad with False at both ends so every run has an explicit rising and
    # falling edge, then read the edges off the first difference.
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
        # ITU-R BT.601 luma, matching the original implementation exactly.
        return np.dot(samples[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
    return samples[..., 0]


def detect_lines_in_page(
    gray: np.ndarray,
    settings: Settings,
    page_num: int = 0,
) -> list[LineBox]:
    """Detect text lines in a single grayscale page image."""
    height, width = gray.shape
    margin = settings.edge_margin

    # A page smaller than its own margins has no usable area.
    if height <= 2 * margin or width <= 2 * margin:
        return []

    is_ink = np.zeros((height, width), dtype=bool)
    inner = gray[margin : height - margin, margin : width - margin] < settings.black_threshold
    is_ink[margin : height - margin, margin : width - margin] = inner

    # --- Horizontal bands: contiguous rows that contain ink ---------------
    row_has_ink = is_ink.any(axis=1)
    bands = find_runs(row_has_ink)

    usable_width = width - 2 * margin
    frame_rule_width = max(settings.frame_rule_min_width, settings.frame_rule_width_ratio * usable_width)

    lines: list[LineBox] = []
    for band_start, band_end in bands:
        col_has_ink = is_ink[band_start:band_end, :].any(axis=0)
        ink_columns = np.flatnonzero(col_has_ink)
        if ink_columns.size == 0:
            continue

        first_col, last_col = int(ink_columns[0]), int(ink_columns[-1])

        # A wide, unbroken horizontal rule is the printed frame around the
        # text block.  Everything found above it on this page is header
        # material (running titles, folio numbers), so it is discarded.
        spans_without_break = bool(col_has_ink[first_col : last_col + 1].all())
        if spans_without_break and (last_col - first_col) > frame_rule_width:
            lines.clear()
            continue

        runs = find_runs(col_has_ink)
        if len(runs) == 0:
            continue
        widths = runs[:, 1] - runs[:, 0]
        runs = runs[widths > settings.artifact_width_limit]
        if len(runs) == 0:
            continue

        merged = merge_runs(runs, settings.max_char_gap)
        left_pos, right_pos = max(merged, key=lambda run: run[1] - run[0])

        lines.append(
            LineBox(
                start_row=int(band_start),
                end_row=int(band_end),
                left_pos=int(left_pos),
                right_pos=int(right_pos),
                page_num=page_num,
            )
        )

    for index, line in enumerate(lines, start=1):
        line.line_num = index
    return lines


def renumber_lines(lines: Sequence[LineBox]) -> list[LineBox]:
    """Reassign consecutive per-page line numbers, preserving order.

    Used after the outlier pass has split or discarded lines, so that the
    numbering the transcription refers to stays dense and gap-free.
    """
    counters: dict[int, int] = {}
    result: list[LineBox] = []
    for line in lines:
        counters[line.page_num] = counters.get(line.page_num, 0) + 1
        line.line_num = counters[line.page_num]
        result.append(line)
    return result
