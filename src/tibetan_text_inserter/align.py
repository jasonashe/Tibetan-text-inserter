"""Match a transcription against the ink segments detected in a line image.

The problem
-----------
A line image yields a sequence of ink segments along the headline; the
transcription yields a sequence of Tibetan stacks.  Most stacks produce one
segment, but some produce two or three (see
:mod:`tibetan_text_inserter.tibetan`).  Placing the invisible text well means
deciding which segments belong to which stack.

Why this is a dynamic program
-----------------------------
The previous implementation walked the two sequences greedily, consuming
exactly the predicted number of segments per stack, and demanded that the
totals match exactly.  One extra speck of ink, or one headline that merged with
its neighbour, made the totals disagree -- and the *entire line* was then
abandoned in favour of stretching the whole transcription across the line's
bounding box.

Measured against tsheg anchors on the sample scan, that fallback places only
21% of stacks within half a stack-width of where they belong, against 100% for
lines that aligned exactly.  So a single bad segment anywhere in a line cost
the whole line its accuracy.

Framing the same model as a dynamic program removes the cliff.  Each stack may
consume one fewer or one more segment than predicted, at a cost, and may take
no segment at all when the image merged it with its neighbour.  The optimal
path is the one whose total cost is lowest, which means a local problem stays
local: the stacks around it keep their exact placement.

When the segmentation is perfect the zero-cost path is exactly the greedy
match, so well-behaved lines are placed identically to before.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np

from tibetan_text_inserter.tibetan import get_expected_peaks, group_tibetan_characters

Segment = tuple[int, int]

#: Cost of consuming one more or one fewer segment than the stack predicts.
DEVIATION_PENALTY = 1.0
#: Cost of a stack that gets no segment of its own, because the image merged it
#: into a neighbour. Set above DEVIATION_PENALTY so stretching an assignment is
#: preferred over dropping a stack.
SKIP_PENALTY = 1.4
#: Weight on the mismatch between a stack's observed and expected width.
WIDTH_WEIGHT = 1.0
#: Most segments a single stack may absorb.
MAX_SEGMENTS_PER_CLUSTER = 4

_INFINITE = float("inf")


@dataclass
class Placement:
    """Where one Tibetan stack goes, in line-image pixel coordinates."""

    cluster: str
    start_x: int
    end_x: int
    #: True when the stack got exactly the number of segments it predicts.
    exact: bool

    @property
    def width(self) -> int:
        return self.end_x - self.start_x


@dataclass
class Alignment:
    """The result of matching one transcription line to one line image."""

    placements: list[Placement]
    clusters: list[str]
    segments: list[Segment]
    headline_row: int
    expected_peaks: int

    @property
    def observed_peaks(self) -> int:
        return len(self.segments)

    @property
    def exact_count(self) -> int:
        return sum(1 for p in self.placements if p.exact)

    @property
    def matched(self) -> bool:
        """True when every stack got exactly its predicted segments."""
        return bool(self.placements) and self.exact_count == len(self.placements)

    @property
    def confidence(self) -> float:
        """Share of stacks placed on exactly the ink they predict (0.0-1.0)."""
        if not self.placements:
            return 0.0
        return self.exact_count / len(self.placements)

    def summary(self) -> str:
        return (
            f"expected {self.expected_peaks} peaks, found {self.observed_peaks} segments, "
            f"{self.exact_count}/{len(self.placements)} stacks placed exactly"
        )


def _expected_widths(clusters: Sequence[str], measure: Callable[[str], float] | None
                     ) -> list[float]:
    """Relative width of each stack.

    Font metrics are only a hint here: the embedded font is not the typeface
    the book was printed in, so the widths guide the width-mismatch term but
    never decide the alignment on their own.  Without a measurer, every stack
    is assumed equally wide.
    """
    if measure is None:
        return [1.0] * len(clusters)
    return [max(measure(cluster), 1e-6) for cluster in clusters]


def align_clusters(
    clusters: Sequence[str],
    segments: Sequence[Segment],
    measure_width: Callable[[str], float] | None = None,
    headline_row: int = 0,
) -> Alignment:
    """Assign ink segments to stacks, tolerating local segmentation errors."""
    clusters = list(clusters)
    segments = list(segments)
    expected_peaks = sum(get_expected_peaks(c) for c in clusters)

    if not clusters:
        return Alignment([], [], segments, headline_row, expected_peaks)

    if not segments:
        return Alignment([], clusters, [], headline_row, expected_peaks)

    widths = _expected_widths(clusters, measure_width)
    total_width = sum(widths)
    span = segments[-1][1] - segments[0][0]
    scale = span / total_width if total_width > 0 else 1.0
    mean_cluster_width = max(span / len(clusters), 1.0)

    n_clusters, n_segments = len(clusters), len(segments)

    # cost[i][j] = cheapest way to place the first i stacks over the first j
    # segments. Transitions consume 0..k segments for stack i.
    cost = np.full((n_clusters + 1, n_segments + 1), _INFINITE)
    taken = np.zeros((n_clusters + 1, n_segments + 1), dtype=int)
    cost[0][0] = 0.0

    for i in range(1, n_clusters + 1):
        peaks = get_expected_peaks(clusters[i - 1])
        expected = widths[i - 1] * scale
        limit = min(peaks + 1, MAX_SEGMENTS_PER_CLUSTER)
        for j in range(n_segments + 1):
            best, best_k = _INFINITE, 0
            for k in range(0, limit + 1):
                if k > j:
                    break
                previous = cost[i - 1][j - k]
                if previous == _INFINITE:
                    continue
                if k == 0:
                    candidate = previous + SKIP_PENALTY
                else:
                    observed = segments[j - 1][1] - segments[j - k][0]
                    candidate = (
                        previous
                        + DEVIATION_PENALTY * abs(k - peaks)
                        + WIDTH_WEIGHT * abs(observed - expected) / mean_cluster_width
                    )
                if candidate < best:
                    best, best_k = candidate, k
            if best < _INFINITE:
                cost[i][j] = best
                taken[i][j] = best_k

    if cost[n_clusters][n_segments] == _INFINITE:
        return Alignment([], clusters, segments, headline_row, expected_peaks)

    # Walk the choices back to per-stack segment ranges.
    assigned: list[tuple[int, int] | None] = [None] * n_clusters
    i, j = n_clusters, n_segments
    while i > 0:
        k = int(taken[i][j])
        assigned[i - 1] = (j - k, j) if k > 0 else None
        j -= k
        i -= 1

    placements = _to_placements(clusters, segments, assigned, mean_cluster_width)
    return Alignment(placements, clusters, segments, headline_row, expected_peaks)


def _to_placements(
    clusters: Sequence[str],
    segments: Sequence[Segment],
    assigned: Sequence[tuple[int, int] | None],
    mean_cluster_width: float,
) -> list[Placement]:
    """Turn segment assignments into pixel spans.

    A stack that took no segment is given a share of the space between its
    placed neighbours, so it still lands inside the right word rather than
    being dropped or piled on top of another stack.
    """
    spans: list[tuple[int, int] | None] = []
    for entry in assigned:
        if entry is None:
            spans.append(None)
        else:
            first, last = entry
            spans.append((segments[first][0], segments[last - 1][1]))

    placed = [i for i, span in enumerate(spans) if span is not None]
    if not placed:
        return []

    for index, span in enumerate(spans):
        if span is not None:
            continue
        before = max((i for i in placed if i < index), default=None)
        after = min((i for i in placed if i > index), default=None)
        if before is None:
            anchor = spans[after][0]
            offset = (after - index) * mean_cluster_width
            spans[index] = (int(anchor - offset), int(anchor - offset + mean_cluster_width))
        elif after is None:
            anchor = spans[before][1]
            offset = (index - before) * mean_cluster_width
            spans[index] = (int(anchor + offset - mean_cluster_width), int(anchor + offset))
        else:
            low, high = spans[before][1], spans[after][0]
            step = (high - low) / (after - before)
            start = low + step * (index - before - 1)
            spans[index] = (int(start), int(start + step))

    placements = []
    for cluster, span, entry in zip(clusters, spans, assigned):
        exact = entry is not None and (entry[1] - entry[0]) == get_expected_peaks(cluster)
        placements.append(Placement(cluster, int(span[0]), int(span[1]), exact))
    return placements


def align_text(
    text: str,
    segments: Sequence[Segment],
    measure_width: Callable[[str], float] | None = None,
    headline_row: int = 0,
) -> Alignment:
    """Convenience wrapper: group *text* into stacks, then align."""
    return align_clusters(group_tibetan_characters(text), segments, measure_width, headline_row)
