"""Reconcile the number of detected lines with the number transcribed.

When a page's two counts disagree, something is wrong -- but not necessarily
with the detector.  On this project's own sample scan, page 6 holds 19 physical
lines while the transcription lists 20, because the transcriber broke one
printed line in two.  Splitting a correctly detected line to force the counts
to agree would have made the output worse, not better.

So neither side is trusted by default.  Each explanation leaves a different
fingerprint, and this module looks for it:

*A transcription with a spurious break* leaves an unusually short line next to
its other half.  Tibetan lines in a printed pecha are justified to a common
width, so a line at a fraction of the page's median length is an anomaly, and
merging it with its neighbour restores a normal length.

*A genuinely merged pair of printed lines* leaves a detected line that is much
taller than its neighbours and contains two headline peaks. That is handled in
:mod:`tibetan_text_inserter.outliers`, where the evidence lives.

Where neither fingerprint is present the counts are left alone and the
disagreement is reported, because guessing would silently misplace text.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from tibetan_text_inserter.transcriptions import parse_key

log = logging.getLogger(__name__)

#: A transcription line shorter than this fraction of the page median is a
#: candidate for having been split off its neighbour.
SHORT_LINE_RATIO = 0.55


@dataclass
class Reconciliation:
    """Outcome of comparing detected and transcribed line counts."""

    transcriptions: dict
    merged: int = 0
    unresolved_pages: list = field(default_factory=list)

    def note(self) -> str:
        parts = []
        if self.merged:
            parts.append(f"merged {self.merged} spuriously split transcription line(s)")
        if self.unresolved_pages:
            pages = ", ".join(str(p) for p in self.unresolved_pages)
            parts.append(f"line counts still disagree on page(s) {pages}")
        return "; ".join(parts)


def _page_lines(transcriptions: Mapping[str, str]) -> dict:
    """Group transcription keys by page, in line order."""
    pages: dict = {}
    for key in transcriptions:
        try:
            page, line = parse_key(key)
        except ValueError:
            continue
        pages.setdefault(page + 1, []).append((line, key))
    for page in pages:
        pages[page].sort()
    return pages


def _merge_shortest(entries: list, texts: Mapping[str, str], surplus: int) -> list:
    """Merge the *surplus* shortest lines into whichever neighbour is shorter.

    Merging into the shorter neighbour keeps the result closest to the page's
    common line length, which is what a correctly transcribed line looks like.
    """
    values = [texts[key] for _, key in entries]
    if len(values) < 2:
        return values

    median = statistics.median(len(v) for v in values)
    for _ in range(surplus):
        if len(values) < 2:
            break
        index = min(range(len(values)), key=lambda i: len(values[i]))
        if len(values[index]) > SHORT_LINE_RATIO * median:
            break  # nothing looks like a stray fragment; stop guessing
        if index == 0:
            target = 1
        elif index == len(values) - 1:
            target = index - 1
        else:
            target = index - 1 if len(values[index - 1]) <= len(values[index + 1]) else index + 1
        low, high = min(index, target), max(index, target)
        values[low] = values[low] + values[high]
        del values[high]
    return values


def reconcile_pages(
    transcriptions: Mapping[str, str],
    detected_counts: Mapping[int, int],
) -> Reconciliation:
    """Fix transcriptions whose line count exceeds the physical line count.

    Only the "too many transcribed lines" direction is repaired here, and only
    when a short fragment makes a spurious break the likely cause.  The other
    direction means a printed line was missed or merged, which is a detection
    question and is answered from the image, not from the text.
    """
    result = dict(transcriptions)
    pages = _page_lines(transcriptions)
    merged_total = 0
    unresolved = []

    for page, entries in sorted(pages.items()):
        detected = detected_counts.get(page)
        if detected is None or detected == len(entries):
            continue

        if len(entries) > detected:
            surplus = len(entries) - detected
            values = _merge_shortest(entries, transcriptions, surplus)
            if len(values) == detected:
                for _, key in entries:
                    result.pop(key, None)
                for index, text in enumerate(values, start=1):
                    result[f"page_{page}_line_{index}"] = text
                merged_total += surplus
                log.info(
                    "Page %d: merged %d short transcription line(s) to match %d printed lines.",
                    page, surplus, detected,
                )
                continue

        unresolved.append(page)
        log.warning(
            "Page %d: %d printed lines but %d transcribed; leaving as-is.",
            page, detected, len(entries),
        )

    return Reconciliation(result, merged_total, unresolved)


def detected_counts(lines: Sequence) -> dict:
    """Count detected lines per 1-based page number."""
    counts: dict = {}
    for line in lines:
        counts[line.page_num + 1] = counts.get(line.page_num + 1, 0) + 1
    return counts
