"""Decide what to do with line crops whose geometry looks wrong.

Two printed lines can still end up in one crop, and a speck of dirt can produce
a crop with almost no ink in it.  Both show up as outliers against the rest of
the page.

The previous version stopped and asked a human about every one of them.  That
does not scale to a 300-page book, and most of the questions have an answer
that can be read straight off the image:

* a crop holding **two headline peaks** is two printed lines, so it is cut at
  the profile minimum between them;
* a crop with **almost no ink** is dirt, so it is dropped;
* anything else is kept.

Counting headline peaks is what makes this safe to automate. Height alone is
not evidence -- a line with many tall vowel signs is legitimately tall -- but a
second headline means a second line of text, because in Tibetan every line has
exactly one.

A human is only consulted for crops that are flagged yet show no clear
evidence either way, and only when ``--interactive`` is passed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.detect import LineBox, renumber_lines
from tibetan_text_inserter.transcriptions import line_key

log = logging.getLogger(__name__)


@dataclass
class LineMetrics:
    """Geometry and density measurements for one extracted line crop."""

    line: LineBox
    path: Path
    height: int
    width: int
    white_black_ratio: float
    file_size_kb: float

    @property
    def key(self) -> str:
        return line_key(self.line.page_num, self.line.line_num)


@dataclass
class OutlierFlags:
    """Why a line was flagged."""

    height: bool = False
    density: bool = False
    file_size: bool = False

    def __bool__(self) -> bool:
        return self.height or self.density or self.file_size

    def reasons(self) -> list[str]:
        names = []
        if self.height:
            names.append("height")
        if self.density:
            names.append("density")
        if self.file_size:
            names.append("file size")
        return names


def measure_lines(
    lines: Sequence[LineBox], settings: Settings, load_gray
) -> list[LineMetrics]:
    """Measure every extracted line crop.

    *load_gray* maps a path to a grayscale array (or None if unreadable); it is
    injected so tests can run without touching disk.
    """
    metrics: list[LineMetrics] = []
    for line in lines:
        path = settings.lines_dir / f"{line_key(line.page_num, line.line_num)}.png"
        gray = load_gray(path)
        if gray is None:
            log.warning("Could not read line crop %s; skipping its metrics.", path)
            continue
        try:
            size_kb = path.stat().st_size / 1024.0
        except OSError:
            size_kb = 0.0

        ink = gray < settings.black_threshold
        ink_count = int(ink.sum())
        blank_count = ink.size - ink_count
        metrics.append(
            LineMetrics(
                line=line,
                path=path,
                height=gray.shape[0],
                width=gray.shape[1],
                white_black_ratio=blank_count / max(1, ink_count),
                file_size_kb=size_kb,
            )
        )
    return metrics


def flag_outliers(
    metrics: Sequence[LineMetrics], settings: Settings
) -> list[tuple[LineMetrics, OutlierFlags]]:
    """Compare each line against the document-wide median and flag the odd ones."""
    if not metrics:
        return []

    heights = np.array([m.height for m in metrics], dtype=float)
    ratios = np.array([m.white_black_ratio for m in metrics], dtype=float)
    median_height = float(np.median(heights))
    median_ratio = float(np.median(ratios))
    std_ratio = float(np.std(ratios))

    log.info("Median line height: %.1f px", median_height)
    log.info("Median white/black density ratio: %.2f (sd %.2f)", median_ratio, std_ratio)

    flagged: list[tuple[LineMetrics, OutlierFlags]] = []
    for metric in metrics:
        flags = OutlierFlags(
            height=metric.height >= settings.height_outlier_multiplier * median_height,
            density=(
                std_ratio > 0
                and abs(metric.white_black_ratio - median_ratio)
                > settings.outlier_multiplier * std_ratio
            ),
            file_size=metric.file_size_kb < settings.min_file_size_kb,
        )
        if flags:
            flagged.append((metric, flags))
    return flagged


def find_split_rows(ink: np.ndarray, parts: int) -> list[int]:
    """Row indices that cut *ink* into *parts* horizontal slices.

    Each cut is placed at the emptiest row within a window around the evenly
    spaced ideal position, so it falls in the whitespace between two lines
    instead of slicing through glyphs.
    """
    height = ink.shape[0]
    if parts < 2 or height < parts * 2:
        return [0, height]

    row_ink = ink.sum(axis=1)
    cuts = [0]
    radius = max(1, int(height / (parts * 2.5)))

    for index in range(1, parts):
        ideal = int(height * index / parts)
        start = max(cuts[-1] + 1, ideal - radius)
        end = min(height - 1, ideal + radius)
        if end > start:
            cuts.append(start + int(np.argmin(row_ink[start:end])))
        else:
            cuts.append(min(max(ideal, cuts[-1] + 1), height - 1))

    cuts.append(height)
    return cuts


def apply_decisions(
    metrics: Sequence[LineMetrics],
    decisions: dict[str, dict],
    load_gray,
    settings: Settings,
) -> list[LineBox]:
    """Rebuild the line list according to the recorded decisions.

    Split lines are turned into several LineBoxes whose row ranges are offset
    from the parent, so the coordinates still refer to the original page.
    """
    result: list[LineBox] = []
    for metric in metrics:
        decision = decisions.get(metric.key, {"action": "keep"})
        action = decision.get("action", "keep")
        line = metric.line

        if action == "discard":
            continue

        if action == "split":
            parts = max(2, int(decision.get("parts", 2)))
            gray = load_gray(metric.path)
            if gray is None:
                result.append(line)
                continue
            cuts = find_split_rows(gray < settings.black_threshold, parts)
            for index in range(len(cuts) - 1):
                top, bottom = cuts[index], cuts[index + 1]
                if bottom <= top:
                    continue
                result.append(
                    LineBox(
                        start_row=line.start_row + top,
                        end_row=line.start_row + bottom,
                        left_pos=line.left_pos,
                        right_pos=line.right_pos,
                        page_num=line.page_num,
                    )
                )
            continue

        result.append(line)

    return renumber_lines(result)


def describe(metric: LineMetrics, flags: OutlierFlags, settings: Settings) -> str:
    """Human-readable explanation of why a line was flagged."""
    parts = [f"{metric.path.name}: flagged for {', '.join(flags.reasons())}"]
    if flags.height:
        parts.append(f"  height {metric.height} px")
    if flags.density:
        parts.append(f"  white/black ratio {metric.white_black_ratio:.2f}")
    if flags.file_size:
        parts.append(
            f"  file size {metric.file_size_kb:.2f} KB "
            f"(below {settings.min_file_size_kb:.1f} KB)"
        )
    return "\n".join(parts)


def parse_action(answer: str) -> dict | None:
    """Parse an operator answer like ``k``, ``discard`` or ``s 3``."""
    tokens = answer.strip().lower().split()
    if not tokens:
        return None
    command = tokens[0]
    if command in ("k", "keep"):
        return {"action": "keep"}
    if command in ("d", "discard"):
        return {"action": "discard"}
    if command in ("s", "split"):
        parts = 2
        if len(tokens) > 1 and tokens[1].isdigit():
            parts = max(2, int(tokens[1]))
        return {"action": "split", "parts": parts}
    return None


# ---------------------------------------------------------------------------
# Automatic resolution
# ---------------------------------------------------------------------------


def count_headline_peaks(gray: np.ndarray, settings: Settings) -> int:
    """How many text headlines a crop contains.

    In Tibetan every line of text hangs from exactly one headline, so this is a
    direct count of how many printed lines ended up in the crop.
    """
    from tibetan_text_inserter.detect import find_headline_peaks, smooth

    ink = gray < settings.black_threshold
    profile = smooth(ink.sum(axis=1).astype(float), settings.profile_smoothing)
    if profile.size == 0 or profile.max() <= 0:
        return 0
    pitch = max(int(gray.shape[0] * 0.6), settings.line_pitch_min)
    return len(find_headline_peaks(profile, pitch, settings))


def decide_automatically(
    metric: LineMetrics,
    flags: OutlierFlags,
    settings: Settings,
    load_gray,
) -> dict | None:
    """Resolve a flagged crop from the image alone, or None if it is unclear.

    Returning None means "no evidence either way" -- the caller keeps the line
    and, when running interactively, may ask a human.
    """
    gray = load_gray(metric.path)
    if gray is None:
        return {"action": "keep", "why": "crop unreadable"}

    ink_fraction = float((gray < settings.black_threshold).mean())
    if ink_fraction < settings.min_ink_fraction:
        return {"action": "discard", "why": f"only {ink_fraction * 100:.2f}% ink"}

    peaks = count_headline_peaks(gray, settings)
    if peaks >= 2:
        return {"action": "split", "parts": peaks, "why": f"{peaks} headlines in one crop"}

    if flags.height and peaks <= 1:
        # Tall but a single headline: a line with tall vowel signs, not two
        # lines. Keeping it is the correct call and needs no human.
        return {"action": "keep", "why": "tall, but only one headline"}

    return None
