"""Reading and writing the ``page_N_line_M -> text`` mapping.

The repository grew three incompatible spellings of the same idea:

* ``transcriptions.txt``          -- ``page_1_line_1|text``  (read by the inserters)
* ``processed_transcriptions.txt`` -- ``page_1_line_1:text``  (produced elsewhere)
* ``final_transcriptions_file``    -- no extension, pipe separated

Nothing lined up, so the converter's output could not be fed to the inserter
without a manual rename.  The loader below accepts either separator and the
writer emits one canonical format, which makes all three interchangeable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

# ``|`` is the canonical separator.  ``:`` is accepted on read because an
# earlier version of the converter emitted it.  Tibetan text contains neither.
SEPARATORS = ("|", ":")
CANONICAL_SEPARATOR = "|"

_KEY_RE = re.compile(r"^page_(\d+)_line_(\d+)$")


def line_key(page_num: int, line_num: int) -> str:
    """Build the mapping key for a 0-based page index and 1-based line number."""
    return f"page_{page_num + 1}_line_{line_num}"


def parse_key(key: str) -> tuple[int, int]:
    """Inverse of :func:`line_key`; returns ``(page_index, line_num)``.

    Raises ``ValueError`` for anything that is not a well-formed key.
    """
    match = _KEY_RE.match(key.strip())
    if not match:
        raise ValueError(f"Malformed transcription key: {key!r}")
    return int(match.group(1)) - 1, int(match.group(2))


def _split_entry(raw: str) -> tuple[str, str] | None:
    """Split one file line into ``(key, text)``, or None if it is not an entry."""
    for separator in SEPARATORS:
        if separator in raw:
            key, _, text = raw.partition(separator)
            key = key.strip()
            if _KEY_RE.match(key):
                return key, text.strip()
    return None


def load_transcriptions(path: str | Path) -> dict[str, str]:
    """Load a transcription mapping.

    A missing file yields an empty mapping rather than an error: the pipeline
    treats "no transcriptions yet" as a valid state where it only extracts
    line images.
    """
    path = Path(path)
    transcriptions: dict[str, str] = {}
    if not path.exists():
        return transcriptions

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            entry = _split_entry(raw)
            if entry is not None:
                transcriptions[entry[0]] = entry[1]
    return transcriptions


def save_transcriptions(path: str | Path, transcriptions: Mapping[str, str]) -> None:
    """Write *transcriptions* in the canonical pipe-separated format, in
    page-then-line order so the file reads like the book."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for key in sort_keys(transcriptions):
            handle.write(f"{key}{CANONICAL_SEPARATOR}{transcriptions[key]}\n")


def sort_keys(keys: Iterable[str]) -> list:
    """Sort transcription keys numerically by page then line.

    Plain string sorting puts ``page_10`` before ``page_2``, which silently
    scrambles reading order in the whole-document search layer.
    """

    def order(key: str) -> tuple[int, int, str]:
        try:
            page, line = parse_key(key)
        except ValueError:
            return (10**9, 10**9, key)
        return (page, line, key)

    return sorted(keys, key=order)
