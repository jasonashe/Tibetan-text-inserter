"""Turn raw Gemini transcription dumps into a ``page_N_line_M`` mapping.

The transcriber is handed batches of page images and returns plain text.  Each
page in the dump begins with a folio number and the running title that is
printed at the top of every page; the body follows, one physical line per text
line.  This module reassembles that into the keyed mapping the inserter reads.

The original version had two problems that made it unusable on any machine but
its author's:

* it looked for line images under a hard-coded ``/Users/tegchok/...`` path and
  silently fell back to a magic constant of 19 lines per page when that failed;
* its file-ordering routine was an incomplete insertion sort that could emit
  page batches out of order, which shifts every key after the mistake.

Both are replaced here with an explicit page offset and numeric sorting.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

# The running title printed at the top of every page of this text.  It is not
# part of the body and must not become a transcription line.
DEFAULT_RUNNING_TITLE = "སྡེ་བདུན་ཡིད་ཀྱི་མུན་སེལ།"

_LEADING_NUMBER = re.compile(r"^\s*(\d+)")
_BATCH_NAME = re.compile(r"^(\d+)-(\d+)")


def batch_sort_key(path: Path) -> tuple[int, int]:
    """Order ``11-20.txt`` style batch files by their first page number.

    Sorting these as strings puts ``101-110`` before ``11-20``; the resulting
    page order is wrong in a way that is easy to miss and shifts every key
    downstream.
    """
    match = _BATCH_NAME.match(path.name)
    if not match:
        return (10**9, 0)
    return (int(match.group(1)), int(match.group(2)))


def find_batch_files(directory: Path) -> list[Path]:
    """All ``<start>-<end>.txt`` batch files in *directory*, in page order."""
    directory = Path(directory)
    batches = [p for p in directory.glob("*.txt") if _BATCH_NAME.match(p.name)]
    return sorted(batches, key=batch_sort_key)


def parse_dump(
    text: str,
    running_title: str = DEFAULT_RUNNING_TITLE,
) -> dict[int, list[str]]:
    """Split one dump into ``{page_number: [line, ...]}``.

    A page break is recognised either by a bare folio number or by the running
    title.  Everything between the page marker and the running title is header
    material and is dropped; everything after it, up to the next page marker,
    is body text.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pages: dict[int, list[str]] = {}
    current_page: int | None = None
    body: list[str] = []

    def flush() -> None:
        if current_page is not None and body:
            pages.setdefault(current_page, []).extend(body)

    index = 0
    while index < len(lines):
        line = lines[index]
        starts_with_digit = bool(_LEADING_NUMBER.match(line))

        if starts_with_digit or line == running_title:
            flush()
            body = []

            if starts_with_digit:
                current_page = int(_LEADING_NUMBER.match(line).group(1))
                index += 1
                # Skip the header block up to and including the running title.
                while index < len(lines) and lines[index] != running_title:
                    index += 1
                index += 1  # step past the running title itself
            else:
                current_page = (current_page + 1) if current_page is not None else 1
                index += 1

            # Some pages print the folio number after the running title.
            if index < len(lines):
                match = _LEADING_NUMBER.match(lines[index])
                if match:
                    current_page = int(match.group(1))
                    index += 1
            continue

        if current_page is not None:
            body.append(line)
        index += 1

    flush()
    return pages


def to_mapping(
    pages: dict[int, list[str]],
    page_offset: int = -1,
) -> dict[str, str]:
    """Convert parsed pages into ``page_N_line_M`` keys.

    *page_offset* is added to the folio number printed in the book to get the
    PDF page it lives on.  The default of -1 matches the sample data, where
    folio 2 is the first page of the scan.  Getting this wrong shifts every
    line by a page, which shows up as a collapse in the alignment rate rather
    than as an error, so it is worth checking on a few pages first.
    """
    mapping: dict[str, str] = {}
    for page_number in sorted(pages):
        target = page_number + page_offset
        if target < 1:
            log.debug("Skipping folio %d: maps to PDF page %d.", page_number, target)
            continue
        for line_index, line_text in enumerate(pages[page_number], start=1):
            mapping[f"page_{target}_line_{line_index}"] = line_text
    return mapping


def convert_directory(
    directory: Path,
    running_title: str = DEFAULT_RUNNING_TITLE,
    page_offset: int = -1,
) -> dict[str, str]:
    """Parse every batch file in *directory* into one mapping."""
    mapping: dict[str, str] = {}
    files = find_batch_files(directory)
    if not files:
        log.warning("No <start>-<end>.txt batch files found in %s.", directory)

    for path in files:
        text = path.read_text(encoding="utf-8")
        pages = parse_dump(text, running_title)
        mapping.update(to_mapping(pages, page_offset))
        log.debug("%s -> %d pages", path.name, len(pages))

    return mapping


def line_counts(mapping: dict[str, str]) -> dict[int, int]:
    """Lines per PDF page, for sanity-checking against detected line counts."""
    counts: dict[int, int] = {}
    for key in mapping:
        match = re.match(r"^page_(\d+)_line_", key)
        if match:
            page = int(match.group(1))
            counts[page] = counts.get(page, 0) + 1
    return counts
