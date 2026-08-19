"""Persisted human decisions, and the prompts that collect them.

Two kinds of decision are recorded:

``outliers``
    what to do with a line crop whose geometry looks wrong (keep / discard /
    split into N).

``mismatches``
    what to do with a line whose transcription does not line up with the
    detected ink (accept the fallback placement, or supply corrected text).

Both are written to one JSON file after *every* answer.  The original code only
saved when the user chose "Save & Quit", so a run that went all the way to the
end threw away every decision made along the way and asked the same questions
again on the next run.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class ReviewState:
    """Decisions from previous runs, saved as they are made."""

    def __init__(self, path: Path, data: dict[str, Any] | None = None):
        self.path = Path(path)
        data = data or {}
        # Older files were a flat {line_key: decision} map of mismatch
        # decisions.  Read them as such so existing progress is not lost.
        if data and not {"mismatches", "outliers"} & set(data):
            data = {"mismatches": data, "outliers": {}}
        self.mismatches: dict[str, dict] = data.get("mismatches", {})
        self.outliers: dict[str, dict] = data.get("outliers", {})

    @classmethod
    def load(cls, path: Path) -> ReviewState:
        path = Path(path)
        if not path.exists():
            return cls(path)
        try:
            with path.open("r", encoding="utf-8") as handle:
                return cls(path, json.load(handle))
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Could not read review state %s (%s); starting fresh.", path, exc)
            return cls(path)

    def save(self) -> None:
        payload = {"mismatches": self.mismatches, "outliers": self.outliers}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        # Atomic replace, so an interrupted write cannot leave a truncated file
        # that would lose every earlier decision.
        os.replace(tmp, self.path)

    def record_mismatch(self, key: str, decision: dict) -> None:
        self.mismatches[key] = decision
        self.save()

    def record_outlier(self, key: str, decision: dict) -> None:
        self.outliers[key] = decision
        self.save()

    def __len__(self) -> int:
        return len(self.mismatches) + len(self.outliers)


def open_image(path: Path) -> None:
    """Show an image in the OS default viewer, best-effort.

    Headless machines have no viewer; that is normal and must not stop a run,
    so every failure is logged and swallowed.
    """
    path = Path(path)
    try:
        system = platform.system()
        if system == "Windows":
            os.startfile(str(path.resolve()))  # type: ignore[attr-defined]
        elif system == "Darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except (OSError, AttributeError) as exc:
        log.debug("Could not open %s in a viewer: %s", path, exc)


class QuitReview(Exception):
    """Raised when the operator asks to stop and save."""


def prompt(message: str) -> str | None:
    """Read one answer, or None when there is no interactive input.

    Returning None instead of letting EOFError escape is what allows the same
    code path to run under cron, CI or a pipe: callers treat None as "use the
    default action".
    """
    try:
        return input(message).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
