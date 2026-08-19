"""Central configuration for the pipeline.

Every tunable that used to live as a module-level constant in the two original
scripts is collected here.  The two scripts had drifted apart (most visibly
``EDGE_MARGIN``, 100 in one and 250 in the other, which changed how many lines
were detected), so a single source of truth removes a whole class of
"why did I get different output?" surprises.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# The page is rasterised at this multiple of its PDF point size.  Detection
# works in pixel space and the results are divided by this factor to get back
# to PDF points, so it must be applied consistently in both directions.
DEFAULT_RENDER_SCALE = 2.0


@dataclass
class Settings:
    """All tunables for a single run of the pipeline."""

    # --- Paths ------------------------------------------------------------
    target_pdf: Path = Path("to_scan.pdf")
    output_pdf: Path = Path("output_searchable.pdf")
    lines_dir: Path = Path("extracted_lines")
    transcriptions_file: Path = Path("transcriptions.txt")
    review_state_file: Path = Path("review_progress.json")
    debug_dir: Path = Path("debug_images")
    mismatch_dir: Path = Path("mismatches")
    font_path: Path = Path("TibetanFont.ttf")

    # --- Rasterisation ----------------------------------------------------
    render_scale: float = DEFAULT_RENDER_SCALE

    # --- Line detection (pass 1) -----------------------------------------
    # Pixels darker than this count as ink.
    black_threshold: int = 220
    # Ignore this many pixels around the page border; scanned pecha pages have
    # noisy edges and often a printed frame.
    edge_margin: int = 100
    # Horizontal ink runs narrower than this are speckle, not glyphs.
    artifact_width_limit: int = 10
    # Runs separated by less than this are merged into one line.
    max_char_gap: int = 100
    # A solid horizontal rule at least this wide (as a fraction of the usable
    # page width) is treated as the top border of the text frame: everything
    # detected above it on that page is discarded as header material.
    frame_rule_width_ratio: float = 0.4
    frame_rule_min_width: int = 200
    # Extra pixels added to the right edge of each crop, so that the final
    # glyph's right-hand ornament is not clipped.
    crop_right_padding: int = 25

    # --- Deskew / segmentation (pass 3) ----------------------------------
    deskew_max_angle: float = 3.0
    deskew_step: float = 0.2
    # Optional two-stage angle search: scan at this coarse step first, then
    # refine at ``deskew_step`` around the winner.  Roughly 1.6x faster, at the
    # cost of picking a slightly different angle when the projection curve has
    # more than one local maximum.  0 disables it (exhaustive search, default).
    deskew_coarse_step: float = 0.0
    # Half-height of the horizontal strip sampled around the headline row.
    headline_window_half: int = 2

    # --- Outlier detection ------------------------------------------------
    outlier_multiplier: float = 2.0
    min_file_size_kb: float = 5.0
    height_outlier_multiplier: float = 1.7

    # --- Behaviour --------------------------------------------------------
    # When false, the pipeline never calls input(); anomalies and mismatches
    # take their documented default action instead.  This is what makes the
    # tool usable from a script, a cron job or CI.
    interactive: bool = False
    # Write per-line diagnostic images for successful alignments.
    write_debug_images: bool = False
    # Insert an extra invisible text stream so that searches for a phrase
    # broken across a line ending still succeed.
    search_layer: bool = True
    # "page"     -- one stream per page, holding that page's text.  Search hits
    #               land on the page the text is actually printed on.
    # "document" -- a single stream on page 1 holding the entire book.  Also
    #               matches phrases spanning a page break, but every hit is
    #               reported on page 1.
    search_layer_scope: str = "page"
    # Reuse an existing lines_dir instead of re-cropping.
    reuse_lines: bool = False

    # --- Derived ----------------------------------------------------------
    _font_key: str = field(default="F0", init=False, repr=False)

    # ------------------------------------------------------------------
    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a copy with the given fields replaced.

        ``None`` values are ignored, which lets argparse defaults of ``None``
        mean "leave this setting alone".
        """
        known = {f.name for f in fields(self) if f.init}
        current = {name: getattr(self, name) for name in known}
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in known:
                raise TypeError(f"Unknown setting: {key!r}")
            current[key] = value
        return Settings(**current)

    def ensure_directories(self) -> None:
        """Create the directories the pipeline writes into."""
        for directory in (self.debug_dir, self.mismatch_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def px_to_pt(self, pixels: float) -> float:
        """Convert a detection-space pixel measurement to PDF points."""
        return pixels / self.render_scale
