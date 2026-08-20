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

    # --- Header rule ------------------------------------------------------
    # The printed rule under the running head. Span is measured against the
    # *usable* width (page minus margins). Fill -- inked columns as a fraction
    # of the row's span -- is what separates the rule from a dense text
    # headline, which tops out around 0.78.
    frame_rule_width_ratio: float = 0.5
    frame_rule_min_fill: float = 0.90
    # Only look for the rule in the top part of the page.
    frame_rule_search_fraction: float = 0.35
    # Rows skipped below the rule before body text starts.
    frame_rule_clearance: int = 5

    # --- Headline peaks ---------------------------------------------------
    # Rows are smoothed by this many samples before peaks are taken.
    profile_smoothing: int = 5
    # A headline must reach this fraction of the strongest row on the page.
    headline_peak_ratio: float = 0.22
    # Peaks closer together than this fraction of the line pitch are the same
    # headline seen twice.
    headline_min_separation: float = 0.6
    # A gap wider than this many pitches means a headline was missed.
    headline_gap_tolerance: float = 1.65
    # A recovered peak must still carry this fraction of the peak threshold,
    # so genuinely blank bands do not gain phantom lines.
    headline_recovery_ratio: float = 0.35
    # Bounds for the autocorrelation search for line pitch, and the fallback
    # used when the profile is too short to estimate one.
    line_pitch_min: int = 40
    line_pitch_max: int = 400
    line_pitch_default: int = 120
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
    # A crop with less ink than this is dirt rather than text.
    min_ink_fraction: float = 0.01
    # Resolve flagged crops from the image instead of asking a human.
    auto_resolve_outliers: bool = True
    # Only raise a line for review when this share of its stacks or fewer
    # landed on exactly the ink they predict. A line where all but one stack
    # placed perfectly does not need a human.
    mismatch_review_threshold: float = 0.75
    # Repair transcriptions whose line count exceeds the printed line count.
    reconcile_transcriptions: bool = True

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
