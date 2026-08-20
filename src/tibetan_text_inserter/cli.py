"""Command line interface.

Subcommands
-----------
``run``      detect lines, align transcriptions, write the searchable PDF
``extract``  detect and crop line images only (what a transcriber needs)
``convert``  turn raw Gemini dumps into a transcription mapping
``check``    compare detected line counts against transcription line counts

``check`` exists because the most damaging mistake in this pipeline is a
transcription that is offset by a page or a line.  Nothing errors out -- the
text simply lands on the wrong ink, and the only visible symptom is a drop in
the share of lines that could be placed precisely.  Comparing the two line
counts side by side finds it in seconds.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from tibetan_text_inserter import __version__
from tibetan_text_inserter.config import Settings
from tibetan_text_inserter.review import QuitReview


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pdf", type=Path, dest="target_pdf", help="Input scanned PDF.")
    parser.add_argument("--lines-dir", type=Path, dest="lines_dir", help="Directory for line crops.")
    parser.add_argument("--edge-margin", type=int, dest="edge_margin",
                        help="Pixels ignored around the page border (default 100).")
    parser.add_argument("--black-threshold", type=int, dest="black_threshold",
                        help="Pixels darker than this count as ink (0-255, default 220).")
    parser.add_argument("--render-scale", type=float, dest="render_scale",
                        help="Page rasterisation scale (default 2.0).")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="Increase log verbosity (repeatable).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tibetan-text-inserter",
        description="Make scanned Tibetan pecha PDFs searchable.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- run -------------------------------------------------------------
    run_parser = subparsers.add_parser("run", help="Run the full pipeline.")
    _add_common_arguments(run_parser)
    run_parser.add_argument("--transcriptions", type=Path, dest="transcriptions_file",
                            help="Transcription mapping file.")
    run_parser.add_argument("--output", type=Path, dest="output_pdf", help="Output PDF path.")
    run_parser.add_argument("--font", type=Path, dest="font_path", help="Tibetan TTF to embed.")
    run_parser.add_argument("--interactive", action="store_true", default=None,
                            help="Ask about flagged crops that the automatic rules "
                                 "cannot resolve from the image.")
    run_parser.add_argument("--no-auto-resolve", action="store_false", default=None,
                            dest="auto_resolve_outliers",
                            help="Do not resolve flagged crops from the image; keep "
                                 "them, or ask when --interactive is set.")
    run_parser.add_argument("--no-reconcile", action="store_false", default=None,
                            dest="reconcile_transcriptions",
                            help="Do not merge transcription lines that look like a "
                                 "single printed line split in two.")
    run_parser.add_argument("--reuse-lines", action="store_true", default=None,
                            help="Reuse existing line crops instead of re-cropping.")
    run_parser.add_argument("--debug-images", action="store_true", default=None,
                            dest="write_debug_images",
                            help="Write an annotated crop for every aligned line.")
    run_parser.add_argument("--no-search-layer", action="store_false", default=None,
                            dest="search_layer",
                            help="Skip the continuous-text layer used for "
                                 "searches that span a line break.")
    run_parser.add_argument("--search-layer-scope", choices=["page", "document"], default=None,
                            dest="search_layer_scope",
                            help="'page' (default) keeps hits on the right page; "
                                 "'document' also matches across page breaks but "
                                 "reports every hit on page 1.")
    run_parser.add_argument("--review-threshold", type=float, default=None,
                            dest="mismatch_review_threshold",
                            help="With --interactive, only ask about lines whose "
                                 "alignment confidence is at or below this (default 0.75).")
    run_parser.add_argument("--deskew-coarse-step", type=float, default=None,
                            dest="deskew_coarse_step",
                            help="Enable the faster two-stage deskew search at this "
                                 "coarse step (e.g. 1.0). 0 = exhaustive (default).")

    # --- extract ---------------------------------------------------------
    extract_parser = subparsers.add_parser(
        "extract", help="Detect and crop line images only."
    )
    _add_common_arguments(extract_parser)

    # --- convert ---------------------------------------------------------
    convert_parser = subparsers.add_parser(
        "convert", help="Convert raw Gemini dumps into a transcription mapping."
    )
    convert_parser.add_argument("input_dir", type=Path, help="Directory of <start>-<end>.txt dumps.")
    convert_parser.add_argument("-o", "--output", type=Path, default=Path("transcriptions.txt"),
                                help="Where to write the mapping (default transcriptions.txt).")
    convert_parser.add_argument("--page-offset", type=int, default=-1,
                                help="Added to the printed folio number to get the PDF "
                                     "page (default -1).")
    convert_parser.add_argument("--running-title", default=None,
                                help="Header line printed on every page, dropped from the body.")
    convert_parser.add_argument("-v", "--verbose", action="count", default=0)

    # --- check -----------------------------------------------------------
    check_parser = subparsers.add_parser(
        "check", help="Compare detected line counts with transcription line counts."
    )
    _add_common_arguments(check_parser)
    check_parser.add_argument("--transcriptions", type=Path, dest="transcriptions_file",
                              help="Transcription mapping file.")

    return parser


def _settings_from(args: argparse.Namespace) -> Settings:
    known = {
        "target_pdf", "lines_dir", "edge_margin", "black_threshold", "render_scale",
        "transcriptions_file", "output_pdf", "font_path", "interactive", "reuse_lines",
        "write_debug_images", "search_layer", "search_layer_scope", "deskew_coarse_step",
        "auto_resolve_outliers", "reconcile_transcriptions", "mismatch_review_threshold",
    }
    overrides = {k: v for k, v in vars(args).items() if k in known}
    return Settings().with_overrides(**overrides)


def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def cmd_run(args: argparse.Namespace) -> int:
    from tibetan_text_inserter.pipeline import run

    settings = _settings_from(args)
    try:
        report = run(settings)
    except QuitReview:
        print("Review stopped; progress saved.")
        return 130
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(report.summary())
    if report.stacks_placed and report.stack_accuracy < 80:
        print(
            "\nnote: many stacks could not be placed on their own ink. "
            "Run 'tibetan-text-inserter check' -- a transcription offset by a "
            "page or a line is the usual cause."
        )
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    import fitz

    from tibetan_text_inserter.pipeline import RunReport, extract_lines

    settings = _settings_from(args)
    if not settings.target_pdf.exists():
        print(f"error: input PDF not found: {settings.target_pdf}", file=sys.stderr)
        return 1

    settings.ensure_directories()
    report = RunReport()
    doc = fitz.open(settings.target_pdf)
    try:
        extract_lines(doc, settings, report)
    finally:
        doc.close()

    print(f"Detected {report.lines_detected} lines across {report.pages} pages.")
    print(f"Line crops written to {settings.lines_dir}/")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from tibetan_text_inserter.gemini import DEFAULT_RUNNING_TITLE, convert_directory, line_counts
    from tibetan_text_inserter.transcriptions import save_transcriptions

    if not args.input_dir.is_dir():
        print(f"error: not a directory: {args.input_dir}", file=sys.stderr)
        return 1

    mapping = convert_directory(
        args.input_dir,
        running_title=args.running_title or DEFAULT_RUNNING_TITLE,
        page_offset=args.page_offset,
    )
    if not mapping:
        print("error: no transcriptions parsed.", file=sys.stderr)
        return 1

    save_transcriptions(args.output, mapping)
    counts = line_counts(mapping)
    print(f"Wrote {len(mapping)} lines across {len(counts)} pages to {args.output}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    import fitz

    from tibetan_text_inserter.detect import detect_lines_in_page
    from tibetan_text_inserter.gemini import line_counts
    from tibetan_text_inserter.pipeline import _page_gray
    from tibetan_text_inserter.transcriptions import load_transcriptions

    settings = _settings_from(args)
    if not settings.target_pdf.exists():
        print(f"error: input PDF not found: {settings.target_pdf}", file=sys.stderr)
        return 1

    doc = fitz.open(settings.target_pdf)
    detected: dict = {}
    try:
        for page_num in range(doc.page_count):
            gray = _page_gray(doc[page_num], settings.render_scale)
            detected[page_num + 1] = len(detect_lines_in_page(gray, settings, page_num))
            del gray
    finally:
        doc.close()

    transcribed = line_counts(load_transcriptions(settings.transcriptions_file))
    if not transcribed:
        print(f"No transcriptions found in {settings.transcriptions_file}.")
        return 1

    pages = sorted(set(detected) | set(transcribed))
    mismatches = 0
    print(f"{'page':>6}  {'detected':>8}  {'transcribed':>11}  {'delta':>6}")
    for page in pages:
        found, expected = detected.get(page, 0), transcribed.get(page, 0)
        delta = expected - found
        if delta:
            mismatches += 1
        print(f"{page:>6}  {found:>8}  {expected:>11}  {delta:>+6}" if delta
              else f"{page:>6}  {found:>8}  {expected:>11}  {'ok':>6}")

    print(f"\n{len(pages) - mismatches}/{len(pages)} pages agree.")
    if mismatches:
        print(
            "A constant delta on every page means the wrong --page-offset when "
            "converting, and must be fixed here.\n"
            "A delta on isolated pages is usually repaired during 'run': a crop "
            "holding two headlines is split, and a transcription line broken in "
            "two is merged back."
        )
    return 0 if mismatches == 0 else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(getattr(args, "verbose", 0))

    handlers = {
        "run": cmd_run,
        "extract": cmd_extract,
        "convert": cmd_convert,
        "check": cmd_check,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
