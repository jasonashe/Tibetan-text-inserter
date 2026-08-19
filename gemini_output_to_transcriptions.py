#!/usr/bin/env python3
"""Deprecated entry point -- kept so existing habits keep working.

The converter now lives in ``tibetan_text_inserter.gemini`` and no longer
depends on a hard-coded local path.

    python gemini_output_to_transcriptions.py
        ->  tibetan-text-inserter convert gemini_output -o transcriptions.txt

Use ``--page-offset`` if the printed folio numbers do not line up with the PDF
pages, and ``tibetan-text-inserter check`` to confirm before a full run.
"""

import sys

if __name__ == "__main__":
    try:
        from tibetan_text_inserter.cli import main
    except ImportError:
        sys.exit(
            "tibetan_text_inserter is not installed.\n"
            "Install it with:  pip install -e .\n"
            "Then run:         tibetan-text-inserter convert --help"
        )

    print(
        "note: gemini_output_to_transcriptions.py is deprecated; "
        "use 'tibetan-text-inserter convert' instead.\n",
        file=sys.stderr,
    )
    sys.exit(main(["convert", "gemini_output", "-o", "transcriptions.txt", *sys.argv[1:]]))
