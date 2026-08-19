#!/usr/bin/env python3
"""Deprecated entry point -- kept so existing habits keep working.

``pdf_text_inserter.py`` and ``text_inserter.py`` were two copies of the same
pipeline that had drifted apart (different edge margins, different features).
They are now one package under ``src/tibetan_text_inserter``.

    python pdf_text_inserter.py      ->  tibetan-text-inserter run --interactive

Run ``tibetan-text-inserter --help`` for the full interface.
"""

import sys

if __name__ == "__main__":
    try:
        from tibetan_text_inserter.cli import main
    except ImportError:
        sys.exit(
            "tibetan_text_inserter is not installed.\n"
            "Install it with:  pip install -e .\n"
            "Then run:         tibetan-text-inserter run --help"
        )

    print(
        "note: pdf_text_inserter.py is deprecated; "
        "use 'tibetan-text-inserter run' instead.\n",
        file=sys.stderr,
    )
    # The old script always prompted, so preserve that for anyone still
    # invoking it this way.
    sys.exit(main(["run", "--interactive", *sys.argv[1:]]))
