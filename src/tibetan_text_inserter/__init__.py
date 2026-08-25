"""Turn scanned Tibetan pecha PDFs into searchable PDFs.

The pipeline detects text lines in a scanned page image, crops them, aligns a
transcription against the detected ink, and injects an invisible text layer so
the resulting PDF can be searched and copied from.

See :mod:`tibetan_text_inserter.pipeline` for the top-level entry point and
:mod:`tibetan_text_inserter.cli` for the command line interface.
"""

from tibetan_text_inserter.config import Settings

__version__ = "0.2.0"

__all__ = ["Settings", "__version__"]
