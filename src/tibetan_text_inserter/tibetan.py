"""Tibetan script helpers: grouping Unicode into visual clusters.

Tibetan is written as a sequence of *stacks*.  A stack starts with a base
consonant (or a punctuation mark, or a digit) and may carry subjoined letters,
vowel signs and other combining marks that sit above or below it without
advancing the writing position.  Unicode encodes those marks as separate code
points, so a naive per-character walk over the string does not correspond to
what a reader sees on the page.

Two functions here bridge that gap:

``group_tibetan_characters``
    splits a string into the stacks a reader would count.

``get_expected_peaks``
    predicts how many separate blobs of ink a stack produces when the page is
    sampled along its headline (the horizontal bar every stack hangs from).

The second is the load-bearing one.  Line detection finds ink segments along
the headline; alignment then walks the transcription stack by stack, consuming
as many segments as each stack is expected to occupy.  If the running total
matches exactly, every stack can be positioned individually (strategy A).  If
it does not, the line falls back to stretching the whole transcription across
the line's width (strategy B).
"""

from __future__ import annotations

# Unicode ranges that begin a new visual stack.
_CONSONANT_RANGE = (0x0F40, 0x0F6C)  # ཀ .. ཨ and the extended consonants
_PUNCTUATION_RANGE = (0x0F00, 0x0F14)  # ༀ, tsheg, shad, and friends
_DIGIT_RANGE = (0x0F20, 0x0F29)  # ༠ .. ༩
_BRACKET_RANGE = (0x0F3A, 0x0F3F)  # brackets and marks
_TIBETAN_BLOCK = (0x0F00, 0x0FFF)

_STANDALONE_MARK = 0x0F85  # ༅ paluta, always its own unit

# Stacks whose base consonant is written with two disconnected ink blobs along
# the headline.  These letters have a gap in the middle of their headline, so a
# column-wise scan sees two segments where a reader sees one letter.
_TWO_PEAK_BASES = frozenset("པཕཝལམས")

# Stacks that show three blobs for the same reason.
_THREE_PEAK_BASES = frozenset("ཡཨ")

# Ra-mgo (superscribed ra) over certain bases produces an extra blob.
_TWO_PEAK_PREFIXES = ("རྫ", "རྩ")


def is_cluster_start(char: str) -> bool:
    """True when *char* begins a new visual stack.

    Combining marks (vowel signs, subjoined consonants) return False: they
    attach to whatever stack precedes them.
    """
    code = ord(char)
    if _CONSONANT_RANGE[0] <= code <= _CONSONANT_RANGE[1]:
        return True
    if _PUNCTUATION_RANGE[0] <= code <= _PUNCTUATION_RANGE[1]:
        return True
    if _DIGIT_RANGE[0] <= code <= _DIGIT_RANGE[1]:
        return True
    if _BRACKET_RANGE[0] <= code <= _BRACKET_RANGE[1] or code == _STANDALONE_MARK:
        return True
    # Anything outside the Tibetan block (Latin, spaces, punctuation) stands
    # on its own.
    return not (_TIBETAN_BLOCK[0] <= code <= _TIBETAN_BLOCK[1])


# Retained under the original name so existing callers keep working.
is_tibetan_base_or_punct = is_cluster_start


def group_tibetan_characters(text: str) -> list[str]:
    """Split *text* into visual stacks, dropping whitespace-only groups."""
    clusters: list[str] = []
    current = ""
    for char in text:
        if is_cluster_start(char):
            if current:
                clusters.append(current)
            current = char
        else:
            # A combining mark with nothing to attach to (malformed input, or
            # a line that begins mid-stack) still has to go somewhere.
            current += char
    if current:
        clusters.append(current)
    return [c for c in clusters if not c.isspace()]


def get_expected_peaks(cluster: str) -> int:
    """How many headline ink segments *cluster* is expected to occupy."""
    if not cluster:
        return 1
    if cluster.startswith(_TWO_PEAK_PREFIXES):
        return 2
    base = cluster[0]
    if base in _TWO_PEAK_BASES:
        return 2
    if base in _THREE_PEAK_BASES:
        return 3
    return 1


def expected_peak_total(text: str) -> int:
    """Total headline segments expected for a whole transcription line."""
    return sum(get_expected_peaks(c) for c in group_tibetan_characters(text))
