"""Tests for Tibetan cluster grouping and peak prediction."""

import pytest

from tibetan_text_inserter.tibetan import (
    expected_peak_total,
    get_expected_peaks,
    group_tibetan_characters,
    is_cluster_start,
)


def test_base_consonants_start_clusters():
    assert is_cluster_start("ཀ")
    assert is_cluster_start("ས")


def test_combining_marks_do_not_start_clusters():
    # U+0F74 (vowel u) and U+0FB1 (subjoined ya) attach to the preceding stack.
    assert not is_cluster_start("ུ")
    assert not is_cluster_start("ྱ")


def test_punctuation_and_digits_stand_alone():
    assert is_cluster_start("་")  # tsheg
    assert is_cluster_start("།")  # shad
    assert is_cluster_start("༡")  # digit one


def test_non_tibetan_characters_stand_alone():
    assert is_cluster_start("a")
    assert is_cluster_start(" ")


def test_grouping_keeps_marks_with_their_base():
    # མཐུ = མ + ཐ + ུ  -> two stacks, the vowel riding on ཐ
    assert group_tibetan_characters("མཐུ") == ["མ", "ཐུ"]


def test_grouping_drops_whitespace_groups():
    assert group_tibetan_characters("ཀ ཁ") == ["ཀ", "ཁ"]


def test_grouping_handles_leading_combining_mark():
    """A line that begins mid-stack must not lose its first mark."""
    assert group_tibetan_characters("ུཀ") == ["ུ", "ཀ"]


def test_empty_text_yields_no_clusters():
    assert group_tibetan_characters("") == []


@pytest.mark.parametrize(
    "cluster,peaks",
    [
        ("ཀ", 1),   # single-peak base
        ("པ", 2),   # two-blob base
        ("ཡ", 3),   # three-blob base
        ("རྫ", 2),  # ra-mgo prefix
        ("རྩ", 2),
        ("", 1),    # degenerate input still costs one segment
    ],
)
def test_expected_peaks(cluster, peaks):
    assert get_expected_peaks(cluster) == peaks


def test_expected_peak_total_matches_reference_line():
    """A real line from the sample text, whose peak count is known good."""
    line = "གནས་དོན་ཆ་ཙམ་གསལ་བའི་མཐུ་མེད་ཀྱང་། །"
    assert expected_peak_total(line) == 36
