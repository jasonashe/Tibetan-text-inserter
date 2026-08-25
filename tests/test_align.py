"""Tests for matching a transcription against detected ink segments."""

import pytest

from tibetan_text_inserter.align import align_clusters, align_text


def test_exact_match_places_every_stack_on_its_own_segment():
    alignment = align_text("ཀཁ", [(0, 9), (20, 29)])
    assert alignment.matched
    assert alignment.confidence == 1.0
    assert [(p.cluster, p.start_x, p.end_x) for p in alignment.placements] == [
        ("ཀ", 0, 9),
        ("ཁ", 20, 29),
    ]


def test_multi_peak_stack_absorbs_its_segments():
    """པ is a two-peak base, so it spans both segments as one stack."""
    alignment = align_text("པ", [(0, 9), (20, 29)])
    assert alignment.matched
    assert alignment.placements[0].start_x == 0
    assert alignment.placements[0].end_x == 29


def test_three_peak_stack():
    alignment = align_text("ཡ", [(0, 5), (10, 15), (20, 25)])
    assert alignment.matched
    assert alignment.placements[0].end_x == 25


def test_every_stack_is_placed_even_when_counts_disagree():
    """The point of the redesign: a bad segment must not cost the whole line.

    The old code abandoned the line and stretched the text across its bounding
    box; here the surrounding stacks keep their exact positions.
    """
    # Three single-peak stacks but a spurious fourth segment in the middle.
    alignment = align_text("ཀཁག", [(0, 9), (20, 29), (32, 34), (40, 49)])
    assert len(alignment.placements) == 3
    assert not alignment.matched
    # The outer stacks still land on the outer ink.
    assert alignment.placements[0].start_x == 0
    assert alignment.placements[-1].end_x == 49


def test_a_local_problem_stays_local():
    """Stacks away from the trouble keep an exact placement."""
    segments = [(0, 9), (20, 29), (40, 49), (52, 54), (60, 69), (80, 89)]
    alignment = align_text("ཀཁགངཅ", segments)
    assert len(alignment.placements) == 5
    # Some stacks are still exact rather than the whole line degrading.
    assert alignment.exact_count >= 3
    assert 0.0 < alignment.confidence < 1.0


def test_missing_segments_still_yield_placements_in_order():
    alignment = align_text("ཀཁག", [(0, 9)])
    assert len(alignment.placements) == 3
    xs = [p.start_x for p in alignment.placements]
    assert xs == sorted(xs), "placements must stay in reading order"


def test_placements_are_monotonic_under_noise():
    segments = [(0, 5), (7, 9), (12, 20), (22, 24), (30, 40), (44, 46), (50, 60)]
    alignment = align_text("ཀཁགངཅཆ", segments)
    starts = [p.start_x for p in alignment.placements]
    assert starts == sorted(starts)


def test_no_segments_yields_no_placements():
    alignment = align_text("ཀཁ", [])
    assert alignment.placements == []
    assert alignment.confidence == 0.0
    assert not alignment.matched


def test_no_clusters_yields_no_placements():
    alignment = align_text("", [(0, 9)])
    assert alignment.placements == []


def test_empty_everything_is_not_a_match():
    alignment = align_text("", [])
    assert alignment.placements == []
    assert not alignment.matched


def test_expected_and_observed_counts_are_reported():
    alignment = align_text("ཀ", [(0, 9), (20, 29)])
    assert alignment.expected_peaks == 1
    assert alignment.observed_peaks == 2
    assert "1" in alignment.summary() and "2" in alignment.summary()


def test_width_hint_breaks_ties_towards_the_wider_stack():
    """A width measurer nudges an ambiguous assignment, without deciding it."""
    segments = [(0, 4), (6, 40)]

    def wide_second(cluster):
        return 1.0 if cluster == "ཀ" else 9.0

    alignment = align_clusters(["ཀ", "ཁ"], segments, wide_second)
    assert alignment.matched
    assert alignment.placements[1].width > alignment.placements[0].width


def test_alignment_works_without_a_width_measurer():
    alignment = align_clusters(["ཀ", "ཁ"], [(0, 9), (20, 29)], None)
    assert alignment.matched


def test_confidence_is_a_fraction():
    alignment = align_text("ཀཁགང", [(0, 9), (20, 29), (40, 49), (60, 69)])
    assert 0.0 <= alignment.confidence <= 1.0


def test_placement_width():
    alignment = align_text("ཀ", [(4, 14)])
    assert alignment.placements[0].width == 10


@pytest.mark.parametrize("n_clusters,n_segments", [(1, 1), (5, 5), (10, 3), (3, 10), (1, 9)])
def test_never_raises_on_awkward_shapes(n_clusters, n_segments):
    text = "ཀ" * n_clusters
    segments = [(i * 10, i * 10 + 5) for i in range(n_segments)]
    alignment = align_text(text, segments)
    assert len(alignment.placements) in (0, n_clusters)
