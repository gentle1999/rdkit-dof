import math

import pytest

from rdkit_dof._crossings import ProjectedBond, crossing_gaps
from rdkit_dof._raster import GradientLine

BLACK = (0.0, 0.0, 0.0, 1.0)


def _bond(start, end, atoms=(0, 1), depths=(0.0, 0.0), width=2.0):
    return ProjectedBond(GradientLine(start, end, width, BLACK, BLACK), atoms, depths)


def _vertical(x, width=6):
    return _bond((x, -50), (x, 50), (2, 3), (1, 1), width)


def test_depth_at_crossing_decides_which_bond_to_cut():
    # The rising bond is farther away at x=20 but nearer at x=80.
    rising = _bond((0, 0), (100, 0), depths=(0, 1))
    left = _vertical(20)._replace(depths=(0.5, 0.5))
    right = _vertical(80)._replace(depths=(0.5, 0.5))
    gaps = crossing_gaps([left, rising, right])
    assert set(gaps) == {1, 2}
    assert gaps[1][0] == pytest.approx((0.1575, 0.2425))
    assert gaps[2][0] == pytest.approx((0.4775, 0.5225))


def test_oblique_crossing_has_the_same_perpendicular_clearance():
    back = _bond((100, 0), (0, 0))
    front = _bond((50, -25), (100, 25), (2, 3), (1, 1), width=6)
    start, end = crossing_gaps([front, back])[1][0]
    assert (start + end) / 2 == pytest.approx(0.25)
    assert (end - start) * 100 / math.sqrt(2) == pytest.approx(8.5)


def test_multiple_crossings_are_sorted_and_overlapping_gaps_merged():
    back = _bond((100, 0), (0, 0))
    gaps = crossing_gaps([back, _vertical(20), _vertical(80), _vertical(25)])
    assert len(gaps[0]) == 2
    assert gaps[0][0] == pytest.approx((0.1575, 0.2425))
    assert gaps[0][1] == pytest.approx((0.7075, 0.8425))


@pytest.mark.parametrize(
    "front",
    [
        _vertical(50)._replace(atoms=(1, 3)),
        _vertical(50)._replace(depths=(0.0, 0.01)),
        _vertical(0),
        _vertical(5),
        _vertical(105),
        _vertical(50, width=50),
        _bond((50, 0), (50, 0), (2, 3), (1, 1)),
        _bond((0, 0), (100, 0), (2, 3), (1, 1)),
        _bond((0, -5), (100, 5), (2, 3), (1, 1)),
        _bond((50, -1), (50, 50), (2, 3), (1, 1)),
    ],
)
def test_ambiguous_crossings_and_excessive_cuts_are_ignored(front):
    assert crossing_gaps([_bond((0, 0), (100, 0)), front]) == {}


def test_dense_crossings_do_not_erase_most_of_a_short_bond():
    back = _bond((0, 0), (30, 0))
    assert crossing_gaps([back, _vertical(8), _vertical(22)]) == {}
