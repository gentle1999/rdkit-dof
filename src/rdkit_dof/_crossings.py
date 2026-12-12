"""Find short gaps where projected bonds pass behind other bonds."""

import math
from typing import Dict, Iterator, List, NamedTuple, Tuple

from ._raster import GradientLine

Interval = Tuple[float, float]


class ProjectedBond(NamedTuple):
    line: GradientLine
    atoms: Tuple[int, int]
    depths: Tuple[float, float]

    def depth_at(self, t: float) -> float:
        return self.depths[0] + t * (self.depths[1] - self.depths[0])


def _candidate_pairs(strokes: List[ProjectedBond]) -> Iterator[Tuple[int, int]]:
    """Sweep bounding boxes from left to right to skip distant bonds."""
    boxes = []
    for i, stroke in enumerate(strokes):
        (x, y), (u, v) = stroke.line.start, stroke.line.end
        if stroke.line.width > 0 and (x != u or y != v):
            boxes.append((min(x, u), max(x, u), min(y, v), max(y, v), i))
    boxes.sort()
    for k, (_, right, top, bottom, i) in enumerate(boxes):
        for n in range(k + 1, len(boxes)):
            left, _, low, high, j = boxes[n]
            if left > right:
                break
            if low <= bottom and high >= top:
                yield i, j


def _merge(gaps: List[Interval]) -> List[Interval]:
    merged: List[Interval] = []
    for start, end in sorted(gaps):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def crossing_gaps(strokes: List[ProjectedBond]) -> Dict[int, List[Interval]]:
    """Return hidden intervals as fractions of each rear stroke's length."""
    gaps: Dict[int, List[Interval]] = {}
    for i, j in _candidate_pairs(strokes):
        a, b = strokes[i], strokes[j]
        if a.atoms[0] in b.atoms or a.atoms[1] in b.atoms:
            continue

        # Solve A(ta) = B(tb) in screen coordinates.
        x, y = a.line.start
        u, v = b.line.start
        ax, ay = a.line.end[0] - x, a.line.end[1] - y
        bx, by = b.line.end[0] - u, b.line.end[1] - v
        det = ax * by - ay * bx
        if not det:
            continue
        ta = ((u - x) * by - (v - y) * bx) / det
        tb = ((u - x) * ay - (v - y) * ax) / det
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if min(ta, 1 - ta) * la < 2 or min(tb, 1 - tb) * lb < 2:
            continue

        delta = a.depth_at(ta) - b.depth_at(tb)
        if abs(delta) < 0.02:
            continue
        if delta < 0:
            rear, t, length, front = i, ta, la, b.line
        else:
            rear, t, length, front = j, tb, lb, a.line

        # Leave 1.25 px of clearance on each side, measured perpendicular
        # to the front stroke. Avoid long cuts at very shallow angles.
        sine = abs(det) / (la * lb)
        if sine < 0.2:
            continue
        half_gap = (front.width / 2 + 1.25) / (sine * length)
        if half_gap <= 0.2 and (min(t, 1 - t) - half_gap) * length >= 2:
            gaps.setdefault(rear, []).append((t - half_gap, t + half_gap))

    # Neighbouring strokes of double/triple bonds can obscure the same region.
    # Preserve the original stroke if several cuts would erase most of it.
    result = {}
    for index, intervals in gaps.items():
        merged = _merge(intervals)
        if sum(end - start for start, end in merged) <= 0.5:
            result[index] = merged
    return result
