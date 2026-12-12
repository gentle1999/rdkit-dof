"""Apply depth and hydrogen styling to the paths laid out by RDKit."""

import hashlib
import math
import re
from dataclasses import dataclass
from typing import (
    Dict,
    Iterator,
    List,
    Match,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D  # pyright: ignore[reportMissingImports]
from rdkit.Geometry import Point2D

from ._crossings import ProjectedBond, crossing_gaps
from ._raster import Color, GradientLine, Point
from .config import Size

ColorMap = Dict[int, Color]


class BondStyle(NamedTuple):
    width_scale: float
    start: Color
    end: Color
    order: float
    atoms: Tuple[int, int]
    depths: Tuple[float, float]


BondStyles = Dict[str, BondStyle]

# Match only RDKit's own atom and bond paths. Keep unrelated SVG, including
# user drawings and molecule metadata, byte-for-byte intact.
_PATH = re.compile(r"<path class='((?:atom|bond)-\d+)[^']*' d='([^']+)'[^>]*/>")
_COORDS = re.compile(r"(-?[\d.]+)[ ,]+(-?[\d.]+)")
_WIDTH = re.compile(r"stroke-width:([\d.]+)px")
_STROKE = re.compile(r"stroke:#[\da-fA-F]+")


def _svg_gradient(line: GradientLine, name: str) -> str:
    def stop(offset: int, color: Color) -> str:
        rgb = "".join(f"{round(channel * 255):02X}" for channel in color[:3])
        return (
            f"<stop offset='{offset}' stop-color='#{rgb}' "
            f"stop-opacity='{color[3]:.5g}'/>"
        )

    return (
        f"<linearGradient id='{name}' gradientUnits='userSpaceOnUse' "
        f"x1='{line.start[0]}' y1='{line.start[1]}' "
        f"x2='{line.end[0]}' y2='{line.end[1]}'>"
        f"{stop(0, line.color1)}{stop(1, line.color2)}</linearGradient>"
    )


def hydrogen_targets(
    mol: Chem.Mol, colors: ColorMap, scales: Tuple[float, float]
) -> Set[str]:
    """Return RDKit path classes for the explicit hydrogens in one panel."""
    targets: Set[str] = set()
    if not colors or scales == (1.0, 1.0):
        return targets
    font_scale, bond_scale = scales
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() != 1 or idx not in colors:
            continue
        if font_scale != 1.0:
            targets.add(f"atom-{idx}")
        if bond_scale != 1.0:
            for bond in atom.GetBonds():
                if bond.GetOtherAtom(atom).GetAtomicNum() != 1:
                    targets.add(f"bond-{bond.GetIdx()}")
    return targets


def _scale_points(points: List[Point], factor: float) -> List[Point]:
    xs, ys = zip(*points)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return [(cx + (x - cx) * factor, cy + (y - cy) * factor) for x, y in points]


@dataclass
class _Shape:
    source: Match[str]
    points: List[Point]
    width: float
    filled: bool
    line: Optional[GradientLine] = None

    def as_svg(self, gradients: Dict[GradientLine, str]) -> str:
        tag = self.source[0]
        if self.line and self.line.color1 != self.line.color2:
            # The same inline SVG document can contain many animation frames.
            # Identical paint servers can be shared, distinct ones need unique IDs.
            if self.line not in gradients:
                digest = hashlib.blake2s(repr(self.line).encode(), digest_size=8)
                gradients[self.line] = "dof-" + digest.hexdigest()
            tag = _STROKE.sub(f"stroke:url(#{gradients[self.line]})", tag)
        if self.line and self.line.gaps:
            # Keep one continuous color ramp across all visible portions.
            length = math.dist(self.line.start, self.line.end)
            offset = math.dist(self.line.start, self.points[0])
            stops = [0.0, *(t for gap in self.line.gaps for t in gap), 1.0]
            dashes = " ".join(
                f"{(end - start) * length:.4f}" for start, end in zip(stops, stops[1:])
            )
            tag = tag.replace(
                "style='",
                f"style='stroke-dasharray:{dashes};stroke-dashoffset:{offset:.4f};",
            )
        if self.filled:
            data = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in self.points)
            if self.source[2].rstrip().endswith("Z"):
                data += " Z"
            tag = tag.replace(self.source[2], data)
        return _WIDTH.sub(f"stroke-width:{self.width:g}px", tag)


def _style_bond(
    shapes: List[_Shape], style: BondStyle
) -> Iterator[Tuple[ProjectedBond, List[_Shape]]]:
    # RDKit emits one path per stroke, or two contiguous half-strokes when
    # splitBonds is enabled. Do not treat hashed wedges as parallel bonds.
    step = 2 if shapes[0].source[0].count(" atom-") == 1 else 1
    if (
        len(shapes) % step
        or len(shapes) > step * math.ceil(style.order)
        or any(s.filled or len(s.points) != 2 for s in shapes)
    ):
        return
    for i in range(0, len(shapes), step):
        parts = shapes[i : i + step]
        if step == 2 and parts[0].points[-1] != parts[1].points[0]:
            continue
        start, end = parts[0].points[0], parts[-1].points[-1]
        if start == end:
            continue
        width = parts[0].width * style.width_scale
        line = GradientLine(start, end, width, style.start, style.end)
        for part in parts:
            part.line = line
            part.width = width
        yield ProjectedBond(line, style.atoms, style.depths), parts


class StyledSVG(rdMolDraw2D.MolDraw2DSVG):  # type: ignore[misc]
    """Use RDKit's own glyph outlines and clipped bond endpoints for both backends."""

    def __init__(
        self,
        size: Size,
        panel: Size,
        targets: List[Set[str]],
        scales: Tuple[float, float],
        depth_bonds: List[BondStyles],
    ) -> None:
        super().__init__(*size, *panel)
        self.panel = panel
        self.columns = size[0] // panel[0]
        self.font_scale, self.bond_scale = scales
        self.targets = targets
        self.depth_bonds = depth_bonds

    def _path_groups(self, text: str) -> Dict[Tuple[int, str], List[Match[str]]]:
        # In these alternative highlight modes the colors refer to background
        # regions instead of the glyphs and strokes themselves.
        opts = self.drawOptions()
        if opts.continuousHighlight or opts.circleAtoms:
            return {}

        groups: Dict[Tuple[int, str], List[Match[str]]] = {}
        for path in _PATH.finditer(text):
            # Grid cells reuse the same atom and bond indices.
            index = 0
            if len(self.targets) > 1:
                start = _COORDS.search(path[2])
                if start is None:
                    continue
                col = int(float(start[1]) // self.panel[0])
                row = int(float(start[2]) // self.panel[1])
                index = row * self.columns + col
            if 0 <= index < len(self.targets) and (
                path[1] in self.targets[index] or path[1] in self.depth_bonds[index]
            ):
                groups.setdefault((index, path[1]), []).append(path)
        return groups

    def _scaled_paths(self, text: str) -> Dict[Tuple[int, str], List[_Shape]]:
        result = {}
        strokes: List[List[Tuple[ProjectedBond, List[_Shape]]]] = [
            [] for _ in self.targets
        ]
        for key, paths in self._path_groups(text).items():
            panel, name = key
            is_label = name.startswith("atom-")
            hydrogen = name in self.targets[panel]
            scale = self.bond_scale if hydrogen else 1.0
            # Keep compound labels (isotopes, charges, maps) and special bonds intact.
            if is_label and len(paths) != 1:
                continue
            if any(
                not re.fullmatch(r"M[\d.,\sL-]+Z?", p[2].strip())
                or "stroke-dasharray" in p[0]
                or (not is_label and not _WIDTH.search(p[0]))
                for p in paths
            ):
                continue
            shapes = []
            for path in paths:
                points = [(float(x), float(y)) for x, y in _COORDS.findall(path[2])]
                width_match = _WIDTH.search(path[0])
                width = float(width_match[1]) * scale if width_match else 0.0
                filled = is_label or path[2].rstrip().endswith("Z")
                if is_label:
                    points = _scale_points(points, self.font_scale)
                shapes.append(_Shape(path, points, width, filled))

            # RDKit may split a solid wedge into adjoining triangles. Scale
            # the entire base together so the triangles keep their shared edge.
            if (
                hydrogen
                and not is_label
                and all(s.filled and len(s.points) == 3 for s in shapes)
            ):
                base = _scale_points(
                    [p for s in shapes for p in s.points[1:]], self.bond_scale
                )
                for i, shape in enumerate(shapes):
                    shape.points[1:] = base[2 * i : 2 * i + 2]
            if name in self.depth_bonds[panel]:
                strokes[panel].extend(
                    _style_bond(shapes, self.depth_bonds[panel][name])
                )
            if hydrogen or any(s.line is not None for s in shapes):
                result[key] = shapes
        for panel_strokes in strokes:
            for i, gaps in crossing_gaps([s for s, _ in panel_strokes]).items():
                stroke, parts = panel_strokes[i]
                clipped = stroke.line._replace(gaps=tuple(gaps))
                for shape in parts:
                    shape.line = clipped
        return result

    def GetDrawingText(self) -> str:
        text: str = super().GetDrawingText()
        gradients: Dict[GradientLine, str] = {}
        replacements = {
            shape.source.start(): shape.as_svg(gradients)
            for shapes in self._scaled_paths(text).values()
            for shape in shapes
        }
        text = _PATH.sub(lambda m: replacements.get(m.start(), m[0]), text)
        if gradients:
            defs = "\n".join(
                _svg_gradient(line, name) for line, name in gradients.items()
            )
            text = text.replace("</svg>", f"<defs>\n{defs}\n</defs>\n</svg>", 1)
        return text

    def cairo_shapes(
        self, atom_colors: Sequence[ColorMap], bond_colors: Sequence[ColorMap]
    ) -> Tuple[List[Tuple[_Shape, Color]], List[GradientLine]]:
        """Hide only paths we can redraw on the native Cairo canvas."""
        shapes: List[Tuple[_Shape, Color]] = []
        lines: List[GradientLine] = []
        text = super().GetDrawingText()
        for (index, name), paths in self._scaled_paths(text).items():
            kind, number = name.split("-")
            colors = (atom_colors if kind == "atom" else bond_colors)[index]
            idx = int(number)
            if idx in colors:
                for path in paths:
                    if path.line is None:
                        shapes.append((path, colors[idx]))
                    elif not lines or lines[-1] is not path.line:
                        lines.append(path.line)
                colors[idx] = (0.0, 0.0, 0.0, 0.0)
        return shapes, lines


def draw_cairo_shapes(
    drawer: rdMolDraw2D.MolDraw2D, shapes: Sequence[Tuple[_Shape, Color]]
) -> None:
    # These widths are already in pixels, including RDKit's scale factor.
    options = drawer.drawOptions()
    scale_width = options.scaleBondWidth
    width, fill = drawer.LineWidth(), drawer.FillPolys()
    options.scaleBondWidth = False
    drawer.SetFillPolys(True)
    for shape, color in shapes:
        drawer.SetColour(color)
        drawer.SetLineWidth(shape.width)
        points = [Point2D(x, y) for x, y in shape.points]
        if shape.filled:
            drawer.DrawPolygon(points, rawCoords=True)
        else:
            for start, end in zip(points, points[1:]):
                drawer.DrawLine(start, end, rawCoords=True)
    drawer.SetLineWidth(width)
    drawer.SetFillPolys(fill)
    options.scaleBondWidth = scale_width
