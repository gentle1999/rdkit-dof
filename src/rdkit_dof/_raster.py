"""Render continuous bond gradients beneath RDKit's native Cairo drawing."""

import io
import math
from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D  # pyright: ignore[reportMissingImports]

Point = Tuple[float, float]
Color = Tuple[float, float, float, float]


class GradientLine(NamedTuple):
    start: Point
    end: Point
    width: float
    color1: Color
    color2: Color
    gaps: Tuple[Tuple[float, float], ...] = ()


def _background_pixel(color: Color) -> Tuple[int, ...]:
    # Cairo takes the high byte of each premultiplied 16-bit channel. Convert
    # back to straight alpha so Pillow matches Cairo's original PNG pixels.
    alpha = round(color[3] * 65535) >> 8
    if not alpha:
        return (0, 0, 0, 0)
    rgb = (round(c * color[3] * 65535) >> 8 for c in color[:3])
    return tuple((c * 255 + alpha // 2) // alpha for c in rgb) + (alpha,)


def _paint_line(canvas: Image.Image, line: GradientLine) -> None:
    x0, y0 = line.start
    x1, y1 = line.end
    length = math.hypot(x1 - x0, y1 - y0)
    if not length or line.width <= 0:
        return

    # Work only inside the stroke bounds, including the antialiased edge.
    radius = line.width / 2
    left = max(0, math.floor(min(x0, x1) - radius))
    top = max(0, math.floor(min(y0, y1) - radius))
    right = min(canvas.width, math.ceil(max(x0, x1) + radius))
    bottom = min(canvas.height, math.ceil(max(y0, y1) + radius))
    if right <= left or bottom <= top:
        return

    # Project pixel centers onto the bond and its perpendicular. The two
    # coverage factors give the straight sides and butt caps a one-pixel ramp.
    x = np.arange(left, right, dtype=np.float32) + (0.5 - x0)
    y = np.arange(top, bottom, dtype=np.float32)[:, None] + (0.5 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    along = x * ux + y * uy
    across = np.abs(x * uy - y * ux)
    coverage = np.clip(radius + 0.5 - across, 0, min(1.0, line.width))
    coverage *= np.clip(np.minimum(along, length - along) + 0.5, 0, min(1.0, length))
    for a, b in line.gaps:
        edge = np.maximum(a * length - along, along - b * length)
        coverage *= np.clip(edge + 0.5, 0, 1)

    start, end = np.asarray((line.color1, line.color2), dtype=np.float32)
    t = np.clip(along / length, 0, 1)
    rgba = start + t[..., None] * (end - start)
    rgba[..., 3] *= coverage
    pixels = np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(pixels), dest=(left, top))


class DepthCairo(rdMolDraw2D.MolDraw2DCairo):  # type: ignore[misc]
    """Keep native labels, annotations and subsequent user drawings on top."""

    _lines: Optional[List[GradientLine]] = None

    def prepare_gradients(self, lines: List[GradientLine]) -> None:
        self._lines = lines
        options = self.drawOptions()
        self._clear_background = options.clearBackground
        self._background = (
            _background_pixel(options.getBackgroundColour())
            if self._clear_background
            else (0, 0, 0, 0)
        )
        if lines:
            options.clearBackground = False

    def restore_background(self) -> None:
        self.drawOptions().clearBackground = self._clear_background

    def GetDrawingText(self) -> bytes:
        png: bytes = super().GetDrawingText()
        if not self._lines:
            return png

        with Image.open(io.BytesIO(png)) as native:
            canvas = Image.new("RGBA", native.size, self._background)
            for line in self._lines:
                _paint_line(canvas, line)
            canvas.alpha_composite(native.convert("RGBA"))
            if self._background[3] == 255:
                canvas = canvas.convert("RGB")

        output = io.BytesIO()
        canvas.save(output, format="PNG")
        metadata = Chem.MetadataFromPNGString(png)
        return Chem.AddMetadataToPNGString(metadata, output.getvalue())

    def WriteDrawingText(self, fName: str) -> None:
        with open(fName, "wb") as output:
            output.write(self.GetDrawingText())
