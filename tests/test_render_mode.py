import io
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image
from rdkit import Chem
from rdkit.Geometry import Point2D

from rdkit_dof import (
    DofDrawSettings,
    MolsToDofGif,
    MolsToDofSvgAnimation,
    MolsToGridDofImage,
    MolToDofImage,
)

SIZE = (420, 150)


def _chain(depths=(0, 0, 1, 1)):
    """Project O-C-C-O horizontally with only the central bond changing depth."""
    mol = Chem.MolFromSmiles("OCCO")
    conf = Chem.Conformer(4)
    for index, z in enumerate(depths):
        conf.SetAtomPosition(index, (index, 0, z))
    mol.AddConformer(conf)
    return mol


def _svg(mol, **options):
    return MolToDofImage(mol, size=SIZE, return_image=False, **options)


def _bonds(svg):
    return [
        dict(rule.split(":", 1) for rule in path.attrib["style"].strip(";").split(";"))
        for path in ET.fromstring(svg).iter()
        if path.get("class", "").startswith("bond-")
    ]


def test_depth_varies_bond_width_and_shades_the_transition():
    default = _svg(_chain())
    bonds = _bonds(default)
    far, middle, near = [float(b["stroke-width"].rstrip("px")) for b in bonds]
    assert far < middle < near
    assert "linearGradient" in default
    assert bonds[1]["stroke"].startswith("url(#")
    assert "linearGradient" not in _svg(_chain((2, 2, 2, 2)))


def test_gradient_stops_use_smoothstep_and_the_requested_minimum_alpha():
    svg = _svg(_chain((0, 0.25, 1, 1)), settings=DofDrawSettings(min_alpha=0.2))
    gradient = ET.fromstring(svg).find(".//{*}linearGradient")
    start, end = gradient.findall("{*}stop")
    assert float(start.get("stop-opacity")) == pytest.approx(0.2)
    # Smoothstep at 1/4 is 5/32, giving 0.2 + 0.8 * 5/32.
    assert float(end.get("stop-opacity")) == pytest.approx(0.325)


@pytest.mark.parametrize("split", [False, True])
def test_crossing_clips_only_the_rear_bond_and_leaves_a_transparent_gap(split):
    mol = Chem.MolFromSmiles("CC.CC")
    conf = Chem.Conformer(4)
    points = [(-1, 0, 0), (1, 0, 0), (0, -1, 1), (0, 1, 1)]
    for idx, point in enumerate(points):
        conf.SetAtomPosition(idx, point)
    mol.AddConformer(conf)
    options = {"size": (240, 240), "clearBackground": False, "splitBonds": split}
    svg = MolToDofImage(mol, return_image=False, **options)
    strokes = _bonds(svg)
    half = len(strokes) // 2
    assert all("stroke-dasharray" in path for path in strokes[:half])
    assert all("stroke-dasharray" not in path for path in strokes[half:])
    image = MolToDofImage(mol, use_svg=False, **options)
    alpha = np.asarray(image)[120, :, 3]
    assert min(alpha[105:120]) < alpha[105] < alpha[120]
    assert min(alpha[120:136]) < alpha[135] < alpha[120]


@pytest.mark.parametrize("metadata", [True, False])
def test_gradient_drawer_preserves_annotations_and_png_metadata(tmp_path, metadata):
    drawer = MolToDofImage(
        _chain(), size=SIZE, use_svg=False, return_drawer=True, includeMetadata=metadata
    )
    assert drawer.drawOptions().clearBackground
    drawer.SetColour((1, 0, 0))
    drawer.SetLineWidth(5)
    drawer.DrawLine(Point2D(210, 70), Point2D(210, 80), rawCoords=True)
    drawer.FinishDrawing()
    output = tmp_path / "annotated.png"
    drawer.WriteDrawingText(str(output))
    png = drawer.GetDrawingText()
    assert output.read_bytes() == png
    with Image.open(io.BytesIO(png)) as image:
        assert image.getpixel((210, 75)) == (255, 0, 0)
    if metadata:
        assert Chem.MolToSmiles(Chem.MolFromPNGString(png)) == "OCCO"
    else:
        assert not Chem.MetadataFromPNGString(png)


def test_classic_uses_uniform_width_and_linear_fog():
    classic = _svg(_chain(), settings=DofDrawSettings(render_mode="classic"))
    bonds = _bonds(classic)
    assert len({b["stroke-width"] for b in bonds}) == 1
    assert "linearGradient" not in classic
    # The central bond should be halfway between the two outer grays.
    far, middle, near = [int(b["stroke"][1:3], 16) for b in bonds]
    assert far > middle > near
    assert middle == pytest.approx((far + near) / 2, abs=1)


@pytest.mark.parametrize("gif", [False, True], ids=["png", "gif"])
def test_depth_gradient_is_visible_along_one_bond(gif):
    settings = DofDrawSettings(render_mode="flat")
    options = {"size": SIZE, "settings": settings, "render_mode": "depth"}
    if gif:
        image = MolsToDofGif([_chain()], **options)
    else:
        image = MolToDofImage(_chain(), use_svg=False, **options)
    # Sample inside the central C-C stroke, away from atom labels and edges.
    row = np.asarray(image.convert("L"))[SIZE[1] // 2]
    assert row[190] > row[210] > row[230]
    assert settings.render_mode == "flat"


def test_flat_ignores_depth_and_publication_uses_light_fog():
    flat = _svg(_chain(), render_mode="flat")
    assert "linearGradient" not in flat
    assert flat == _svg(_chain((1, 1, 0, 0)), render_mode="flat")
    assert "linearGradient" not in _svg(_chain(), render_mode="publication")

    def far_bond_brightness(mode):
        image = MolToDofImage(_chain(), size=SIZE, use_svg=False, render_mode=mode)
        return np.asarray(image.convert("L"))[SIZE[1] // 2, 120]

    assert (
        far_bond_brightness("flat")
        < far_bond_brightness("publication")
        < far_bond_brightness("classic")
    )


def test_highlights_stay_solid_and_opaque_across_depths():
    svg = _svg(
        _chain(),
        highlightAtoms=[0],
        highlightBonds=[1],
        highlightColor=(0.0, 1.0, 0.0, 0.2),
    )
    labels = ET.fromstring(svg).findall(".//*[@class='atom-0']")
    assert labels and all(path.get("fill") == "#00FF00" for path in labels)
    assert _bonds(svg)[1]["stroke"] == "#00FF00"


@pytest.mark.parametrize("draw", [MolsToGridDofImage, MolsToDofSvgAnimation])
def test_gradient_references_are_unique_across_panels_and_frames(draw):
    svg = draw(
        [_chain(), _chain((1, 1, 0, 0))],
        settings=DofDrawSettings(render_mode="classic"),
        render_mode="depth",
        return_image=False,
    )
    gradients = ET.fromstring(svg).findall(".//{*}linearGradient")
    ids = [gradient.attrib["id"] for gradient in gradients]
    assert len(ids) == len(set(ids)) >= 2
    assert set(re.findall(r"url\(#([^)]+)\)", svg)) == set(ids)
