import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from rdkit import Chem

from rdkit_dof import (
    DofDrawSettings,
    MolsToDofGif,
    MolsToDofSvgAnimation,
    MolsToGridDofImage,
    MolToDofImage,
    dofconfig,
)


@pytest.fixture
def methanol():
    # Only the hydroxyl hydrogen is explicit (atom 2, bond 1).
    return Chem.AddHs(Chem.MolFromSmiles("CO"), onlyOnAtoms=[1])


@pytest.fixture
def unscaled():
    return DofDrawSettings(hydrogen_font_scale=1.0, hydrogen_bond_scale=1.0)


def test_hydrogen_mode_uses_global_default_without_changing_it(methanol, monkeypatch):
    monkeypatch.setattr(dofconfig, "hydrogen_mode", "standard")
    standard = MolToDofImage(methanol, use_svg=False, return_image=False)
    compact = MolToDofImage(
        methanol, hydrogen_mode="compact", use_svg=False, return_image=False
    )
    assert compact != standard
    assert dofconfig.hydrogen_mode == "standard"


@pytest.mark.parametrize("mode", ["", "unknown"])
def test_invalid_hydrogen_mode_is_rejected_even_for_empty_grid(mode):
    with pytest.raises(ValueError, match="hydrogen_mode"):
        MolsToGridDofImage([], hydrogen_mode=mode, return_image=False)


@pytest.mark.parametrize(
    "draw", [MolToDofImage, MolsToGridDofImage, MolsToDofSvgAnimation, MolsToDofGif]
)
def test_hydrogen_mode_override_keeps_custom_scales(draw, methanol, unscaled):
    size = (240, 180)
    if draw is MolToDofImage:
        molecules = methanol
        options = {"size": size, "highlightAtoms": [2], "highlightBonds": [1]}
    else:
        molecules = [methanol, Chem.AddHs(Chem.MolFromSmiles("C"))]
        options = {
            "subImgSize" if draw is MolsToGridDofImage else "size": size,
            "highlightAtomLists": [[2], []],
            "highlightBondLists": [[], [0]],
        }

    def render(settings, **kwargs):
        return draw(
            molecules, settings=settings, return_image=False, **options, **kwargs
        )

    settings = DofDrawSettings(hydrogen_font_scale=0.8, hydrogen_bond_scale=0.7)
    compact = render(settings)
    standard = render(unscaled)
    assert compact != standard
    assert compact != render(None)
    assert render(settings, hydrogen_mode="standard") == standard
    assert settings.hydrogen_mode == "compact"

    settings.hydrogen_mode = "standard"
    assert render(settings) == standard
    assert render(settings, hydrogen_mode="compact") == compact
    assert render(settings, hydrogen_mode=None) == standard
    assert (settings.hydrogen_font_scale, settings.hydrogen_bond_scale) == (0.8, 0.7)


def _height(path):
    coords = re.findall(r"-?\d+(?:\.\d+)?", path["d"])
    ys = [float(y) for y in coords[1::2]]
    return max(ys) - min(ys)


def _width(path):
    return float(path["style"].split("stroke-width:")[1].split("px")[0])


@pytest.mark.parametrize("grid", [False, True], ids=["single", "grid"])
def test_svg_scales_only_explicit_hydrogens(methanol, unscaled, grid):
    def render(settings):
        if grid:
            # The first cell uses the same indices for oxygen and a C-O bond.
            svg = MolsToGridDofImage(
                [Chem.MolFromSmiles("CCO"), None, methanol],
                molsPerRow=2,
                return_image=False,
                settings=settings,
            )
        else:
            svg = MolToDofImage(methanol, return_image=False, settings=settings)
        paths = {}
        for path in ET.fromstring(svg):
            if path.get("class"):
                key = path.attrib["class"].split()[0]
                paths.setdefault(key, []).append(path.attrib)
        return paths

    original = render(unscaled)
    scaled = render(None)
    hydrogen = _height(original["atom-2"].pop())
    oh = _width(original["bond-1"].pop())
    assert _height(scaled["atom-2"].pop()) == pytest.approx(hydrogen * 0.65, abs=0.15)
    assert _width(scaled["bond-1"].pop()) == pytest.approx(oh * 0.5, abs=0.1)
    assert scaled == original


def test_drawer_keeps_isotope_label_and_thins_both_bond_segments(unscaled):
    mol = Chem.MolFromSmiles("[2H]O")

    def render(settings):
        drawer = MolToDofImage(
            mol, return_drawer=True, splitBonds=True, settings=settings
        )
        drawer.FinishDrawing()
        root = ET.fromstring(drawer.GetDrawingText())
        label = [p.attrib for p in root if p.get("class") == "atom-0"]
        widths = [
            _width(p.attrib) for p in root if p.get("class", "").startswith("bond-0 ")
        ]
        return label, widths

    label, widths = render(unscaled)
    scaled_label, scaled_widths = render(None)
    assert len(label) >= 2 and label == scaled_label
    assert len(widths) == 2
    assert scaled_widths == pytest.approx([width * 0.5 for width in widths])


@pytest.mark.parametrize("atom", [True, False], ids=["H", "O-H"])
@pytest.mark.parametrize("grid", [False, True], ids=["single", "grid"])
def test_png_retains_highlights_at_reduced_size(methanol, unscaled, atom, grid):
    def green_ink(settings):
        options = {
            "use_svg": False,
            "settings": settings,
            "highlightColor": (0.0, 1.0, 0.0, 1.0),
        }
        if grid:
            image = MolsToGridDofImage(
                [None, methanol],
                molsPerRow=2,
                subImgSize=(320, 240),
                highlightAtomLists=[[], [2] if atom else []],
                highlightBondLists=[[], [] if atom else [1]],
                scaleBondWidth=True,
                **options,
            )
        else:
            image = MolToDofImage(
                methanol,
                size=(320, 240),
                highlightAtoms=[2] if atom else [],
                highlightBonds=[] if atom else [1],
                **options,
            )
        # Neutral grays and oxygen red contribute equally to green and blue.
        rgb = np.asarray(image.convert("RGB"), dtype=int)
        return (rgb[:, :, 1] - rgb[:, :, 2]).sum()

    expected_ratio = 0.65**2 if atom else 0.5
    original = green_ink(unscaled)
    assert original > 0
    assert green_ink(None) == pytest.approx(original * expected_ratio, rel=0.1)
    restored = (
        DofDrawSettings(hydrogen_font_scale=1.0)
        if atom
        else DofDrawSettings(hydrogen_bond_scale=1.0)
    )
    assert green_ink(restored) == pytest.approx(original, rel=0.05)
