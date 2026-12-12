import xml.etree.ElementTree as ET

import pytest
from rdkit import Chem

from rdkit_dof import MolsToGridDofImage, MolToDofImage
from rdkit_dof._visibility import hidden_hydrogens


@pytest.fixture
def methanol():
    # Interleave H with the heavy atoms so deleting H would change their indices.
    mol = Chem.RenumberAtoms(Chem.AddHs(Chem.MolFromSmiles("CO")), [2, 0, 3, 1, 4, 5])
    positions = [
        (-1, 0, -1),
        (0, 0, 0),
        (0.1, 1, 0.5),
        (1.5, 0, 0.5),
        (0.1, -1, 0.5),
        (2.3, 0.7, 1),
    ]
    conf = Chem.Conformer(len(positions))
    for idx, point in enumerate(positions):
        conf.SetAtomPosition(idx, point)
    mol.AddConformer(conf)
    return mol


def _paint(svg):
    return {
        path.attrib["class"].split()[0]: path.get("fill") or path.get("style", "")
        for path in ET.fromstring(svg).iter()
        if path.get("class")
    }


@pytest.mark.parametrize(
    "mode, hidden",
    [
        ("compact", set()),
        ("standard", set()),
        ("polar", {0, 2, 4}),
        ("hidden", {0, 2, 4, 5}),
    ],
)
def test_visibility_preserves_indices_and_hides_both_label_and_bond(
    methanol, mode, hidden
):
    svg = MolToDofImage(methanol, hydrogen_mode=mode, return_image=False)
    paint = _paint(svg)
    assert "bond-0 atom-1 atom-3" in svg
    for atom, bond in [(0, 1), (2, 2), (4, 3), (5, 4)]:
        assert ("#00000000" in paint[f"atom-{atom}"]) == (atom in hidden)
        assert ("#00000000" in paint[f"bond-{bond}"]) == (atom in hidden)

    image = MolToDofImage(methanol, (400, 320), hydrogen_mode=mode, use_svg=False)
    gray = image.convert("L")
    # The left and right margins contain only one C-H and the O-H, respectively.
    assert (gray.crop((0, 0, 120, 320)).getextrema()[0] == 255) == (0 in hidden)
    assert (gray.crop((315, 0, 400, 320)).getextrema()[0] == 255) == (5 in hidden)
    assert methanol.GetNumAtoms() == 6


def test_grid_keeps_highlighted_hydrogens_and_their_bonds(methanol):
    svg = MolsToGridDofImage(
        [None, methanol],
        hydrogen_mode="hidden",
        highlightAtomLists=[[], [2]],
        highlightBondLists=[[], [3]],
        highlightColor=(0.0, 1.0, 0.0, 1.0),
        return_image=False,
    )
    paint = _paint(svg)
    assert paint["atom-2"] == "#00FF00"
    assert "#00000000" not in paint["bond-2"]
    assert "stroke:#00FF00;" in paint["bond-3"]
    assert paint["atom-4"] != "#00000000"
    assert paint["atom-0"] == paint["atom-5"] == "#00000000"


def test_special_hydrogens_and_annotated_bonds_stay_visible():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCC"))
    mol.GetAtomWithIdx(3).SetIsotope(2)
    mol.GetAtomWithIdx(4).SetAtomMapNum(42)
    mol.GetAtomWithIdx(5).SetFormalCharge(-1)
    mol.GetAtomWithIdx(6).SetProp("atomNote", "H")
    mol.GetAtomWithIdx(7).SetProp("_displayLabel", "X")
    mol.GetBondWithIdx(7).SetProp("bondNote", "marked")
    mol.GetBondWithIdx(8).SetBondDir(Chem.BondDir.BEGINWEDGE)
    assert hidden_hydrogens(mol, "hidden", None, None) == {10: 9}


def test_stereo_isolated_and_bridging_hydrogens_stay_visible():
    stereo = Chem.AddHs(Chem.MolFromSmiles("F[C@H](Br)Cl.F/C=C/F"))
    unusual = Chem.MolFromSmiles("[H].[H][H].C[H]C", sanitize=False)
    for mol in [stereo, unusual]:
        assert hidden_hydrogens(mol, "hidden", None, None) == {}


@pytest.mark.parametrize("mode", ["polar", "hidden"])
def test_filter_keeps_fragments_with_no_skeletal_bonds(mode):
    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    image = MolToDofImage(methane, size=(160, 160), hydrogen_mode=mode, use_svg=False)
    assert image.convert("L").getextrema()[0] < 255

    # Keep methane and water even when another fragment has a heavy-atom bond.
    mix = Chem.AddHs(Chem.MolFromSmiles("C.O.CC"))
    hidden = hidden_hydrogens(mix, mode, None, None)
    assert len(hidden) == 6
    assert all(
        mix.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx() in (2, 3) for i in hidden
    )
