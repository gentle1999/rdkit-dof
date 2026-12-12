"""Select ordinary terminal hydrogens without changing molecule indices."""

from typing import Dict, Optional, Sequence

from rdkit import Chem

from .config import HydrogenMode

_ATOM_LABELS = (
    "atomNote",
    "atomLabel",
    "_displayLabel",
    "_displayLabelW",
    "molFileAlias",
    "molFileValue",
)


def hidden_hydrogens(
    mol: Chem.Mol,
    mode: HydrogenMode,
    highlight_atoms: Optional[Sequence[int]],
    highlight_bonds: Optional[Sequence[int]],
) -> Dict[int, int]:
    """Map each hydrogen to hide to the index of its single bond."""
    if mode not in ("polar", "hidden"):
        return {}

    atoms = set(highlight_atoms) if highlight_atoms is not None else set()
    bonds = set(highlight_bonds) if highlight_bonds is not None else set()
    hidden = {}
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        if (
            atom.GetAtomicNum() != 1
            or atom.GetDegree() != 1
            or idx in atoms
            or atom.GetIsotope()
            or atom.GetFormalCharge()
            or atom.GetAtomMapNum()
            or atom.GetNumRadicalElectrons()
            or atom.HasQuery()
            or any(atom.HasProp(key) for key in _ATOM_LABELS)
        ):
            continue

        bond = atom.GetBonds()[0]
        neighbor = bond.GetOtherAtom(atom)
        if (
            neighbor.GetAtomicNum() <= 1
            or (mode == "polar" and neighbor.GetAtomicNum() != 6)
            or bond.GetIdx() in bonds
            or bond.GetBondType() != Chem.BondType.SINGLE
            or bond.HasQuery()
            or bond.HasProp("bondNote")
        ):
            continue

        # A fragment such as methane has no skeletal bond to draw once its
        # hydrogens disappear. Keep single-heavy-atom fragments recognizable.
        if all(a.GetAtomicNum() == 1 for a in neighbor.GetNeighbors()):
            continue

        # RDKit may assign a wedge to this hydrogen only at drawing time.
        if (
            neighbor.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            or bond.GetBondDir() != Chem.BondDir.NONE
            or bond.HasProp("_MolFileBondStereo")
            or bond.HasProp("_MolFileBondCfg")
            or any(
                b.GetStereo() != Chem.BondStereo.STEREONONE for b in neighbor.GetBonds()
            )
        ):
            continue
        hidden[idx] = bond.GetIdx()

    return hidden
