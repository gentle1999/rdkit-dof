import io
import math
import os
import warnings
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
)

import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw as ChemDraw  # pyright: ignore[reportAttributeAccessIssue]
from rdkit.Chem.Draw import (  # pyright: ignore[reportMissingImports]
    MolDrawOptions,
    rdMolDraw2D,
)
from rdkit.Chem.Draw.rdMolDraw2D import (  # pyright: ignore[reportMissingImports]
    MolDraw2D,
)
from rdkit.Chem.rdDepictor import Compute2DCoords

from ._paths import (
    BondStyle,
    BondStyles,
    StyledSVG,
    draw_cairo_shapes,
    hydrogen_targets,
)
from ._raster import DepthCairo
from ._visibility import hidden_hydrogens
from .config import DofDrawSettings, HydrogenMode, RenderMode, dofconfig

RGBColor = Tuple[float, float, float]
RGBAColor = Tuple[float, float, float, float]
Size = Tuple[int, int]
if TYPE_CHECKING:
    PathLikeStr = Union[str, os.PathLike[Any]]
else:
    PathLikeStr = Union[str, os.PathLike]
ColorMap = Dict[int, RGBAColor]
IPythonConsole: Any = None
SVG_NS = "http://www.w3.org/2000/svg"

ET.register_namespace("", SVG_NS)

_SVG: Any = None
try:
    from IPython.core.display import SVG  # pyright: ignore[reportMissingImports]
except ImportError:
    svg_support = False
else:
    IPythonConsole = getattr(ChemDraw, "IPythonConsole", None)
    _SVG = SVG
    svg_support = True


def _make_svg_image(svg_text: str) -> Any:
    if not svg_support or _SVG is None:
        raise ImportError("IPython required for SVG.")
    return cast(Any, _SVG)(svg_text)


def _contains_non_ascii_text(text: str) -> bool:
    return any(ord(char) > 127 for char in text)


def _warn_if_unicode_legend(legends: Sequence[str]) -> None:
    if not any(legend and _contains_non_ascii_text(legend) for legend in legends):
        return
    warnings.warn(
        "Unicode/non-ASCII legend text is not supported by rdkit-dof because "
        "RDKit drawing backends do not reliably render it. Use ASCII legend "
        "text for portable output.",
        UserWarning,
        stacklevel=3,
    )


@lru_cache(maxsize=4096)
def _get_atom_dof_color_cached(
    base_color: RGBColor,
    proximity: float,
    min_alpha: float,
    fog_color: RGBColor,
    fog_strength: float = 0.8,
) -> RGBAColor:
    """Calculate the RGBA color of an atom with depth-of-field effect."""
    base_rgb = np.array(base_color)
    fog_rgb = np.array(fog_color)
    dark_color_rgba = np.array([*base_rgb, 1.0])
    light_rgb = base_rgb * (1.0 - fog_strength) + fog_rgb * fog_strength
    light_color_rgba = np.array([*light_rgb, min_alpha])
    final_color = light_color_rgba + proximity * (dark_color_rgba - light_color_rgba)
    return cast(RGBAColor, tuple(map(float, final_color)))


def _get_saturated_highlight_color(color: RGBAColor) -> RGBAColor:
    """Use highlight RGB directly and keep it fully opaque."""
    return (color[0], color[1], color[2], 1.0)


def _normalize_frame_durations(
    duration: Union[int, Sequence[int]],
    frame_count: int,
) -> Union[int, List[int]]:
    """Validate frame durations in milliseconds."""
    if isinstance(duration, int):
        if duration <= 0:
            raise ValueError("duration must be a positive integer")
        return duration

    durations = [int(frame_duration) for frame_duration in duration]
    if len(durations) != frame_count:
        raise ValueError("duration sequence must have the same length as mols")
    if any(frame_duration <= 0 for frame_duration in durations):
        raise ValueError("all duration values must be positive integers")
    return durations


def _duration_list(
    duration: Union[int, Sequence[int]],
    frame_count: int,
) -> List[int]:
    normalized = _normalize_frame_durations(duration, frame_count)
    if isinstance(normalized, int):
        return [normalized for _ in range(frame_count)]
    return normalized


def _format_seconds(milliseconds: int) -> str:
    return f"{milliseconds / 1000:g}s"


def _format_key_time(value: float) -> str:
    if value <= 0:
        return "0"
    if value >= 1:
        return "1"
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _make_opacity_animation(
    frame_index: int,
    durations: Sequence[int],
    loop: int,
) -> ET.Element:
    total_duration = sum(durations)
    frame_start = sum(durations[:frame_index]) / total_duration
    frame_end = sum(durations[: frame_index + 1]) / total_duration

    if frame_index == 0:
        key_times = [0.0, frame_end, 1.0]
        values = ["1", "0", "0"]
    elif frame_index == len(durations) - 1:
        key_times = [0.0, frame_start, 1.0]
        values = ["0", "1", "1"]
    else:
        key_times = [0.0, frame_start, frame_end, 1.0]
        values = ["0", "1", "0", "0"]

    return ET.Element(
        f"{{{SVG_NS}}}animate",
        {
            "attributeName": "opacity",
            "values": ";".join(values),
            "keyTimes": ";".join(_format_key_time(value) for value in key_times),
            "dur": _format_seconds(total_duration),
            "repeatCount": "indefinite" if loop == 0 else str(loop),
            "calcMode": "discrete",
        },
    )


def _element_local_name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _merge_svg_defs(root: ET.Element, defs: ET.Element) -> None:
    root_defs = root.find(f"{{{SVG_NS}}}defs")
    if root_defs is None:
        root_defs = ET.Element(f"{{{SVG_NS}}}defs")
        root.insert(0, root_defs)

    existing = {
        ET.tostring(child, encoding="unicode", method="xml")
        for child in list(root_defs)
    }
    for child in list(defs):
        signature = ET.tostring(child, encoding="unicode", method="xml")
        if signature in existing:
            continue
        root_defs.append(child)
        existing.add(signature)


def _make_animated_svg_text(
    frame_svg_texts: Sequence[str],
    size: Size,
    durations: Sequence[int],
    loop: int,
) -> str:
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "version": "1.1",
            "baseProfile": "full",
            "width": f"{size[0]}px",
            "height": f"{size[1]}px",
            "viewBox": f"0 0 {size[0]} {size[1]}",
        },
    )

    for i, svg_text in enumerate(frame_svg_texts):
        frame_root = ET.fromstring(svg_text)
        group = ET.SubElement(
            root,
            f"{{{SVG_NS}}}g",
            {"opacity": "1" if i == 0 else "0"},
        )
        if len(frame_svg_texts) > 1:
            group.append(_make_opacity_animation(i, durations, loop))
        for child in list(frame_root):
            if _element_local_name(child) == "defs":
                _merge_svg_defs(root, child)
                continue
            group.append(child)

    return ET.tostring(root, encoding="unicode", method="xml")


def _apply_rdkit_global_options(target_dopts: MolDrawOptions) -> None:
    """Reflect global options from IPythonConsole.drawOptions."""
    if IPythonConsole is None or not hasattr(IPythonConsole, "drawOptions"):
        return
    source_dopts: MolDrawOptions = IPythonConsole.drawOptions
    if source_dopts is None:
        return
    for attr in dir(source_dopts):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(source_dopts, attr)
            if callable(val):
                continue
            if hasattr(target_dopts, attr):
                setattr(target_dopts, attr, val)
        except Exception:
            pass


def _prepare_mol_data(
    mol: Union[Chem.Mol, Chem.RWMol],
    settings: DofDrawSettings,
    keep_key_atom_colors: bool = True,
    *,
    render_mode: Optional[RenderMode] = None,
    depth_bonds: Optional[BondStyles] = None,
) -> Tuple[
    Chem.Mol,
    ColorMap,
    ColorMap,
]:
    """
    Internal Helper: Process a single molecule for DOF drawing.
    Returns: (Prepared Molecule, Atom Colors Dict, Bond Colors Dict)
    """
    if not mol:
        raise ValueError("Invalid molecule")

    mol_copy = Chem.Mol(mol)

    if mol_copy.GetNumConformers() == 0:
        Compute2DCoords(mol_copy)

    mode = settings.get_render_mode(render_mode)
    min_alpha = settings.get_min_alpha(mode)
    fog_strength = {"depth": 0.65, "classic": 0.8, "publication": 0.35, "flat": 0.0}[
        mode
    ]
    z = mol_copy.GetConformer().GetPositions()[:, 2]
    has_depth = mode != "flat" and z.size > 1 and z.max() != z.min()
    depths = (z - z.min()) / (z.max() - z.min()) if has_depth else np.ones_like(z)
    proximity = depths
    if mode == "depth":
        # Smoothstep affects shading only. Crossings use the actual depth.
        proximity = depths * depths * (3.0 - 2.0 * depths)

    carbon = settings.get_atom_color(6)

    def color_at(idx: int, base: RGBColor) -> RGBAColor:
        return _get_atom_dof_color_cached(
            base, float(proximity[idx]), min_alpha, settings.fog_color, fog_strength
        )

    highlight_atom_colors: ColorMap = {}
    for i in range(mol_copy.GetNumAtoms()):
        number = mol_copy.GetAtomWithIdx(i).GetAtomicNum()
        base = settings.get_atom_color(number) if keep_key_atom_colors else carbon
        highlight_atom_colors[i] = color_at(i, base)

    highlight_bond_colors: ColorMap = {}
    for i in range(mol_copy.GetNumBonds()):
        bond = mol_copy.GetBondWithIdx(i)
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        c1, c2 = color_at(start, carbon), color_at(end, carbon)
        # RDKit uses the mean for stereochemical and other special bonds.
        highlight_bond_colors[i] = cast(
            RGBAColor, tuple((a + b) / 2.0 for a, b in zip(c1, c2))
        )
        if has_depth and mode == "depth" and depth_bonds is not None:
            midpoint = float(proximity[start] + proximity[end]) / 2
            # Relative widths at the far, middle and near planes: 0.8, 1, 1.15.
            scale = 0.8 + 0.45 * midpoint - 0.1 * midpoint**2
            depth_bonds[f"bond-{i}"] = BondStyle(
                scale,
                c1,
                c2,
                bond.GetBondTypeAsDouble(),
                (start, end),
                (float(depths[start]), float(depths[end])),
            )

    return mol_copy, highlight_atom_colors, highlight_bond_colors


def _apply_highlights(
    mol: Chem.Mol,
    atom_colors: ColorMap,
    bond_colors: ColorMap,
    depth_bonds: BondStyles,
    hydrogen_mode: HydrogenMode,
    atoms: Optional[Sequence[int]],
    bonds: Optional[Sequence[int]],
    color: RGBAColor,
) -> None:
    # Keep every atom in RDKit's layout and metadata, including hidden hydrogens.
    for atom_idx, bond_idx in hidden_hydrogens(
        mol, hydrogen_mode, atoms, bonds
    ).items():
        atom_colors[atom_idx] = bond_colors[bond_idx] = (0.0, 0.0, 0.0, 0.0)
        depth_bonds.pop(f"bond-{bond_idx}", None)
    saturated = _get_saturated_highlight_color(color)
    if atoms is not None:
        for atom_idx in atoms:
            atom_colors[atom_idx] = saturated
    if bonds is not None:
        for bond_idx in bonds:
            bond_colors[bond_idx] = saturated
            depth_bonds.pop(f"bond-{bond_idx}", None)


def _draw_molecules(
    mols: List[Chem.Mol],
    legends: List[str],
    atom_colors: List[ColorMap],
    bond_colors: List[ColorMap],
    size: Size,
    panel: Optional[Size],
    use_svg: bool,
    hydrogen_scales: Tuple[float, float],
    depth_bonds: List[BondStyles],
    kwargs: Dict[str, Any],
) -> MolDraw2D:
    def draw(drawer: MolDraw2D) -> None:
        if panel is None:
            drawer.DrawMolecule(
                mols[0],
                legend=legends[0],
                highlightAtoms=list(atom_colors[0]),
                highlightAtomColors=atom_colors[0],
                highlightBonds=list(bond_colors[0]),
                highlightBondColors=bond_colors[0],
            )
        else:
            drawer.DrawMolecules(
                mols,
                legends=legends,
                highlightAtoms=[list(colors) for colors in atom_colors],
                highlightAtomColors=atom_colors,
                highlightBonds=[list(colors) for colors in bond_colors],
                highlightBondColors=bond_colors,
            )

    width, height = size
    panel_width, panel_height = panel or (-1, -1)
    targets = [
        hydrogen_targets(mol, colors, hydrogen_scales)
        for mol, colors in zip(mols, atom_colors)
    ]
    layout = (
        StyledSVG(size, panel or size, targets, hydrogen_scales, depth_bonds)
        if any(targets) or any(depth_bonds)
        else None
    )
    if use_svg:
        drawer = layout or rdMolDraw2D.MolDraw2DSVG(
            width, height, panel_width, panel_height
        )
    elif any(depth_bonds):
        drawer = DepthCairo(width, height, panel_width, panel_height)
    else:
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height, panel_width, panel_height)

    dopts = drawer.drawOptions()
    _apply_rdkit_global_options(dopts)
    dopts.continuousHighlight = False
    dopts.circleAtoms = False
    for k, v in kwargs.items():
        if hasattr(dopts, k):
            setattr(dopts, k, v)

    if not use_svg and layout is not None:
        layout.SetDrawOptions(dopts)
        draw(layout)
        layout.FinishDrawing()
        shapes, gradients = layout.cairo_shapes(atom_colors, bond_colors)
        if isinstance(drawer, DepthCairo):
            drawer.prepare_gradients(gradients)
        draw(drawer)
        draw_cairo_shapes(drawer, shapes)
        if isinstance(drawer, DepthCairo):
            drawer.restore_background()
    else:
        draw(drawer)
    return drawer


# =============================================================================
# Single Molecule Drawer
# =============================================================================


@overload
def MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    *,
    use_svg: Literal[True] = True,
    return_image: Literal[True] = True,
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> "SVG": ...
@overload
def MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    *,
    use_svg: Literal[False],
    return_image: Literal[True] = True,
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> Image.Image: ...
@overload
def MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    *,
    use_svg: Literal[True] = True,
    return_image: Literal[False],
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> str: ...
@overload
def MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    *,
    use_svg: Literal[False],
    return_image: Literal[False],
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> bytes: ...
@overload
def MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    *,
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: Literal[True],
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> MolDraw2D: ...
def MolToDofImage(  # noqa: N802
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Size] = None,
    legend: str = "",
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: bool = False,
    *,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtoms: Optional[Sequence[int]] = None,  # noqa: N803
    highlightBonds: Optional[Sequence[int]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str, Image.Image, bytes, MolDraw2D]:
    """Draw a single molecule with DOF effect."""
    warn_on_unicode_legend = bool(kwargs.pop("_warn_on_unicode_legend", True))

    if settings is None:
        settings = dofconfig
    mode = settings.get_render_mode(render_mode)
    hydrogen_mode = settings.get_hydrogen_mode(hydrogen_mode)
    hydrogen_scales = settings.get_hydrogen_scales(hydrogen_mode)
    if warn_on_unicode_legend and legend:
        _warn_if_unicode_legend([legend])

    draw_size = size if size else settings.default_size

    depth_bonds: BondStyles = {}
    ready_mol, atom_colors, bond_colors = _prepare_mol_data(
        mol, settings, render_mode=mode, depth_bonds=depth_bonds
    )
    _apply_highlights(
        ready_mol,
        atom_colors,
        bond_colors,
        depth_bonds,
        hydrogen_mode,
        highlightAtoms,
        highlightBonds,
        highlightColor,
    )
    drawer = _draw_molecules(
        [ready_mol],
        [legend],
        [atom_colors],
        [bond_colors],
        draw_size,
        None,
        use_svg,
        hydrogen_scales,
        [depth_bonds],
        kwargs,
    )
    if return_drawer:
        return drawer
    drawer.FinishDrawing()

    if use_svg:
        svg_text: str = drawer.GetDrawingText()
        if filename:
            with open(filename, "w") as f:
                f.write(svg_text)
        if return_image:
            return _make_svg_image(svg_text)
        return svg_text
    else:
        png_data: bytes = drawer.GetDrawingText()  # type: ignore[assignment, unused-ignore]
        if filename:
            with open(filename, "wb") as f:
                f.write(png_data)
        if return_image:
            return Image.open(io.BytesIO(png_data))
        return png_data


# =============================================================================
# Animated GIF Drawer
# =============================================================================


@overload
def MolsToDofGif(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: Literal[True] = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> Image.Image: ...
@overload
def MolsToDofGif(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: Literal[False],
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> bytes: ...
def MolsToDofGif(  # noqa: N802
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: bool = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union[Image.Image, bytes]:
    """
    Draw a sequence of molecules as an animated GIF with DOF effect.

    Each molecule is rendered as one PNG frame through MolToDofImage, then Pillow
    combines the frames into a GIF.
    """
    if settings is None:
        settings = dofconfig
    if not mols:
        raise ValueError("mols must contain at least one molecule")
    if legends is not None and len(legends) != len(mols):
        raise ValueError("legends must have the same length as mols")
    if highlightAtomLists is not None and len(highlightAtomLists) != len(mols):
        raise ValueError("highlightAtomLists must have the same length as mols")
    if highlightBondLists is not None and len(highlightBondLists) != len(mols):
        raise ValueError("highlightBondLists must have the same length as mols")

    gif_duration = _normalize_frame_durations(duration, len(mols))
    draw_size = size if size else settings.default_size
    if legends is not None:
        _warn_if_unicode_legend([str(legend) for legend in legends if legend])
    frames: List[Image.Image] = []

    for i, mol in enumerate(mols):
        legend = str(legends[i]) if legends is not None and legends[i] else ""
        highlight_atoms = (
            highlightAtomLists[i] if highlightAtomLists is not None else None
        )
        highlight_bonds = (
            highlightBondLists[i] if highlightBondLists is not None else None
        )
        frame = cast(
            Image.Image,
            MolToDofImage(
                mol,
                size=draw_size,
                legend=legend,
                use_svg=False,
                return_image=True,
                settings=settings,
                render_mode=render_mode,
                hydrogen_mode=hydrogen_mode,
                highlightAtoms=highlight_atoms,
                highlightBonds=highlight_bonds,
                highlightColor=highlightColor,
                _warn_on_unicode_legend=False,
                **kwargs,
            ),
        ).convert("RGB")
        frames.append(frame)

    byte_arr = io.BytesIO()
    frames[0].save(
        byte_arr,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=gif_duration,
        loop=loop,
    )
    gif_data = byte_arr.getvalue()

    if filename:
        with open(filename, "wb") as f:
            f.write(gif_data)

    if return_image:
        return Image.open(io.BytesIO(gif_data))
    return gif_data


@overload
def MolsToDofSvgAnimation(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: Literal[True] = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> "SVG": ...
@overload
def MolsToDofSvgAnimation(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: Literal[False],
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> str: ...
def MolsToDofSvgAnimation(  # noqa: N802
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Size] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: bool = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str]:
    """
    Draw a sequence of molecules as an animated SVG with DOF effect.

    The output uses SMIL opacity animation and stays as vector SVG.
    """
    if settings is None:
        settings = dofconfig
    if not mols:
        raise ValueError("mols must contain at least one molecule")
    if legends is not None and len(legends) != len(mols):
        raise ValueError("legends must have the same length as mols")
    if highlightAtomLists is not None and len(highlightAtomLists) != len(mols):
        raise ValueError("highlightAtomLists must have the same length as mols")
    if highlightBondLists is not None and len(highlightBondLists) != len(mols):
        raise ValueError("highlightBondLists must have the same length as mols")

    svg_durations = _duration_list(duration, len(mols))
    draw_size = size if size else settings.default_size
    if legends is not None:
        _warn_if_unicode_legend([str(legend) for legend in legends if legend])
    frame_svg_texts: List[str] = []

    for i, mol in enumerate(mols):
        legend = str(legends[i]) if legends is not None and legends[i] else ""
        highlight_atoms = (
            highlightAtomLists[i] if highlightAtomLists is not None else None
        )
        highlight_bonds = (
            highlightBondLists[i] if highlightBondLists is not None else None
        )
        frame_svg_texts.append(
            cast(
                str,
                MolToDofImage(
                    mol,
                    size=draw_size,
                    legend=legend,
                    use_svg=True,
                    return_image=False,
                    settings=settings,
                    render_mode=render_mode,
                    hydrogen_mode=hydrogen_mode,
                    highlightAtoms=highlight_atoms,
                    highlightBonds=highlight_bonds,
                    highlightColor=highlightColor,
                    _warn_on_unicode_legend=False,
                    **kwargs,
                ),
            )
        )

    svg_text = _make_animated_svg_text(frame_svg_texts, draw_size, svg_durations, loop)
    if filename:
        with open(filename, "w") as f:
            f.write(svg_text)
    if return_image:
        return _make_svg_image(svg_text)
    return svg_text


# =============================================================================
# Grid Drawer
# =============================================================================


@overload
def MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    *,
    use_svg: Literal[True] = True,
    return_image: Literal[True] = True,
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> "SVG": ...
@overload
def MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    *,
    use_svg: Literal[False],
    return_image: Literal[True] = True,
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> Image.Image: ...
@overload
def MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    *,
    use_svg: Literal[True] = True,
    return_image: Literal[False],
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> str: ...
@overload
def MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    *,
    use_svg: Literal[False],
    return_image: Literal[False],
    return_drawer: Literal[False] = False,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> bytes: ...
@overload
def MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    *,
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: Literal[True],
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    **kwargs: Any,
) -> MolDraw2D: ...
def MolsToGridDofImage(  # noqa: N802
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,  # noqa: N803
    subImgSize: Size = (300, 300),  # noqa: N803
    legends: Optional[Sequence[Union[str, None]]] = None,
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: bool = False,
    *,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[RenderMode] = None,
    hydrogen_mode: Optional[HydrogenMode] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,  # noqa: N803
    highlightColor: RGBAColor = (1.0, 0.0, 0.0, 1.0),  # noqa: N803
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str, Image.Image, bytes]:
    """
    Draw a grid of molecules with DOF effect.
    Compatible with RDKit's Chem.Draw.MolsToGridImage arguments.
    """
    if settings is None:
        settings = dofconfig
    mode = settings.get_render_mode(render_mode)
    hydrogen_mode = settings.get_hydrogen_mode(hydrogen_mode)
    hydrogen_scales = settings.get_hydrogen_scales(hydrogen_mode)
    if legends is not None:
        _warn_if_unicode_legend([str(legend) for legend in legends if legend])

    # Handle empty input list to avoid RDKit errors
    if not mols:
        n_rows = 1
        full_width = subImgSize[0] * molsPerRow
        full_height = subImgSize[1] * n_rows
        if use_svg:
            drawer = rdMolDraw2D.MolDraw2DSVG(
                full_width, full_height, subImgSize[0], subImgSize[1]
            )
            drawer.FinishDrawing()
            empty_svg_text = drawer.GetDrawingText()
            if filename:
                with open(filename, "w") as f:
                    f.write(empty_svg_text)
            return _make_svg_image(empty_svg_text) if return_image else empty_svg_text
        else:
            # For non-SVG, return a blank PIL image or its byte representation
            blank_image = Image.new("RGB", (full_width, full_height), (255, 255, 255))
            if filename:
                blank_image.save(filename)
            if return_image:
                return blank_image
            else:
                byte_arr = io.BytesIO()
                blank_image.save(byte_arr, format="PNG")
                return byte_arr.getvalue()

    if highlightAtomLists:
        assert len(highlightAtomLists) == len(mols), (
            "highlightAtomLists must have the same length as mols"
        )
    if highlightBondLists:
        assert len(highlightBondLists) == len(mols), (
            "highlightBondLists must have the same length as mols"
        )
    valid_mols: List[Union[Chem.Mol, Chem.RWMol]] = []
    valid_legends: List[str] = []

    all_atom_colors: List[ColorMap] = []
    all_bond_colors: List[ColorMap] = []
    all_depth_bonds: List[BondStyles] = []
    if highlightAtomLists is None:
        highlightAtomLists = [[] for _ in mols]  # noqa: N806
    if highlightBondLists is None:
        highlightBondLists = [[] for _ in mols]  # noqa: N806
    for i, (m, atom_list, bond_list) in enumerate(
        zip(mols, highlightAtomLists, highlightBondLists)
    ):
        if m is None:
            m = Chem.Mol()

        depth_bonds: BondStyles = {}
        try:
            ready_mol, atom_colors, bond_colors = _prepare_mol_data(
                m, settings, render_mode=mode, depth_bonds=depth_bonds
            )
        except Exception:
            depth_bonds.clear()
            ready_mol = m
            atom_colors, bond_colors = {}, {}
        _apply_highlights(
            ready_mol,
            atom_colors,
            bond_colors,
            depth_bonds,
            hydrogen_mode,
            atom_list,
            bond_list,
            highlightColor,
        )
        valid_mols.append(ready_mol)

        if legends and i < len(legends) and legends[i]:
            legend = str(legends[i])
            valid_legends.append(legend)
        else:
            valid_legends.append("")

        all_atom_colors.append(atom_colors)
        all_bond_colors.append(bond_colors)
        all_depth_bonds.append(depth_bonds)

    n_mols = len(valid_mols)
    n_rows = math.ceil(n_mols / molsPerRow)
    full_width = subImgSize[0] * molsPerRow
    full_height = subImgSize[1] * n_rows

    drawer = _draw_molecules(
        valid_mols,
        valid_legends,
        all_atom_colors,
        all_bond_colors,
        (full_width, full_height),
        subImgSize,
        use_svg,
        hydrogen_scales,
        all_depth_bonds,
        kwargs,
    )
    if return_drawer:
        return drawer
    drawer.FinishDrawing()
    if use_svg:
        grid_svg_text: str = drawer.GetDrawingText()
        if filename:
            with open(filename, "w") as f:
                f.write(grid_svg_text)
        if return_image:
            return _make_svg_image(grid_svg_text)
        return grid_svg_text
    else:
        png_data: bytes = drawer.GetDrawingText()  # type: ignore[assignment, unused-ignore]
        if filename:
            with open(filename, "wb") as f:
                f.write(png_data)
        if return_image:
            return Image.open(io.BytesIO(png_data))
        return png_data
