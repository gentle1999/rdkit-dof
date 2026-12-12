# API Reference

[Back to README](../README.md) | [简体中文](zh/api.md)

## `MolToDofImage`

```python
MolToDofImage(
    mol: Union[Chem.Mol, Chem.RWMol],
    size: Optional[Tuple[int, int]] = None,
    legend: str = "",
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: bool = False,
    *,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[Literal["depth", "classic", "flat", "publication"]] = None,
    hydrogen_mode: Optional[Literal["compact", "standard", "polar", "hidden"]] = None,
    highlightAtoms: Optional[Sequence[int]] = None,
    highlightBonds: Optional[Sequence[int]] = None,
    highlightColor: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str, Image.Image, bytes, MolDraw2D]
```

Draws one molecule with the DOF effect.

| Parameter | Description |
| --- | --- |
| `mol` | RDKit molecule. 3D conformers drive depth; missing conformers are converted to 2D coordinates. |
| `size` | Output size as `(width, height)`. Defaults to `settings.default_size`. |
| `legend` | Text rendered below the molecule. |
| `use_svg` | `True` for SVG, `False` for PNG. |
| `return_image` | `True` returns an IPython SVG or Pillow image. `False` returns raw SVG text or PNG bytes. |
| `return_drawer` | Returns the RDKit `MolDraw2D` drawer before `FinishDrawing()`. |
| `settings` | Optional local `DofDrawSettings`. Defaults to global `dofconfig`. |
| `render_mode` | Choose a [rendering mode](configuration.md#rendering-modes) for this call only. The default `None` uses the mode from `settings`, or from `dofconfig` if no settings were supplied. |
| `hydrogen_mode` | Choose an [explicit hydrogen mode](configuration.md#explicit-hydrogens) for this call only. The default `None` uses the mode from `settings`, or from `dofconfig` if no settings were supplied. |
| `highlightAtoms` | Atom indices to highlight. |
| `highlightBonds` | Bond indices to highlight. |
| `highlightColor` | RGBA highlight color, with channels in the `0.0` to `1.0` range. The RGB channels are rendered at full opacity and are not depth-faded. |
| `filename` | Saves the generated SVG or PNG directly to a path. |
| `**kwargs` | Any matching RDKit `MolDrawOptions` attributes. |

Unicode/non-ASCII legend text is not supported. `rdkit-dof` emits a warning and
passes the text through to RDKit unchanged. Use ASCII legends for portable
output.

## `MolsToGridDofImage`

```python
MolsToGridDofImage(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol, None]],
    molsPerRow: int = 3,
    subImgSize: Tuple[int, int] = (300, 300),
    legends: Optional[Sequence[Union[str, None]]] = None,
    use_svg: bool = True,
    return_image: bool = True,
    return_drawer: bool = False,
    *,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[Literal["depth", "classic", "flat", "publication"]] = None,
    hydrogen_mode: Optional[Literal["compact", "standard", "polar", "hidden"]] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,
    highlightColor: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str, Image.Image, bytes, MolDraw2D]
```

Draws a grid of molecules with the DOF effect.

| Parameter | Description |
| --- | --- |
| `mols` | Molecules to draw. `None` entries become empty cells; an empty list returns a blank image. |
| `molsPerRow` | Number of grid cells per row. |
| `subImgSize` | Per-cell size as `(width, height)`. |
| `legends` | Optional per-cell legends. |
| `highlightAtomLists` | Per-molecule atom highlight lists. Must match `len(mols)` when provided. |
| `highlightBondLists` | Per-molecule bond highlight lists. Must match `len(mols)` when provided. |
| Other parameters | Same behavior as `MolToDofImage`. |

## `MolsToDofGif`

```python
MolsToDofGif(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Tuple[int, int]] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: bool = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[Literal["depth", "classic", "flat", "publication"]] = None,
    hydrogen_mode: Optional[Literal["compact", "standard", "polar", "hidden"]] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,
    highlightColor: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union[Image.Image, bytes]
```

Draws a sequence of molecules as an animated GIF with the DOF effect. Each
molecule becomes one frame rendered at the same size.

| Parameter | Description |
| --- | --- |
| `mols` | Molecules to draw as frames. Must contain at least one molecule. |
| `size` | Frame size as `(width, height)`. Defaults to `settings.default_size`. |
| `legends` | Optional per-frame legends. Must match `len(mols)` when provided. |
| `duration` | Frame duration in milliseconds. Use an integer for all frames or a per-frame sequence matching `len(mols)`. |
| `loop` | GIF loop count passed to Pillow. `0` means loop forever. |
| `return_image` | `True` returns a Pillow GIF image. `False` returns raw GIF bytes. |
| `highlightAtomLists` | Per-frame atom highlight lists. Must match `len(mols)` when provided. |
| `highlightBondLists` | Per-frame bond highlight lists. Must match `len(mols)` when provided. |
| Other parameters | Same behavior as `MolToDofImage`. |

## `MolsToDofSvgAnimation`

```python
MolsToDofSvgAnimation(
    mols: Sequence[Union[Chem.Mol, Chem.RWMol]],
    size: Optional[Tuple[int, int]] = None,
    legends: Optional[Sequence[Union[str, None]]] = None,
    duration: Union[int, Sequence[int]] = 200,
    loop: int = 0,
    *,
    return_image: bool = True,
    settings: Optional[DofDrawSettings] = None,
    render_mode: Optional[Literal["depth", "classic", "flat", "publication"]] = None,
    hydrogen_mode: Optional[Literal["compact", "standard", "polar", "hidden"]] = None,
    highlightAtomLists: Optional[Sequence[Sequence[int]]] = None,
    highlightBondLists: Optional[Sequence[Sequence[int]]] = None,
    highlightColor: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
    filename: Optional[str] = None,
    **kwargs: Any,
) -> Union["SVG", str]
```

Draws a sequence of molecules as a vector animated SVG using SMIL opacity
animation. Each molecule becomes one frame rendered at the same size.

| Parameter | Description |
| --- | --- |
| `mols` | Molecules to draw as frames. Must contain at least one molecule. |
| `size` | Frame size as `(width, height)`. Defaults to `settings.default_size`. |
| `legends` | Optional per-frame legends. Must match `len(mols)` when provided. |
| `duration` | Frame duration in milliseconds. Use an integer for all frames or a per-frame sequence matching `len(mols)`. |
| `loop` | Repeat count for the SVG animation. `0` means repeat indefinitely. |
| `return_image` | `True` returns an IPython SVG object. `False` returns raw SVG text. |
| `highlightAtomLists` | Per-frame atom highlight lists. Must match `len(mols)` when provided. |
| `highlightBondLists` | Per-frame bond highlight lists. Must match `len(mols)` when provided. |
| Other parameters | Same behavior as `MolToDofImage`. |

## `DofDrawSettings`

```python
DofDrawSettings(
    preset_style="default",
    fog_color=(0.95, 0.95, 0.95),
    # min_alpha=0.55,
    default_size=(800, 800),
    enable_ipython=True,
    atom_colors={},
    # Keyword-only options
    render_mode="depth",
    hydrogen_mode="compact",
    hydrogen_font_scale=0.65,
    hydrogen_bond_scale=0.5,
    env_file=".env",
)
```

`DofDrawSettings` can be used directly for local configuration or through the global `dofconfig` object.

Omit `min_alpha` to use the defaults of `0.55` for `depth`, `0.4` for `classic`, and `0.8` for `publication`. `flat` always uses full opacity and preserves any override for the other modes.

The default `"compact"` mode scales standalone H labels by `hydrogen_font_scale` and R–H bond widths by `hydrogen_bond_scale`. `"standard"` restores the original sizes. `"polar"` hides ordinary carbon-bound hydrogens and `"hidden"` hides ordinary terminal hydrogens. Retained hydrogens use the `"compact"` scales. See [Explicit Hydrogens](configuration.md#explicit-hydrogens).

Extra keyword arguments are ignored for compatibility with the previous settings implementation.

## Public Exports

```python
from rdkit_dof import (
    DofDrawSettings,
    MolToDofImage,
    MolsToDofGif,
    MolsToDofSvgAnimation,
    MolsToGridDofImage,
    dofconfig,
)
```
