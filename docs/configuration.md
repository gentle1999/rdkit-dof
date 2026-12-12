# Configuration

[Back to README](../README.md) | [简体中文](zh/configuration.md)

`rdkit-dof` uses standard-library dataclasses for configuration. You can configure drawing globally through `dofconfig`, locally with `DofDrawSettings`, or from `.env` / environment variables.

## Global Configuration

```python
from rdkit_dof import dofconfig

dofconfig.use_style("nature")
dofconfig.render_mode = "depth"
dofconfig.hydrogen_mode = "standard"
dofconfig.fog_color = (0.1, 0.1, 0.1)
dofconfig.min_alpha = 0.3
dofconfig.default_size = (500, 500)
dofconfig.atom_colors[8] = (1.0, 0.2, 0.2)
```

`use_style()` switches to a preset and resets custom atom colors.

## Local Configuration

```python
from rdkit_dof import DofDrawSettings, MolToDofImage

settings = DofDrawSettings(
    preset_style="dark",
    render_mode="publication",
    default_size=(700, 500),
)

MolToDofImage(mol, settings=settings)
```

## Rendering Modes

`render_mode` controls depth independently of `preset_style` and `hydrogen_mode`. The fog percentage is the share of `fog_color` mixed into the color at the farthest depth.

| Mode | Fog | Default `min_alpha` | Effect |
| --- | ---: | ---: | --- |
| `depth` (default) | 65% | `0.55` | Smoothstep depth falloff. Straight bonds vary in color and opacity from end to end. |
| `classic` | 80% | `0.4` | Linear fading with a single color per bond and no depth scaling of line width. |
| `publication` | 35% | `0.8` | Subtle fading, one color per bond, and consistent line width across depths. |
| `flat` | 0% | `1.0` | Same projection, fully opaque, with no depth fading. |

In `depth` mode, the average depth of a straight bond's endpoints sets its width to about 80–115% of the normal width. When two unhighlighted straight bonds cross at clearly different depths, a small gap in the rear bond helps show which is in front. The renderer skips gaps near endpoints and at shallow angles.

Visible R–H bonds also use `hydrogen_bond_scale` unless `hydrogen_mode="standard"`. Stereo wedges and special bonds retain their shapes and use one color per bond. Explicit highlights stay fully opaque. Depth effects have no impact on 2D drawings or conformers with identical Z coordinates.

Omit `min_alpha` to follow the mode defaults. An explicit value supplied through settings, direct assignment, or the environment persists across mode switches. In `flat` mode, `settings.min_alpha` reads `1.0` and the saved value takes effect again when you switch back.

## Explicit Hydrogens

Choose a hydrogen mode independently of the color preset.

| `compact` (default) | `standard` | `polar` | `hidden` |
| :---: | :---: | :---: | :---: |
| ![Smaller H labels and thinner bonds](../assets/showcase_highlight_single.png) | ![Full-size H labels and bonds](../assets/showcase_hydrogen_standard.png) | ![Only the O–H bond remains visible among ordinary hydrogens](../assets/showcase_hydrogen_polar.png) | ![All ordinary terminal hydrogens hidden](../assets/showcase_hydrogen_hidden.png) |

- `"compact"` (default) draws standalone H labels at 65% of the normal font size and R–H bonds at 50% of the normal line width. Both scales accept positive, finite numbers.
- `"standard"` restores the original sizes while preserving depth fading, highlights, and the scales saved for `"compact"`.
- `"polar"` hides ordinary hydrogens bonded to carbon. For example, ethanol retains its O–H bond.
- `"hidden"` hides ordinary terminal hydrogens and their bonds, including O–H.

Both `"polar"` and `"hidden"` keep nonterminal hydrogens, hydrogens needed to show stereochemistry, and those with an isotope, formal charge, or atom map number. Fragments with only one heavy atom, such as methane and water, keep their hydrogens so they remain identifiable. Highlighting a hydrogen or its bond also keeps it visible. Retained hydrogens use the `"compact"` scales. These modes leave the input molecule and its atom and bond indices unchanged.

Pass `hydrogen_mode` to any single-image, grid, GIF, or SVG animation call to override the mode for that call only. Omitting it or passing `None` uses the mode from `settings`, or from `dofconfig` if no settings were supplied.

```python
from rdkit import Chem
from rdkit_dof import DofDrawSettings, MolToDofImage

mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
settings = DofDrawSettings(hydrogen_mode="compact")
standard = MolToDofImage(mol, settings=settings, hydrogen_mode="standard", use_svg=False)
compact = MolToDofImage(mol, settings=settings, use_svg=False)
polar = MolToDofImage(mol, hydrogen_mode="polar", use_svg=False)
hidden = MolToDofImage(mol, hydrogen_mode="hidden", use_svg=False)
```

Combined labels such as OH and NH₂ and labels with isotopes, formal charges, or atom map numbers keep their original size. Enabling RDKit's `continuousHighlight` or `circleAtoms` preserves RDKit's original sizes.

## Preset Styles

| Style | Notes |
| --- | --- |
| `default` | RDKit-like base colors with light fog. |
| `nature` | Softer publication-style colors. |
| `jacs` | High-contrast print-style colors. |
| `dark` | Bright atom colors and dark fog. |

When `preset_style="dark"` and `fog_color` is still the default light fog, the fog color automatically changes to `(0.1, 0.1, 0.1)`.

## Environment Variables

Configuration keys use the `RDKIT_DOF_` prefix and upper snake case.

```env
RDKIT_DOF_PRESET_STYLE=dark
RDKIT_DOF_RENDER_MODE=depth
RDKIT_DOF_FOG_COLOR=[0.1, 0.1, 0.1]
RDKIT_DOF_MIN_ALPHA=0.2
RDKIT_DOF_DEFAULT_SIZE=[600, 500]
RDKIT_DOF_ENABLE_IPYTHON=false
RDKIT_DOF_ATOM_COLORS={"8": [1.0, 0.2, 0.2]}
RDKIT_DOF_HYDROGEN_MODE=compact
RDKIT_DOF_HYDROGEN_FONT_SCALE=0.65
RDKIT_DOF_HYDROGEN_BOND_SCALE=0.5
```

Values may be JSON-style lists/dicts or Python tuple/list literals for simple `.env` use cases. Environment variables override values loaded from `.env`. Explicit constructor arguments override both.

## Properties

| Property | Type | Default | Description |
| --- | --- | --- | --- |
| `preset_style` | `default`, `nature`, `jacs`, `dark` | `default` | Base style preset. |
| `render_mode` | `depth`, `classic`, `publication`, `flat` | `depth` | Depth fading and bond rendering. |
| `fog_color` | RGB tuple | `(0.95, 0.95, 0.95)` | Fog/background color. |
| `min_alpha` | float | Mode-dependent | Opacity at the farthest depth. |
| `default_size` | `(int, int)` | `(800, 800)` | Default size for `MolToDofImage`. |
| `enable_ipython` | bool | `True` | Enables notebook formatter registration when possible. |
| `atom_colors` | mapping | Based on style | Atomic number to RGB color. |
| `hydrogen_mode` | `compact`, `standard`, `polar`, `hidden` | `compact` | Visibility and sizing of explicit hydrogens. |
| `hydrogen_font_scale` | float | `0.65` | Font size multiplier for explicit hydrogen labels. |
| `hydrogen_bond_scale` | float | `0.5` | Line width multiplier for R–H bonds. |

## Jupyter/IPython

```python
from rdkit_dof import dofconfig

dofconfig.enable_ipython_integration(True)
dofconfig.enable_ipython_integration(False)
```

If enabled, RDKit `Mol` and `RWMol` objects render through `MolToDofImage` in notebooks. RDKit options from `IPythonConsole.drawOptions` are copied before explicit drawing keyword arguments are applied.
