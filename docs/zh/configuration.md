# 配置说明

[返回 README](../../README.zh.md) | [English](../configuration.md)

`rdkit-dof` 使用标准库 dataclass 进行配置。可以通过全局 `dofconfig`、局部 `DofDrawSettings`，或 `.env` / 环境变量进行设置。

## 全局配置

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

`use_style()` 会切换预设样式，并重置自定义原子颜色。

## 局部配置

```python
from rdkit_dof import DofDrawSettings, MolToDofImage

settings = DofDrawSettings(
    preset_style="dark",
    render_mode="publication",
    default_size=(700, 500),
)

MolToDofImage(mol, settings=settings)
```

## 渲染模式

`render_mode` 控制景深效果，与配色预设 `preset_style` 和氢原子显示模式 `hydrogen_mode` 相互独立。表中的雾色占比指最远处颜色中混入的 `fog_color` 比例。

| 模式 | 雾色占比 | 默认 `min_alpha` | 效果 |
| --- | ---: | ---: | --- |
| `depth`（默认） | 65% | `0.55` | 按 Smoothstep 曲线平滑淡化。普通直线键的颜色和不透明度沿两端渐变。 |
| `classic` | 80% | `0.4` | 线性淡化，每条键使用单一颜色，线宽不随深度变化。 |
| `publication` | 35% | `0.8` | 轻度淡化，每条键使用单一颜色，线宽不随深度变化。 |
| `flat` | 0% | `1.0` | 保留相同投影，完全不透明，无景深淡化。 |

在 `depth` 模式下，普通直线键的线宽根据两端的平均深度调整为常规线宽的约 80%–115%。两条未高亮的普通直线键交叉且深度差明显时，后方的键会在交叉处留出小缺口，方便辨认前后关系。交点靠近端点或夹角过小时，键保持连续。

除 `hydrogen_mode="standard"` 外，显示的 R–H 键宽还会乘以 `hydrogen_bond_scale`。立体楔键和特殊键保留原有形状，每条键使用单一颜色。指定高亮的原子和键始终以完全不透明的高亮色显示。2D 图或所有原子 Z 坐标相同的构象不受景深效果影响。

省略 `min_alpha` 时，最远处的不透明度随模式切换。通过构造参数、直接赋值或环境变量指定的值会保留。`flat` 模式下读取 `settings.min_alpha` 始终得到 `1.0`，切回其他模式后原先指定的值重新生效。

## 显式氢

氢原子的显示模式可以独立于配色预设切换。

| `compact`（默认） | `standard` | `polar` | `hidden` |
| :---: | :---: | :---: | :---: |
| ![缩小氢字号和键宽](../../assets/showcase_highlight_single.png) | ![常规氢字号和键宽](../../assets/showcase_hydrogen_standard.png) | ![隐藏普通 C–H 键，保留 O–H 键](../../assets/showcase_hydrogen_polar.png) | ![隐藏全部普通末端氢](../../assets/showcase_hydrogen_hidden.png) |

- `"compact"`（默认）将单独显示的 H 缩小到常规字号的 65%，将 R–H 键缩细到常规线宽的 50%。两个比例都可以设为有限正数。
- `"standard"` 恢复原始字号和线宽，保留景深、高亮和为 `"compact"` 设置的缩放比例。
- `"polar"` 隐藏与碳相连的普通氢及其连接键。例如，乙醇的 O–H 键仍然可见。
- `"hidden"` 隐藏普通末端氢及其连接键，包括 O–H 键。

`"polar"` 和 `"hidden"` 都保留非末端氢、表达立体化学所需的氢，以及带同位素标记、形式电荷或原子映射编号的氢。甲烷、水等只有一个重原子的片段会保留全部氢，便于识别。高亮氢或与它相连的键也会让该氢保持可见。保留的氢沿用 `"compact"` 的缩放比例。两种模式都不改变输入分子及其原子、键的索引。

单图、网格、GIF 和 SVG 动画都可以通过 `hydrogen_mode` 临时切换模式，只影响本次绘图。省略该参数或传入 `None` 时，优先使用 `settings` 中的模式，未传 `settings` 时使用全局 `dofconfig`。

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

OH、NH₂ 等合并标签以及带同位素、形式电荷或原子映射编号的复合标签保留原始字号。显式启用 RDKit 的 `continuousHighlight` 或 `circleAtoms` 时，绘图沿用 RDKit 的原始尺寸。

## 预设样式

| 样式 | 说明 |
| --- | --- |
| `default` | 接近 RDKit 的基础颜色和浅色雾化。 |
| `nature` | 更柔和的论文图风格颜色。 |
| `jacs` | 高对比度的印刷风格颜色。 |
| `dark` | 明亮原子颜色和深色雾化。 |

当 `preset_style="dark"` 且 `fog_color` 仍为默认浅色雾化时，雾化颜色会自动改为 `(0.1, 0.1, 0.1)`。

## 环境变量

配置键使用 `RDKIT_DOF_` 前缀和大写蛇形命名。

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

对于简单 `.env` 用例，配置值可以写成 JSON 风格的列表/字典，也可以写成 Python tuple/list 字面量。环境变量会覆盖 `.env` 中的值；显式构造参数会覆盖二者。

## 配置属性

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `preset_style` | `default`, `nature`, `jacs`, `dark` | `default` | 基础样式预设。 |
| `render_mode` | `depth`、`classic`、`publication`、`flat` | `depth` | 景深淡化和键的绘制方式。 |
| `fog_color` | RGB tuple | `(0.95, 0.95, 0.95)` | 雾化/背景颜色。 |
| `min_alpha` | float | 随模式变化 | 最远处的不透明度。 |
| `default_size` | `(int, int)` | `(800, 800)` | `MolToDofImage` 的默认尺寸。 |
| `enable_ipython` | bool | `True` | 尽可能启用 notebook formatter 注册。 |
| `atom_colors` | mapping | 基于样式 | 原子序数到 RGB 颜色。 |
| `hydrogen_mode` | `compact`、`standard`、`polar`、`hidden` | `compact` | 控制显式氢的可见性和尺寸。 |
| `hydrogen_font_scale` | float | `0.65` | 显式氢原子标签的字号缩放比例。 |
| `hydrogen_bond_scale` | float | `0.5` | R–H 键的线宽缩放比例。 |

## Jupyter/IPython

```python
from rdkit_dof import dofconfig

dofconfig.enable_ipython_integration(True)
dofconfig.enable_ipython_integration(False)
```

启用后，RDKit `Mol` 和 `RWMol` 对象会在 notebook 中通过 `MolToDofImage` 渲染。来自 `IPythonConsole.drawOptions` 的 RDKit 选项会先被复制，然后再应用显式传入的绘图关键字参数。
