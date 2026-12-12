from importlib import import_module
from types import SimpleNamespace

import pytest
from rdkit import Chem

from rdkit_dof.config import DofDrawSettings

ENV_KEYS = [
    "RDKIT_DOF_PRESET_STYLE",
    "RDKIT_DOF_RENDER_MODE",
    "RDKIT_DOF_FOG_COLOR",
    "RDKIT_DOF_MIN_ALPHA",
    "RDKIT_DOF_DEFAULT_SIZE",
    "RDKIT_DOF_ENABLE_IPYTHON",
    "RDKIT_DOF_ATOM_COLORS",
    "RDKIT_DOF_HYDROGEN_MODE",
    "RDKIT_DOF_HYDROGEN_FONT_SCALE",
    "RDKIT_DOF_HYDROGEN_BOND_SCALE",
]


@pytest.fixture(autouse=True)
def clean_rdkit_dof_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_settings_load_default_style():
    settings = DofDrawSettings(env_file=None)

    assert settings.preset_style == "default"
    assert settings.fog_color == (0.95, 0.95, 0.95)
    assert settings.render_mode == "depth"
    assert settings.min_alpha == 0.55
    assert settings.default_size == (800, 800)
    assert settings.enable_ipython is True
    assert settings.get_atom_color(6) == (0.2, 0.2, 0.2)
    assert settings.hydrogen_mode == "compact"
    assert settings.hydrogen_font_scale == 0.65
    assert settings.hydrogen_bond_scale == 0.5


@pytest.mark.parametrize(
    ("mode", "alpha"),
    [("depth", 0.55), ("classic", 0.4), ("flat", 1.0), ("publication", 0.8)],
)
def test_render_mode_selects_min_alpha(mode, alpha):
    settings = DofDrawSettings(env_file=None)
    assert settings.get_render_mode(mode) == mode
    assert settings.get_min_alpha(mode) == alpha
    assert settings.min_alpha == 0.55

    settings.render_mode = mode
    settings.use_style("nature")
    assert settings.get_render_mode() == mode
    assert settings.min_alpha == alpha


def test_render_mode_precedence_and_environment_alpha(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RDKIT_DOF_RENDER_MODE=classic\n", encoding="utf-8")
    assert DofDrawSettings(env_file=env_file).min_alpha == 0.4
    monkeypatch.setenv("RDKIT_DOF_RENDER_MODE", "publication")
    assert DofDrawSettings(env_file=env_file).min_alpha == 0.8
    monkeypatch.setenv("RDKIT_DOF_MIN_ALPHA", "0.3")
    settings = DofDrawSettings(render_mode="flat", env_file=env_file)
    assert settings.min_alpha == 1.0
    assert settings.get_min_alpha("depth") == 0.3
    assert settings.render_mode == "flat"


def test_explicit_alpha_survives_render_mode_switches():
    settings = DofDrawSettings("jacs", (1, 1, 1), 0.55, env_file=None)
    settings.render_mode = "classic"
    assert settings.min_alpha == 0.55
    settings.render_mode = "flat"
    settings.min_alpha = 0.0
    assert settings.min_alpha == 1.0
    settings.render_mode = "publication"
    assert settings.min_alpha == 0.0


def test_invalid_render_mode_raises_value_error(monkeypatch):
    with pytest.raises(ValueError, match="render_mode"):
        DofDrawSettings(render_mode="invalid", env_file=None)
    settings = DofDrawSettings(env_file=None)
    monkeypatch.setattr(settings, "render_mode", "invalid")
    with pytest.raises(ValueError, match="render_mode"):
        settings.get_render_mode()
    monkeypatch.setenv("RDKIT_DOF_RENDER_MODE", "invalid")
    with pytest.raises(ValueError, match="render_mode"):
        DofDrawSettings(env_file=None)


def test_hydrogen_mode_precedence_and_palette_independence(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RDKIT_DOF_HYDROGEN_MODE=standard\n", encoding="utf-8")
    assert DofDrawSettings(env_file=env_file).hydrogen_mode == "standard"
    monkeypatch.setenv("RDKIT_DOF_HYDROGEN_MODE", "compact")
    assert DofDrawSettings(env_file=env_file).hydrogen_mode == "compact"

    settings = DofDrawSettings(hydrogen_mode="standard", env_file=env_file)
    settings.use_style("nature")
    assert settings.hydrogen_mode == "standard"
    assert settings.get_hydrogen_scales() == (1.0, 1.0)
    assert settings.get_hydrogen_scales("compact") == (0.65, 0.5)


@pytest.mark.parametrize("mode", ["polar", "hidden"])
def test_filtered_hydrogen_modes_use_saved_scales(mode, monkeypatch):
    monkeypatch.setenv("RDKIT_DOF_HYDROGEN_MODE", mode)
    settings = DofDrawSettings(
        hydrogen_font_scale=0.7, hydrogen_bond_scale=0.4, env_file=None
    )
    assert settings.get_hydrogen_mode() == mode
    assert settings.get_hydrogen_scales() == (0.7, 0.4)
    assert settings.get_hydrogen_mode("standard") == "standard"
    assert settings.get_hydrogen_scales("standard") == (1.0, 1.0)
    assert settings.hydrogen_mode == mode

    settings.hydrogen_mode = "standard"
    assert settings.get_hydrogen_mode(mode) == mode
    assert settings.get_hydrogen_scales(mode) == (0.7, 0.4)
    assert settings.hydrogen_mode == "standard"


def test_invalid_hydrogen_mode_raises_value_error(monkeypatch):
    with pytest.raises(ValueError, match="hydrogen_mode"):
        DofDrawSettings(hydrogen_mode="invalid", env_file=None)
    monkeypatch.setenv("RDKIT_DOF_HYDROGEN_MODE", "invalid")
    with pytest.raises(ValueError, match="hydrogen_mode"):
        DofDrawSettings(env_file=None)


def test_hydrogen_scale_overrides(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "RDKIT_DOF_HYDROGEN_FONT_SCALE=0.8\nRDKIT_DOF_HYDROGEN_BOND_SCALE=0.7\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RDKIT_DOF_HYDROGEN_BOND_SCALE", "0.45")

    settings = DofDrawSettings(env_file=env_file)
    assert settings.hydrogen_font_scale == 0.8
    assert settings.hydrogen_bond_scale == 0.45

    settings = DofDrawSettings(
        hydrogen_font_scale=1, hydrogen_bond_scale=1, env_file=env_file
    )
    assert settings.hydrogen_font_scale == settings.hydrogen_bond_scale == 1.0


@pytest.mark.parametrize("field", ["hydrogen_font_scale", "hydrogen_bond_scale"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True])
def test_invalid_hydrogen_scales_raise_value_error(field, value):
    with pytest.raises(ValueError, match=field):
        DofDrawSettings(env_file=None, **{field: value})


def test_dark_style_updates_default_fog_color():
    settings = DofDrawSettings(preset_style="dark", env_file=None)

    assert settings.preset_style == "dark"
    assert settings.fog_color == (0.1, 0.1, 0.1)


def test_atom_colors_override_preset_colors():
    settings = DofDrawSettings(
        atom_colors={8: (1.0, 0.2, 0.2)},
        env_file=None,
    )

    assert settings.get_atom_color(8) == (1.0, 0.2, 0.2)
    assert settings.get_atom_color(6) == (0.2, 0.2, 0.2)


def test_environment_variables_are_loaded(monkeypatch):
    monkeypatch.setenv("RDKIT_DOF_PRESET_STYLE", "nature")
    monkeypatch.setenv("RDKIT_DOF_FOG_COLOR", "[0.1, 0.2, 0.3]")
    monkeypatch.setenv("RDKIT_DOF_MIN_ALPHA", "0.25")
    monkeypatch.setenv("RDKIT_DOF_DEFAULT_SIZE", "[500, 400]")
    monkeypatch.setenv("RDKIT_DOF_ENABLE_IPYTHON", "false")
    monkeypatch.setenv("RDKIT_DOF_ATOM_COLORS", '{"8": [0.9, 0.1, 0.1]}')

    settings = DofDrawSettings(env_file=None)

    assert settings.preset_style == "nature"
    assert settings.fog_color == (0.1, 0.2, 0.3)
    assert settings.min_alpha == 0.25
    assert settings.default_size == (500, 400)
    assert settings.enable_ipython is False
    assert settings.get_atom_color(8) == (0.9, 0.1, 0.1)


def test_dotenv_file_is_loaded(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "RDKIT_DOF_PRESET_STYLE=jacs",
                "RDKIT_DOF_MIN_ALPHA=0.3",
                "RDKIT_DOF_DEFAULT_SIZE=(600, 500)",
            ]
        ),
        encoding="utf-8",
    )

    settings = DofDrawSettings(env_file=env_file)

    assert settings.preset_style == "jacs"
    assert settings.min_alpha == 0.3
    assert settings.default_size == (600, 500)


def test_explicit_arguments_override_environment(monkeypatch):
    monkeypatch.setenv("RDKIT_DOF_MIN_ALPHA", "0.2")
    monkeypatch.setenv("RDKIT_DOF_ENABLE_IPYTHON", "false")

    settings = DofDrawSettings(
        min_alpha=0.8,
        enable_ipython=True,
        env_file=None,
    )

    assert settings.min_alpha == 0.8
    assert settings.enable_ipython is True


def test_extra_arguments_are_ignored():
    settings = DofDrawSettings(unknown_option=True, env_file=None)

    assert settings.preset_style == "default"


def test_invalid_style_raises_value_error():
    with pytest.raises(ValueError, match="preset_style"):
        DofDrawSettings(preset_style="invalid", env_file=None)


def test_invalid_color_raises_value_error():
    with pytest.raises(ValueError, match="fog_color"):
        DofDrawSettings(fog_color=(0.1, 0.2), env_file=None)


def test_ipython_integration_keeps_sdf_iprop_table_with_dof_svg(
    monkeypatch, mocker, tmp_path
):
    formatters = pytest.importorskip("IPython.core.formatters")
    ipython_console = import_module("rdkit.Chem.Draw.IPythonConsole")
    source_mol = Chem.MolFromSmiles("CCO")
    source_mol.SetProp("_Name", "ethanol")
    source_mol.SetProp("atom.iprop.score", "1 2 3")
    source_mol.SetProp("unsafe<name", "<script>alert('x')</script>")
    sdf_file = tmp_path / "with_iprop.sdf"
    writer = Chem.SDWriter(str(sdf_file))
    writer.write(source_mol)
    writer.close()
    mol = Chem.SDMolSupplier(str(sdf_file))[0]
    assert mol is not None
    assert mol.HasProp("atom.iprop.score")

    display_formatter = formatters.DisplayFormatter()
    shell = SimpleNamespace(display_formatter=display_formatter)
    monkeypatch.setattr("IPython.core.getipython.get_ipython", lambda: shell)
    monkeypatch.setattr(ipython_console, "ipython_showProperties", True)
    monkeypatch.setattr(ipython_console, "ipython_maxProperties", -1)
    mol_to_dof_image = mocker.patch(
        "rdkit_dof.core.MolToDofImage",
        return_value="<?xml version='1.0'?><svg>DOF</svg>",
    )

    settings = DofDrawSettings(env_file=None)
    settings.enable_ipython_integration(True)

    mime_bundle, _ = display_formatter.format(mol)
    html_output = mime_bundle["text/html"]
    assert "<svg>DOF</svg>" in html_output
    assert "<?xml" not in html_output
    assert "data:image/png;base64," not in html_output
    assert "atom.iprop.score" in html_output
    assert "1 2 3" in html_output
    assert "unsafe&lt;name" in html_output
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in html_output
    mol_to_dof_image.assert_any_call(
        mol,
        legend="ethanol",
        use_svg=True,
        return_image=False,
        settings=settings,
    )


def test_ipython_integration_uses_svg_only_without_properties(monkeypatch, mocker):
    formatters = pytest.importorskip("IPython.core.formatters")
    ipython_console = import_module("rdkit.Chem.Draw.IPythonConsole")
    svg_formatter = formatters.SVGFormatter()
    html_formatter = formatters.HTMLFormatter()

    def previous_svg_formatter(mol):
        return "<svg>RDKit</svg>"

    def previous_html_formatter(mol):
        return "<div>RDKit</div>"

    svg_formatter.for_type(Chem.Mol, previous_svg_formatter)
    html_formatter.for_type(Chem.Mol, previous_html_formatter)
    display_formatter = SimpleNamespace(
        formatters={
            "image/svg+xml": svg_formatter,
            "text/html": html_formatter,
        }
    )
    shell = SimpleNamespace(display_formatter=display_formatter)
    monkeypatch.setattr("IPython.core.getipython.get_ipython", lambda: shell)
    monkeypatch.setattr(ipython_console, "ipython_showProperties", True)
    mocker.patch("rdkit_dof.core.MolToDofImage", return_value="<svg>DOF</svg>")
    mol = Chem.MolFromSmiles("CCO")

    settings = DofDrawSettings(env_file=None)
    settings.enable_ipython_integration(True)

    assert html_formatter(mol) is None
    assert svg_formatter(mol) == "<svg>DOF</svg>"

    settings.enable_ipython_integration(False)
    assert svg_formatter.type_printers[Chem.Mol] is previous_svg_formatter
    assert html_formatter.type_printers[Chem.Mol] is previous_html_formatter
    assert Chem.RWMol not in svg_formatter.type_printers
    assert Chem.RWMol not in html_formatter.type_printers
