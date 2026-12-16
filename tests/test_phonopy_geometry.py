from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from negfpy.io import read_ifc
from negfpy.workflows.ifc_bulk import run_ifc_bulk


def _cell_inputs(folder: Path) -> dict[str, object]:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "POSCAR").write_text(
        "Unit cell\n1.0\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n",
        encoding="utf-8",
    )
    (folder / "SPOSCAR").write_text(
        "Supercell\n1.0\n4 0 0\n0 1 0\n0 0 1\nSi\n4\nDirect\n"
        "0 0 0\n0.25 0 0\n0.5 0 0\n0.75 0 0\n",
        encoding="utf-8",
    )
    lines = ["4 4"]
    for i in range(4):
        for j in range(4):
            lines.append(f"{i + 1} {j + 1}")
            separation = (j - i) % 4
            factor = 2.0 if separation == 0 else -1.0 if separation in (1, 3) else 0.0
            for row in factor * np.eye(3):
                lines.append(" ".join(str(value) for value in row))
    (folder / "FORCE_CONSTANTS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "force_constants_path": folder / "FORCE_CONSTANTS",
        "unitcell_poscar": folder / "POSCAR",
        "supercell_poscar": folder / "SPOSCAR",
    }


def test_explicit_cells_preserve_existing_phonopy_mapping(tmp_path: Path) -> None:
    source = _cell_inputs(tmp_path)
    explicit = read_ifc(source, reader="phonopy")
    original = read_ifc(
        {"force_constants_path": source["force_constants_path"],
         "poscar_path": source["supercell_poscar"], "supercell": [4, 1, 1]},
        reader="phonopy",
    )
    assert explicit.metadata["supercell_repeats"] == (4, 1, 1)
    assert explicit.metadata["unitcell_geometry_validated"] is True
    np.testing.assert_array_equal(explicit.masses, original.masses)
    np.testing.assert_array_equal(explicit.atom_positions, original.atom_positions)
    for new, old in zip(explicit.terms, original.terms):
        assert (new.dx, new.dy, new.dz) == (old.dx, old.dy, old.dz)
        np.testing.assert_array_equal(new.block, old.block)


@pytest.mark.parametrize("scale", ["2.0", "-1.0"])
def test_explicit_cells_honor_poscar_scale_for_cartesian_positions(
    tmp_path: Path, scale: str,
) -> None:
    source = _cell_inputs(tmp_path)
    Path(source["unitcell_poscar"]).write_text(
        f"Unit cell\n{scale}\n0.5 0 0\n0 0.5 0\n0 0 0.5\n"
        "Si\n1\nCartesian\n0.125 0 0\n",
        encoding="utf-8",
    )
    supercell = Path(source["supercell_poscar"])
    supercell.write_text(
        "Supercell\n1.0\n4 0 0\n0 1 0\n0 0 1\nSi\n4\nDirect\n"
        "0.0625 0 0\n0.3125 0 0\n0.5625 0 0\n0.8125 0 0\n",
        encoding="utf-8",
    )
    result = read_ifc(source, reader="phonopy")
    assert result.metadata["supercell_repeats"] == (4, 1, 1)
    np.testing.assert_allclose(result.atom_positions, [[0.25, 0.0, 0.0]])


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("1 0 0\n0 1", "1.1 0 0\n0 1", "diagonal integer expansion"),
        ("Si\n1", "C\n1", "species/coordinates"),
        ("Direct\n0 0 0", "Direct\n0.1 0 0", "species/coordinates"),
    ],
)
def test_explicit_cells_reject_inconsistent_geometry(
    tmp_path: Path, old: str, new: str, message: str,
) -> None:
    source = _cell_inputs(tmp_path)
    unitcell = Path(source["unitcell_poscar"])
    unitcell.write_text(unitcell.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_ifc(source, reader="phonopy")


@pytest.mark.parametrize("repeats", [[4.5, 1, 1], [True, 1, 1], [2, 1, 1]])
def test_explicit_cells_reject_invalid_repeats(tmp_path: Path, repeats: list) -> None:
    source = _cell_inputs(tmp_path)
    source["supercell"] = repeats
    with pytest.raises(ValueError, match="repeats"):
        read_ifc(source, reader="phonopy")


@pytest.mark.parametrize("mode", ["flat", "study", "inplace"])
def test_single_json_run_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    case = tmp_path / "case"
    _cell_inputs(case)
    config = {
        "run": {
            "name": "../portable", "calculation": "dispersion",
            "output_mode": "flat" if mode == "inplace" else mode,
            "output_dir": "." if mode == "inplace" else "results",
            "studies_root": "studies",
            "timestamped_run_dir": False, "write_plot": False,
        },
        "ifc": {
            "reader": "phonopy", "path": "FORCE_CONSTANTS",
            "unitcell_poscar": "POSCAR", "supercell_poscar": "SPOSCAR",
        },
        "model": {"principal_layer_size": 2, "n_layers": 2},
        "kmesh": {"dimension": 1, "nk": 1, "nk_low": 1},
        "dispersion": {"n_kx": 3, "kpar": []},
    }
    config_path = case / "input.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    original_input = config_path.read_bytes()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    report = run_ifc_bulk(config_path)
    expected_root = case if mode == "inplace" else case / ("results" if mode == "flat" else "studies")
    report_path = Path(report["outputs"]["report"])
    assert report_path.resolve().is_relative_to(expected_root.resolve())
    assert config_path.read_bytes() == original_input
    assert not list(elsewhere.iterdir())
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["outputs"] == report["outputs"]
    assert saved["provenance"]["workspace"] in {None, str(Path(__file__).resolve().parents[1])}
    assert saved["provenance"]["workspace"] != str(elsewhere)
    assert saved["ifc"]["metadata"]["unitcell_geometry_validated"] is True
    assert set(saved["ifc"]["input_files"]) == {"ifc", "unitcell_poscar", "supercell_poscar"}
    assert Path(saved["outputs"]["data"]).is_file()
