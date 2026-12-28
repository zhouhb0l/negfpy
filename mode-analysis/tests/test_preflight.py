"""Malformed inputs, replay bounds and reference binding."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mode_analysis import cli, config, reference, runner


def _settings():
    return {"schema": "negf.mode-analysis.input.v1", "run": {"name": "check"},
            "saved_image_ifc2": {"sha256": "a"*64, "path": "ifc2.hdf5"},
            "analysis": {"frequency_policy": "all_original_positive_nodes", "temperature_k": 300.,
                         "caroli_eta": 1e-8, "flux_tolerance": 1e-7, "caroli_tolerance": 1e-4,
                         "max_frequency_nodes": 17, "max_q_points": 4},
            "model": {"n_layers": 3}, "omega": {"n_points": 17, "fmax_cm1": 1700.},
            "kmesh": {"dimension": 1, "nk": 2},
            "solver": {"eta_fixed": 1e-5, "surface_gf_method": "generalized_eigen_svd"}}


@pytest.mark.parametrize("section,field,value", [
    ("analysis", "temperature_k", True), ("analysis", "max_frequency_nodes", 18),
    ("analysis", "max_q_points", 5), ("analysis", "caroli_tolerance", .01),
    ("analysis", "flux_tolerance", 1.), ("analysis", "two_dimensional", "false"),
    ("saved_image_ifc2", "sha256", None), ("saved_image_ifc2", "sha256", "invalid"),
    ("model", "n_layers", 1.5), ("kmesh", "nk", 1_000_000),
    ("omega", "n_points", 18), ("omega", "min", -1.), ("omega", "max", 1.),
    ("solver", "eta_device", 1e-8), ("solver", "eta_fixed", 0.),
])
def test_reject_invalid_controls_before_model_load(section, field, value):
    cfg = _settings()
    config.validate_config(cfg)
    cfg[section][field] = value
    with pytest.raises(ValueError):
        config.validate_config(cfg)


def test_ambiguous_source_rejected():
    with pytest.raises(ValueError, match="exactly one"):
        config.validate_config(_settings() | {"harmonic_input": "other.json"})


@pytest.mark.parametrize("mesh", [[], [(0.,), (2*np.pi,)], [(np.nan,)]])
def test_mesh_cannot_vacuously_pass_or_double_count_q(mesh):
    model = SimpleNamespace(frequencies=[0., 1., 2.], kmesh={"low": {"kpoints": mesh}})
    with pytest.raises(ValueError, match="transverse mesh"):
        runner._grid(model, _settings()["analysis"])


@pytest.mark.parametrize("bad", ['{"x":null,"x":1}', '{"x":NaN}', '{"x":1e999}', '['])
def test_invalid_json_exits_cleanly_without_results(tmp_path, capsys, bad):
    source = tmp_path / "invalid.json"
    source.write_text(bad)
    with pytest.raises(SystemExit) as error:
        cli.main([str(source), "--output-dir", str(tmp_path / "out")])
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_reference_pin_rejects_different_source_before_import(tmp_path):
    module = tmp_path / "src/negfpy/core/negf.py"
    module.parent.mkdir(parents=True)
    module.write_text("raise AssertionError('never import mismatched code')")
    (tmp_path / "SOURCE_PROVENANCE.json").write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        reference.verify_reference(tmp_path)


def test_runtime_manifest_omits_unrelated_sibling_packages_and_tests():
    manifest = runner.analysis_identity()
    assert "mode_analysis/scattering.py" in manifest
    assert all(Path(key).parent == Path("mode_analysis") for key in manifest)


@pytest.mark.parametrize("field", ["analysis", "run", "model", "kmesh", "saved_image_ifc2", "solver"])
def test_malformed_section_rejected(field):
    with pytest.raises(ValueError):
        config.validate_config(_settings() | {field: None})


def test_existing_output_is_never_replaced(tmp_path, capsys):
    import json

    path = tmp_path / "input.json"
    path.write_text(json.dumps(_settings() | {"harmonic_root": "unused"}))
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "report.json"
    sentinel.write_text("previous validated result")
    with pytest.raises(SystemExit) as error:
        cli.main([str(path), "--output-dir", str(output)])
    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert sentinel.read_text() == "previous validated result"


def test_verified_reference_rejects_loaded_namespace_from_another_checkout(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    module = tmp_path / "src/negfpy/core/negf.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fixture")
    (tmp_path / "SOURCE_PROVENANCE.json").write_text("{}")
    identity = reference.source_identity(tmp_path)
    encoded = json.dumps(identity["python_sources"], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(reference, "PYTHON_DIGEST", hashlib.sha256(encoded.encode()).hexdigest())
    monkeypatch.setattr(reference, "PROVENANCE_DIGEST", identity["source_provenance_sha256"])
    monkeypatch.setitem(sys.modules, "negfpy", SimpleNamespace(__file__=str(tmp_path / "wrong.py")))
    with pytest.raises(ValueError, match="different negfpy"):
        reference.verify_reference(tmp_path)
