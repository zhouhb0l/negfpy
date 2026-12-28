"""Synthetic adapter regressions, without material or transport runs."""
import json

import h5py
import numpy as np
import pytest

from mode_analysis import adapter, image_adapter


def _config():
    return {"model": {"n_layers": 1}, "omega": {"n_points": 3, "fmax_cm1": 100.0},
            "kmesh": {"dimension": 0}}


def _archive(path, masses=(12.0,), extent=1, metadata=None):
    coupling = np.eye(3*len(masses))
    if len(masses) == 2:
        coupling[0, 3] = coupling[3, 0] = 0.1
    blocks = np.array([-coupling, 2*coupling, -coupling])
    with h5py.File(path, "w") as output:
        output.attrs["schema"] = image_adapter.SCHEMA
        output.attrs["complete"] = True
        output.attrs["metadata_json"] = metadata or json.dumps({"passed": True, "complete": True})
        for name, value in (("images", [[-extent, 0, 0], [0, 0, 0], [extent, 0, 0]]),
                            ("blocks_ev_A2", blocks), ("masses_amu", masses),
                            ("cell_rows_angstrom", np.eye(3)),
                            ("fractional_positions", np.zeros((len(masses), 3)))):
            output.create_dataset(name, data=value)
        output.create_dataset("symbols", data=np.array(["C"]*len(masses), dtype=h5py.string_dtype()))
    return blocks


def test_input_receipts_reject_replaced_files(tmp_path):
    path = tmp_path/"ifc.dat"
    path.write_bytes(b"evaluated")
    paths = {"ifc": path}
    receipt = adapter.pin_inputs(paths)
    replacement = tmp_path/"replacement"
    replacement.write_bytes(b"unevaluated")
    replacement.replace(path)
    with pytest.raises(ValueError, match="changed during model loading"):
        adapter.verify_inputs(paths, receipt)


def test_image_hash_covers_bytes_actually_read(tmp_path, monkeypatch):
    path = tmp_path/"ifc2.hdf5"
    _archive(path)
    expected, pin = adapter.sha256(path), image_adapter.pin_inputs

    def change_after_pin(paths):
        receipt = pin(paths)
        with h5py.File(path, "a") as output:
            output["masses_amu"][0] = 13.0
        return receipt

    monkeypatch.setattr(image_adapter, "pin_inputs", change_after_pin)
    with pytest.raises(ValueError, match="changed during model loading"):
        image_adapter.read_image_archive(path, expected_sha256=expected)


@pytest.mark.parametrize("metadata", (
    '{"passed":true,"complete":true,"passed":false}',
    '{"passed":true,"complete":true,"diagnostic":NaN}',
    '{"passed":true,"complete":true,"diagnostic":1e999}',
    '{"passed":true,"complete":true,"ifc_support_cropped":true}',
))
def test_archive_metadata_cannot_override_qualification(tmp_path, metadata):
    path = tmp_path/"ifc2.hdf5"
    _archive(path, metadata=metadata)
    with pytest.raises(ValueError):
        image_adapter.read_image_archive(path)


@pytest.mark.parametrize("dataset,unit", (("blocks_ev_A2", "Ry/bohr^2"), ("masses_amu", "kg")))
def test_archive_units_cannot_contradict_schema(tmp_path, dataset, unit):
    path = tmp_path/"ifc2.hdf5"
    _archive(path)
    with h5py.File(path, "a") as output:
        output[dataset].attrs["units"] = unit
    with pytest.raises(ValueError, match="unit declaration"):
        image_adapter.read_image_archive(path)


def test_mixed_mass_unit_conversion_and_input_path_binding(tmp_path):
    from negfpy.modeling import qe_omega_to_rad_s

    root, path = tmp_path/"source", tmp_path/"ifc2.hdf5"
    root.mkdir()
    (root/"SOURCE_PROVENANCE.json").write_text("{}")
    blocks = _archive(path, masses=(12.0, 32.0))
    model = image_adapter.load_image_model(root, path, _config(), expected_sha256=adapter.sha256(path))
    assert model.input_paths == {"saved_image_ifc2": path.resolve()}
    assert model.provenance["inputs"]["saved_image_ifc2"]["sha256"] == adapter.sha256(path)
    phase = 0.43
    d0, d1, dm1 = model.left.blocks((0.0, 0.0))
    physical = (d0+d1*np.exp(1j*phase)+dm1*np.exp(-1j*phase)) * float(qe_omega_to_rad_s(1.0))**2
    masses_si = np.repeat([12.0, 32.0], 3)*1.66053906660e-27
    phi = blocks[0]*np.exp(-1j*phase)+blocks[1]+blocks[2]*np.exp(1j*phase)
    expected = phi*(1.602176634e-19/1e-20)/np.sqrt(masses_si[:, None]*masses_si[None, :])
    np.testing.assert_allclose(physical, expected, rtol=3e-14, atol=np.max(np.abs(expected))*1e-14)


def test_oversized_grouping_fails_before_builder(tmp_path, monkeypatch):
    import negfpy.modeling.builders

    path = tmp_path/"ifc2.hdf5"
    _archive(path, extent=10**9)

    def forbidden(*args, **kwargs):
        raise AssertionError("Oversized model reached numerical allocation")

    monkeypatch.setattr(negfpy.modeling.builders, "build_material_kspace_params", forbidden)
    with pytest.raises(ValueError, match="bounded adapter numeric budget"):
        image_adapter.load_image_model(tmp_path, path, _config())


def _text_fixture(tmp_path, monkeypatch):
    import negfpy.io
    from negfpy.modeling.schema import IFCData, IFCTerm

    (tmp_path/"SOURCE_PROVENANCE.json").write_text("{}")
    for name in ("FORCE_CONSTANTS", "POSCAR", "SPOSCAR"):
        (tmp_path/name).write_text("synthetic " + name)
    cfg = _config()
    cfg.update({"ifc": {"reader": "phonopy", "path": "FORCE_CONSTANTS",
                        "unitcell_poscar": "POSCAR", "supercell_poscar": "SPOSCAR",
                        "supercell": [1, 1, 1]}, "run": {"release_preflight": True}})
    (tmp_path/"input.json").write_text(json.dumps(cfg))
    raw = IFCData(masses=np.array([1.0]), dof_per_atom=3,
                  terms=(IFCTerm(-1, 0, 0, -np.eye(3)), IFCTerm(0, 0, 0, 2*np.eye(3)),
                         IFCTerm(1, 0, 0, -np.eye(3))),
                  metadata={"source_format": "phonopy_force_constants"},
                  lattice_vectors=np.eye(3), atom_positions=np.zeros((1, 3)), atom_symbols=("C",))
    calls = []

    def read(*args, **kwargs):
        calls.append(True)
        return raw

    monkeypatch.setattr(negfpy.io, "read_ifc", read)
    return cfg, raw, calls


def test_text_model_receipts_cover_config_ifc_and_both_geometry_files(tmp_path, monkeypatch):
    _text_fixture(tmp_path, monkeypatch)
    model = adapter.load_model(tmp_path, "input.json")
    assert set(model.input_paths) == set(model.provenance["inputs"])
    assert set(model.input_paths) == {"harmonic_input", "ifc", "unitcell_poscar", "supercell_poscar"}
    assert all(adapter.sha256(path) == model.provenance["inputs"][name]["sha256"]
               for name, path in model.input_paths.items())


def test_text_loader_does_not_relabel_changed_geometry_with_a_new_hash(tmp_path, monkeypatch):
    import negfpy.io
    _, raw, _ = _text_fixture(tmp_path, monkeypatch)

    def changed(*args, **kwargs):
        (tmp_path/"POSCAR").write_text("different geometry after reader evaluation")
        return raw

    monkeypatch.setattr(negfpy.io, "read_ifc", changed)
    with pytest.raises(ValueError, match="changed during model loading"):
        adapter.load_model(tmp_path, "input.json")


@pytest.mark.parametrize("invalid", (True, 1.5))
def test_nested_text_settings_are_checked_before_reading_ifcs(tmp_path, monkeypatch, invalid):
    cfg, _, calls = _text_fixture(tmp_path, monkeypatch)
    cfg["model"]["n_layers"] = invalid
    (tmp_path/"input.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="integer"):
        adapter.load_model(tmp_path, "input.json")
    assert calls == []


@pytest.mark.parametrize("setting", ["enforce_hermitian_fc00", "infer_fc01_from_negative_dx",
                                      "nyquist_split_half", "drop_nyquist_transverse"])
def test_text_replay_refuses_to_repair_or_crop_the_model(tmp_path, monkeypatch, setting):
    cfg, _, _ = _text_fixture(tmp_path, monkeypatch)
    cfg["model"][setting] = True
    (tmp_path / "input.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="without inference"):
        adapter.load_model(tmp_path, "input.json")
