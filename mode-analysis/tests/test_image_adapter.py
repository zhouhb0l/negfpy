"""Small synthetic image archives test units and exact long-range support."""
from __future__ import annotations

import json

import numpy as np
import pytest

import h5py

from mode_analysis.image_adapter import load_image_model, read_image_archive
from mode_analysis.adapter import sha256


def _archive(path, *, damage_reciprocity=False):
    images = np.array([[-2, 0, 0], [-1, 0, 0], [0, 0, 0],
                       [1, 0, 0], [2, 0, 0]], dtype=np.int64)
    blocks = np.array([-0.7*np.eye(3), -0.3*np.eye(3), 2*np.eye(3),
                       -0.3*np.eye(3), -0.7*np.eye(3)])
    if damage_reciprocity:
        blocks[-1, 0, 1] = 0.2
    with h5py.File(path, "w") as output:
        output.attrs["schema"] = "negfpy.material-test-ifc2.v1"
        output.attrs["complete"] = True
        output.attrs["metadata_json"] = json.dumps({"complete": True, "passed": True,
                                                     "source": "synthetic test"})
        for name, value in (("images", images), ("blocks_ev_A2", blocks),
                            ("masses_amu", [12.0]),
                            ("cell_rows_angstrom", np.eye(3)),
                            ("fractional_positions", np.zeros((1, 3)))):
            output.create_dataset(name, data=value)
        output.create_dataset("symbols", data=np.array(["C"], dtype=h5py.string_dtype()))
    return blocks


def test_image_adapter_preserves_range_and_physical_frequency_units(tmp_path):
    archive = tmp_path / "ifc2.hdf5"
    _archive(archive)
    root = tmp_path / "harmonic-source"
    root.mkdir()
    (root / "SOURCE_PROVENANCE.json").write_text("{}")
    config = {"model": {"n_layers": 2},
              "omega": {"n_points": 3, "fmax_cm1": 100, "auto_max": False},
              "kmesh": {"dimension": 0}}
    model = load_image_model(root, archive, config, expected_sha256=sha256(archive))
    assert model.principal_cells == 2
    assert model.params.ndof == 6
    assert model.audits["operator"]["passed"]
    assert model.provenance["model_mapping"]["input_image_count"] == 5
    assert model.provenance["model_mapping"]["all_images_retained"]
    # Project a known primitive Bloch wave through the grouped representation.
    # The analytic stencil includes the full range-two spring, so dropping it
    # or changing a factor/sign in grouping or units fails this independent check.
    k = 0.43
    d0, d1, dm1 = model.left.blocks((0.0, 0.0))
    grouped = d0 + d1*np.exp(2j*k) + dm1*np.exp(-2j*k)
    expansion = np.kron(np.array([[1.0], [np.exp(1j*k)]])/np.sqrt(2), np.eye(3))
    primitive = expansion.conj().T @ grouped @ expansion
    from negfpy.modeling import qe_omega_to_rad_s
    physical = primitive * float(qe_omega_to_rad_s(1.0))**2
    expected_scalar = ((2 - 0.6*np.cos(k) - 1.4*np.cos(2*k))
                       * 1.602176634e-19 / (1e-20 * 12 * 1.66053906660e-27))
    np.testing.assert_allclose(physical, expected_scalar*np.eye(3), rtol=3e-14,
                               atol=abs(expected_scalar)*1e-14)


def test_image_archive_hash_mismatch_is_rejected(tmp_path):
    archive = tmp_path / "ifc2.hdf5"
    _archive(archive)
    with pytest.raises(ValueError, match="SHA256"):
        read_image_archive(archive, expected_sha256="0"*64)


def test_image_archive_reciprocity_failure_is_rejected_without_repair(tmp_path):
    archive = tmp_path / "ifc2.hdf5"
    original = _archive(archive, damage_reciprocity=True)
    with pytest.raises(ValueError, match="reciprocity"):
        read_image_archive(archive)
    with h5py.File(archive, "r") as saved:
        np.testing.assert_array_equal(saved["blocks_ev_A2"][:], original)


def test_image_archive_external_storage_is_rejected(tmp_path):
    archive, external = tmp_path / "ifc2.hdf5", tmp_path / "external.h5"
    _archive(archive)
    with h5py.File(external, "w") as output:
        output.create_dataset("masses", data=[12.0])
    with h5py.File(archive, "a") as output:
        del output["masses_amu"]
        output["masses_amu"] = h5py.ExternalLink(str(external), "masses")
    with pytest.raises(ValueError, match="internal datasets"):
        read_image_archive(archive)


def test_image_adapter_refuses_grouping_that_would_drop_long_range_terms(tmp_path):
    archive = tmp_path / "ifc2.hdf5"
    _archive(archive)
    config = {"model": {"principal_layer_size": 1},
              "omega": {"n_points": 3, "fmax_cm1": 100, "auto_max": False},
              "kmesh": {"dimension": 0}}
    with pytest.raises(ValueError, match="complete saved IFC2 image range"):
        load_image_model(tmp_path, archive, config)
