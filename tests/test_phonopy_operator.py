"""Check Phonopy Fourier operators and the TaN ballistic channel count."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from negfpy.io import read_ifc
from negfpy.modeling import BuildConfig
from negfpy.modeling.builders import build_material_kspace_params
from negfpy.modeling.schema import IFCData
from negfpy.models import MaterialKspaceParams
from negfpy.workflows import ifc_bulk


@pytest.fixture(scope="module")
def tan_ifc() -> IFCData:
    """Use the portable supplied material, not machine-specific study paths."""
    folder = Path(__file__).resolve().parents[1] / "examples" / "tan"
    return read_ifc(
        {
            "force_constants_path": folder / "FORCE_CONSTANTS",
            "unitcell_poscar": folder / "POSCAR",
            "supercell_poscar": folder / "SPOSCAR",
            "supercell": [4, 4, 4],
        },
        reader="phonopy",
    )


def _legacy_config(*, hermitian: bool) -> BuildConfig:
    return BuildConfig(
        principal_layer_size=4,
        auto_principal_layer_enlargement=True,
        infer_fc01_from_negative_dx=True,
        enforce_hermitian_fc00=hermitian,
        nyquist_split_half=True,
        dtype="complex128",
    )


def _primitive_matrix(ifc: IFCData, kx: float, ky: float, kz: float) -> np.ndarray:
    """Direct Fourier sum, independent of all principal-layer builders."""
    ndof = len(ifc.masses) * ifc.dof_per_atom
    phi = np.zeros((ndof, ndof), dtype=np.complex128)
    for term in ifc.terms:
        phase = np.exp(1j * (term.dx * kx + term.dy * ky + term.dz * kz))
        phi += np.asarray(term.block) * phase
    invsqrt = 1.0 / np.sqrt(np.repeat(ifc.masses, ifc.dof_per_atom))
    return invsqrt[:, None] * phi * invsqrt[None, :]


def _grouped_matrix(params: MaterialKspaceParams, kx: float, ky: float, kz: float) -> np.ndarray:
    def fourier(terms: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
        block = np.zeros((params.ndof, params.ndof), dtype=np.complex128)
        for (dy, dz), value in terms.items():
            block += value * np.exp(1j * (dy * ky + dz * kz))
        return block

    assert params.fc10_terms is not None
    phi = (
        fourier(params.fc00_terms)
        + np.exp(1j * kx) * fourier(params.fc01_terms)
        + np.exp(-1j * kx) * fourier(params.fc10_terms)
    )
    invsqrt = 1.0 / np.sqrt(np.repeat(params.masses, params.dof_per_atom))
    return invsqrt[:, None] * phi * invsqrt[None, :]


def _folded_reference(
    ifc: IFCData, kx: float, ky: float, kz: float, *, hermitian: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Four primitive Bloch sectors and their exact folding transformation."""
    cell_ndof = len(ifc.masses) * ifc.dof_per_atom
    n_cells = 4
    expected = np.zeros((n_cells * cell_ndof,) * 2, dtype=np.complex128)
    unitary = np.zeros_like(expected)
    for sector in range(n_cells):
        primitive_kx = (kx + 2.0 * np.pi * sector) / n_cells
        block = _primitive_matrix(ifc, primitive_kx, ky, kz)
        if hermitian:
            # Phonopy's final-D convention, not self-Hermitization at fixed R.
            block = 0.5 * (block + block.conj().T)
        column = slice(sector * cell_ndof, (sector + 1) * cell_ndof)
        expected[column, column] = block
        for cell in range(n_cells):
            row = slice(cell * cell_ndof, (cell + 1) * cell_ndof)
            unitary[row, column] = (
                np.eye(cell_ndof) * np.exp(1j * primitive_kx * cell) / np.sqrt(n_cells)
            )
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(len(unitary)), atol=2e-15)
    return expected, unitary


@pytest.mark.parametrize(
    ("kx", "ky", "kz"),
    [(0.7, np.pi / 12.0, np.pi / 12.0), (2.1, 0.7, 1.1)],
)
def test_resolved_phonopy_false_preserves_raw_fourier_operator(
    tan_ifc: IFCData, kx: float, ky: float, kz: float,
) -> None:
    params = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=False))
    expected, unitary = _folded_reference(tan_ifc, kx, ky, kz, hermitian=False)
    actual = unitary.conj().T @ _grouped_matrix(params, kx, ky, kz) @ unitary
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=2e-17)


@pytest.mark.parametrize(
    ("kx", "ky", "kz"),
    [(0.7, np.pi / 12.0, np.pi / 12.0), (2.1, 0.7, 1.1)],
)
def test_original_flags_select_phonopy_final_hermitian_operator(
    tan_ifc: IFCData, kx: float, ky: float, kz: float,
) -> None:
    original = [np.asarray(term.block).copy() for term in tan_ifc.terms]
    with pytest.warns(UserWarning, match="full dynamical matrix"):
        params = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=True))
    expected, unitary = _folded_reference(tan_ifc, kx, ky, kz, hermitian=True)
    actual = unitary.conj().T @ _grouped_matrix(params, kx, ky, kz) @ unitary
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=2e-17)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=3e-12, atol=2e-17)
    # Keep the original raw-source audit evidence unchanged.
    for term, before in zip(tan_ifc.terms, original):
        np.testing.assert_array_equal(term.block, before)


def test_phonopy_hermitian_convention_pairs_interlayer_translations(tan_ifc: IFCData) -> None:
    raw = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=False))
    with pytest.warns(UserWarning, match="full dynamical matrix"):
        paired = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=True))
    assert raw.fc10_terms is not None and paired.fc10_terms is not None
    # This example has a small raw reciprocity residual. A fix confined to
    # fc00 would miss the required final-D averaging in interlayer blocks.
    assert any(
        not np.array_equal(raw.fc01_terms[key], paired.fc01_terms[key])
        for key in raw.fc01_terms
    )
    for key, block in paired.fc01_terms.items():
        partner_key = (-key[0], -key[1])
        np.testing.assert_allclose(
            block, paired.fc10_terms[partner_key].conj().T, rtol=3e-12, atol=2e-17,
        )


@pytest.mark.parametrize("hermitian", [False, True])
@pytest.mark.filterwarnings("ignore:For Phonopy shortest images:UserWarning")
def test_resolved_phonopy_transverse_controls_leave_all_terms_intact(
    tan_ifc: IFCData, hermitian: bool,
) -> None:
    params = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=hermitian))
    result, _nyquist_info, pm_info = ifc_bulk._apply_transverse_stability_controls(
        params, ifc_metadata=dict(tan_ifc.metadata), drop_nyquist=False,
    )
    assert pm_info["enabled"] is False
    np.testing.assert_array_equal(result.masses, params.masses)
    assert result.onsite_pinning == params.onsite_pinning
    for name in ("fc00_terms", "fc01_terms", "fc10_terms"):
        before, after = getattr(params, name), getattr(result, name)
        assert before is not None and after is not None
        assert before.keys() == after.keys()
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])


def test_resolved_images_reject_signed_grid_drop(tan_ifc: IFCData) -> None:
    params = build_material_kspace_params(tan_ifc, _legacy_config(hermitian=False))
    with pytest.raises(ValueError, match="drop_nyquist_transverse"):
        ifc_bulk._apply_transverse_stability_controls(
            params, ifc_metadata=tan_ifc.metadata, drop_nyquist=True,
        )


def _tan_config(tmp_path: Path, *, strict: bool) -> Path:
    folder = Path(__file__).resolve().parents[1] / "examples" / "tan"
    cfg = json.loads((folder / "check_178.json").read_text())
    cfg["run"].update(output_dir=str(tmp_path / "results"), release_preflight=strict)
    for key in ("path", "unitcell_poscar", "supercell_poscar"):
        cfg["ifc"][key] = str(folder / cfg["ifc"][key])
    path = tmp_path / "check.json"
    path.write_text(json.dumps(cfg))
    return path


def test_strict_preflight_rejects_phonopy_averaging(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="enforce_hermitian_fc00"):
        ifc_bulk.run_ifc_bulk(_tan_config(tmp_path, strict=True))


def test_tan_transmission_matches_forward_channel_count(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="full dynamical matrix"):
        report = ifc_bulk.run_ifc_bulk(_tan_config(tmp_path, strict=False))
    assert not report["ifc"]["audit"]["raw"]["reciprocal_valid"]
    assert report["ifc"]["audit"]["final"]["reciprocal_valid"]
    assert not report["provenance"]["release_preflight"]["release_certified"]
    correction = report["ifc"]["phonopy_hermitian_correction"]
    assert 0 < correction["relative_frobenius_change"] < 1e-4
    assert report["ifc"]["operator_audit"]["checks"]["blocks_exact"]
    assert report["model"]["skipped_signed_grid_controls"] == [
        "infer_fc01_from_negative_dx", "nyquist_split_half",
    ]
    assert not report["model"]["pm_symmetry"]["transverse_nyquist_split"]["enabled"]
    table = np.loadtxt(report["outputs"]["data"])
    assert table[1, 2] == pytest.approx(178.42973127, abs=1e-7)
    # Independent positive-velocity Bloch mode count for the supplied IFCs.
    assert table[1, 3] == pytest.approx(248 / 144, abs=5e-7)
    diag = json.loads(Path(report["outputs"]["eta_diagnostics"]).read_text())
    point, = diag["eta_records"]
    assert point["n_success_kpoints"] == point["n_total_kpoints"] == 144
    assert point["max_eta_used"] == pytest.approx(1e-8, rel=1e-12)
