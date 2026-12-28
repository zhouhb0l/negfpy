"""Version-bound, read-only adapter to the existing harmonic IFC pipeline."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_stamp(path: Path) -> tuple:
    stat = path.stat()
    if not path.is_file():
        raise ValueError("A regular input file is required: " + path.name)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def pin_inputs(paths: dict[str, Path]) -> dict[str, tuple[str, tuple]]:
    """Bind hashes to stable files before any reader evaluates their contents."""
    receipts = {}
    for name, path in paths.items():
        before = _file_stamp(path)
        digest = sha256(path)
        if _file_stamp(path) != before:
            raise ValueError("Input changed while its SHA256 was being recorded: " + name)
        receipts[name] = digest, before
    return receipts


def verify_inputs(paths: dict[str, Path], receipts: dict[str, tuple[str, tuple]]) -> None:
    """Reject changed/replaced files rather than crediting unevaluated bytes."""
    for name, path in paths.items():
        digest, stamp = receipts[name]
        if _file_stamp(path) != stamp or sha256(path) != digest or _file_stamp(path) != stamp:
            raise ValueError("Input changed during model loading: " + name)


def _complete_grouping(ifc, controls: dict, n_layers: int, *, max_bytes=128*1024**2) -> int:
    """Admit complete grouping without dropping long-range source images."""
    extent = max(1, max(abs(int(term.dx)) for term in ifc.terms))
    requested = controls.get("principal_layer_size")
    automatic = controls.get("auto_principal_layer_enlargement", True)
    grouping = requested if requested is not None else extent if automatic else 1
    if (isinstance(grouping, bool) or not isinstance(grouping, (int, np.integer))
            or grouping < extent):
        raise ValueError("Principal-layer grouping must retain the complete saved IFC2 image range.")
    dimension = int(grouping) * len(ifc.masses) * int(ifc.dof_per_atom)
    # This is a lower bound on numeric block storage, not a complete peak-RSS
    # estimate. Fail before the existing builder can allocate an oversized PL.
    minimum_block_bytes = 16 * dimension**2 * (3 + max(1, 2*n_layers-1))
    if minimum_block_bytes > max_bytes:
        raise ValueError("Complete principal-layer blocks exceed the bounded adapter numeric budget.")
    return int(grouping)


def validate_adapter_controls(cfg: dict) -> None:
    """Reject implicit casts and unsupported precision/model interpretations."""
    model = cfg["model"]
    for name in ("auto_principal_layer_enlargement", "infer_fc01_from_negative_dx",
                 "enforce_hermitian_fc00", "nyquist_split_half", "drop_nyquist_transverse"):
        if name in model and type(model[name]) is not bool:
            raise ValueError("model." + name + " must be a boolean.")
    if model.get("dtype", "complex128") != "complex128":
        raise ValueError("Mode analysis preserves the selected complex128 model precision.")
    if "release_preflight" in cfg.get("run", {}) and type(cfg["run"]["release_preflight"]) is not bool:
        raise ValueError("run.release_preflight must be a boolean.")


@dataclass
class HarmonicModel:
    params: object
    device: object
    left: object
    right: object
    coupling_left: object
    coupling_right: object
    frequencies: np.ndarray
    kmesh: dict
    lattice_angstrom: np.ndarray
    primitive_atoms: int
    principal_cells: int
    provenance: dict
    audits: dict
    original_config: dict
    input_paths: dict[str, Path] | None = None


def source_identity(root: Path) -> dict:
    entries = {p.relative_to(root).as_posix(): sha256(p)
               for p in sorted((root / "src" / "negfpy").rglob("*.py"))}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"git_revision": commit, "python_sources": entries,
            "source_provenance_sha256": sha256(root / "SOURCE_PROVENANCE.json")}


def load_model(root: Path, input_relative: str) -> HarmonicModel:
    """Follow the selected harmonic runner's input/operator path, without running it.

    Existing explicit mapping controls are replayed and recorded. No new IFC
    fitting, ASR correction, range change or physical-kernel repair is added.
    """
    from .config import read_json, validate_model_settings
    from negfpy.io import read_ifc
    from negfpy.modeling import BuildConfig
    from negfpy.modeling.builders import build_material_kspace_params
    from negfpy.modeling.validators import audit_ifc_data
    from negfpy.models import material_kspace_device
    from negfpy.workflows import ifc_bulk as w

    root = Path(root)
    source_path = (root / input_relative).resolve()
    config_receipt = pin_inputs({"harmonic_input": source_path})
    cfg = read_json(source_path)
    validate_model_settings(cfg)
    validate_adapter_controls(cfg)
    icfg, mcfg = cfg["ifc"], cfg["model"]
    if not isinstance(icfg.get("path"), str) or not icfg["path"].strip():
        raise ValueError("A nonempty harmonic IFC path is required.")
    if "enforce_asr" in icfg and type(icfg["enforce_asr"]) is not bool:
        raise ValueError("ifc.enforce_asr must be a boolean.")
    for key in ("left_path", "center_path", "right_path"):
        if key in icfg:
            if not isinstance(icfg[key], str) or not icfg[key].strip():
                raise ValueError("A nonempty IFC path is required for " + key)
            if (source_path.parent / icfg[key]).resolve() != (source_path.parent / icfg["path"]).resolve():
                raise ValueError("The selected bulk runner supports identical left/center/right IFC inputs only.")
    if icfg.get("enforce_asr", False):
        raise ValueError("Prototype requires an uncorrected IFC input (enforce_asr=false).")
    if any(icfg.get(k) is not None for k in ("dy_cutoff", "dz_cutoff")):
        raise ValueError("Prototype preserves complete IFC support; transverse cuts are unsupported.")
    if mcfg.get("mass_mode", "ifc") != "ifc" or mcfg.get("onsite_pinning", 0) != 0:
        raise ValueError("Prototype requires physical IFC masses and zero onsite pinning.")
    source = {"force_constants_path": (source_path.parent / icfg["path"]).resolve()}
    paths = {"harmonic_input": source_path, "ifc": source["force_constants_path"]}
    if not isinstance(icfg.get("reader", "qe"), str):
        raise ValueError("The harmonic IFC reader must be a string.")
    reader = icfg.get("reader", "qe").strip().lower()
    if reader == "phonopy":
        for key in ("unitcell_poscar", "supercell_poscar", "poscar_path"):
            if icfg.get(key) is not None:
                if not isinstance(icfg[key], str) or not icfg[key].strip():
                    raise ValueError("A nonempty geometry path is required for " + key)
                source[key] = (source_path.parent / icfg[key]).resolve()
                paths[key] = source[key]
        if "supercell" in icfg:
            repeats = icfg["supercell"]
            if (not isinstance(repeats, list) or len(repeats) != 3
                    or any(type(value) is not int or value <= 0 for value in repeats)):
                raise ValueError("Phonopy supercell repeats must be three positive integers.")
            source["supercell"] = icfg["supercell"]
    elif reader != "qe":
        raise ValueError("Only the selected phonopy and qe readers are supported.")
    elif any(icfg.get(key) is not None for key in
             ("unitcell_poscar", "supercell_poscar", "poscar_path", "supercell")):
        raise ValueError("Explicit POSCAR geometry requires the phonopy reader.")
    receipts = pin_inputs({key: path for key, path in paths.items() if key != "harmonic_input"})
    receipts.update(config_receipt)
    raw = read_ifc(source if reader == "phonopy" else source["force_constants_path"], reader=reader)
    oriented = w._reorient_ifc_for_transport_direction(
        raw, direction=int(mcfg.get("transport_direction", 1)))
    model, unwrap = w._unwrap_transport_n1_minimum_image(
        oriented, mode=mcfg.get("n1_transport_unwrap", "auto"))
    release = bool(cfg.get("run", {}).get("release_preflight", False))
    controls = {key: mcfg[key] for key in (
        "onsite_pinning", "principal_layer_size", "auto_principal_layer_enlargement",
        "infer_fc01_from_negative_dx", "enforce_hermitian_fc00",
        "nyquist_split_half", "dtype") if key in mcfg}
    # Never apply implicit non-release defaults that reconstruct or symmetrize a block.
    if (mcfg.get("drop_nyquist_transverse", False) or mcfg.get("nyquist_split_half", False)
            or mcfg.get("infer_fc01_from_negative_dx", not release)
            or mcfg.get("enforce_hermitian_fc00", not release)):
        raise ValueError("Text replay requires complete support without inference or Hermitian repair.")
    controls.update(infer_fc01_from_negative_dx=False, enforce_hermitian_fc00=False)
    n_layers = mcfg.get("n_layers", 3)
    _complete_grouping(model, controls, n_layers)
    build = BuildConfig(**controls)
    params = build_material_kspace_params(model, config=build)
    if release:
        stability = {"enabled": False, "reason": "original release-preflight path"}
    else:
        params, nyquist, pairs = w._apply_transverse_stability_controls(
            params, ifc_metadata=dict(model.metadata),
            drop_nyquist=False)
        if (any(pairs.get("fc00", {}).get(key, 0) for key in ("n_pairs_added", "n_self_hermitianized"))
                or any(pairs.get("fc01_fc10", {}).get(key, 0) for key in
                       ("n_pairs_added_to_fc01", "n_pairs_added_to_fc10"))):
            raise ValueError("Text replay requires pair completion or Hermitian repair.")
        stability = {"original_runner_nyquist": nyquist, "original_runner_pairs": pairs}
    left, right, vl, vr = w._build_interface_contacts(params)
    device = material_kspace_device(n_layers=n_layers, params=params)
    raw_audit = audit_ifc_data(raw)
    final_audit = audit_ifc_data(model)
    operator = w._audit_material_kspace_operator(model, params, device)
    mesh = w._prepare_kmesh(cfg)
    frequencies, grid_info = w._build_omega_grid(cfg, model)
    lattice_m = w._lattice_vectors_to_meters(model.lattice_vectors, model.metadata)
    verify_inputs(paths, receipts)
    provenance = {
        "inputs": {key: {"filename": path.name, "sha256": receipts[key][0]}
                   for key, path in paths.items()},
        "harmonic_source": source_identity(root),
        "frequency_grid": grid_info,
        "model_mapping": {"unwrap": unwrap, "stability_controls": stability},
    }
    return HarmonicModel(
        params=params, device=device, left=left, right=right,
        coupling_left=vl, coupling_right=vr, frequencies=frequencies, kmesh=mesh,
        lattice_angstrom=np.asarray(lattice_m) / 1e-10,
        primitive_atoms=len(model.masses),
        principal_cells=len(params.masses) // len(model.masses),
        provenance=provenance,
        audits={"raw_ifc_passed": bool(raw_audit.passed),
                "raw_ifc_errors": list(raw_audit.errors),
                "mapped_ifc_passed": bool(final_audit.passed),
                "mapped_ifc_errors": list(final_audit.errors),
                "operator": operator}, original_config=cfg, input_paths=paths.copy())


def describe_mode(record: dict, model: HarmonicModel, q: tuple,
                  blocks: tuple, omega: float) -> dict:
    """Unfold a grouped-cell vector and describe polarization without hard labels.

    Branch indices are local frequency-ordered indices, not globally tracked
    acoustic/optical identities. Ambiguous unfolding remains explicitly mixed.
    """
    from negfpy.modeling import qe_omega_to_rad_s
    vector = np.asarray(record["vector"], complex)
    p, n0 = model.principal_cells, model.primitive_atoms * 3
    phase = float(record["phase_per_cell"])
    cells = vector.reshape(p, n0)
    candidates = (phase + 2 * np.pi * np.arange(p)) / p
    candidates = (candidates + np.pi) % (2 * np.pi) - np.pi
    amplitudes = np.array([np.sum(cells * np.exp(-1j * k * np.arange(p))[:, None], axis=0)
                           / np.sqrt(p) for k in candidates])
    weights = np.sum(np.abs(amplitudes) ** 2, axis=1) / np.vdot(vector, vector).real
    best = int(np.argmax(weights))
    k = float(candidates[best])
    reduced_phase = np.array([k, *(tuple(q) + (0., 0.))[:2]])
    reciprocal = np.linalg.inv(model.lattice_angstrom).T
    kcart = reduced_phase @ reciprocal
    d00, d01 = blocks[:2]
    d10 = blocks[2] if len(blocks) > 2 else np.asarray(d01).conj().T
    full_d = d00 + d01 * np.exp(1j * phase) + d10 * np.exp(-1j * phase)
    expansion = np.kron(np.exp(1j * k * np.arange(p))[:, None] / np.sqrt(p), np.eye(n0))
    primitive = expansion.conj().T @ full_d @ expansion
    eigenvalues, eigenvectors = np.linalg.eigh(primitive)
    unfolded = amplitudes[best]
    overlaps = np.abs(eigenvectors.conj().T @ unfolded) ** 2
    band = int(np.argmax(overlaps))
    branch_overlap = float(overlaps[band] / max(np.vdot(unfolded, unfolded).real, 1e-300))
    branch_residual = float(abs(eigenvalues[band] - omega ** 2)
                            / max(omega ** 2, np.linalg.norm(full_d), 1e-300))
    related = np.flatnonzero(abs(eigenvalues - eigenvalues[band])
                            <= 1e-7 * max(np.linalg.norm(full_d), omega ** 2, 1e-300))
    subspace_overlap = float(overlaps[related].sum() / max(np.vdot(unfolded, unfolded).real, 1e-300))
    unfolding_valid = float(weights[best]) >= 1 - 1e-6
    branch_valid = unfolding_valid and branch_residual <= 1e-7 and subspace_overlap >= 1 - 1e-6
    cart = vector.reshape(-1, 3)
    norm = float(np.sum(np.abs(cart) ** 2))
    xyz = np.sum(np.abs(cart) ** 2, axis=0) / norm
    khat = (kcart / np.linalg.norm(kcart)
            if unfolding_valid and np.linalg.norm(kcart) > 1e-12 else None)
    longitudinal = None if khat is None else float(np.sum(np.abs(cart @ khat) ** 2) / norm)
    normal = reciprocal[0] / np.linalg.norm(reciprocal[0])
    spacing_m = p * float(model.lattice_angstrom[0] @ normal) * 1e-10
    velocity_m_s = float(record["velocity_per_cell"]) * float(qe_omega_to_rad_s(1.)) * spacing_m
    # The plane normal follows the first two physical lattice vectors for 2D.
    plane = np.cross(model.lattice_angstrom[0], model.lattice_angstrom[1])
    plane /= np.linalg.norm(plane)
    out_plane = float(np.sum(np.abs(cart @ plane) ** 2) / norm)
    return {key: value for key, value in record.items() if key not in ("vector", "bloch_factor")} | {
        "bloch_real": float(np.real(record["bloch_factor"])),
        "bloch_imag": float(np.imag(record["bloch_factor"])),
        "unfolded_phase_rad": k, "unfolding_purity": float(weights[best]),
        "unfolding_valid": unfolding_valid,
        "unfolding_weights": weights.tolist(),
        "primitive_band_index_at_k": band if branch_valid and len(related) == 1 else None,
        "primitive_band_subspace_indices_at_k": related.tolist() if branch_valid else None,
        "primitive_band_assignment_valid": branch_valid,
        "primitive_band_overlap": branch_overlap,
        "primitive_band_subspace_overlap": subspace_overlap,
        "primitive_band_omega2_residual": branch_residual,
        "wavevector_cartesian_rad_per_angstrom": kcart.tolist() if unfolding_valid else None,
        "velocity_normal_m_per_s": velocity_m_s,
        "polarization_x": float(xyz[0]), "polarization_y": float(xyz[1]),
        "polarization_z": float(xyz[2]), "longitudinal_weight": longitudinal,
        "out_of_plane_weight": out_plane,
        "branch_label_policy": "local frequency order; no global acoustic/optical assignment",
    }
