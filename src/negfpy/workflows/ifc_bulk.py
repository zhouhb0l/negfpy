
"""Unified IFC-driven bulk calculations (transmission, DOS, dispersion)."""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import ctypes.util
import hashlib
import json
import multiprocessing as mp
import os
import re
import socket
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from itertools import product
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import trapezoid

from negfpy.core import (
    heat_current_cumulants_from_k_moments,
    heat_current_uncertainty,
    lead_phonon_dispersion_3d,
    lead_surface_dos,
    lead_surface_dos_kavg,
    lead_surface_dos_kavg_adaptive,
    transmission,
    transverse_area_from_vectors,
    transverse_length_from_vector,
    transmission_kavg_adaptive,
    transmission_kavg_adaptive_global_eta,
)
from negfpy.core.types import LeadKSpace
from negfpy.io import read_ifc
from negfpy.modeling import (
    BuildConfig,
    IFCData,
    IFCTerm,
    enforce_translational_asr_on_self_term,
    qe_ev_to_omega,
    qe_omega_to_cm1,
    qe_omega_to_rad_s,
    qe_omega_to_thz,
)
from negfpy.modeling.builders import build_material_kspace_params
from negfpy.modeling.ifc_tools import has_phonopy_images, phonopy_hermitian_part
from negfpy.modeling.validators import audit_ifc_data
from negfpy.models import material_kspace_device, material_kspace_lead
from negfpy.workflows._ifc_audit import ifc_audit_payload


DEFAULT_ETA_VALUES: tuple[float, ...] = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
HBAR_J_S = 1.054_571_817e-34
KB_J_K = 1.380_649e-23
ANGSTROM_M = 1.0e-10
BOHR_M = 5.291_772_109_03e-11


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")


def _sanitize_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return token if token else "unnamed"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(base_dir: Path, path_like: str | Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (base_dir / p)


def _git_head_sha(cwd: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(cwd), text=True).strip()
    except Exception:
        return None
    return out if out else None


def _git_dirty(cwd: Path) -> bool | None:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(cwd), text=True)
    except Exception:
        return None
    return bool(out.strip())


def _source_provenance() -> tuple[Path | None, str | None, bool | None, str | None]:
    """Identify this package, independently of the directory launching it."""

    checkout = Path(__file__).resolve().parents[3]
    if not (checkout / ".git").exists() or not (checkout / "pyproject.toml").is_file():
        checkout = None
    try:
        package_version = version("negfpy-harmonic")
    except PackageNotFoundError:
        package_version = None
    return (
        checkout,
        None if checkout is None else _git_head_sha(checkout),
        None if checkout is None else _git_dirty(checkout),
        package_version,
    )


def _append_manifest_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_to_builtin(payload), sort_keys=True))
        fh.write("\n")


def _qe_cm1_to_omega(freq_cm1: float) -> float:
    if freq_cm1 <= 0.0:
        raise ValueError("cm^-1 frequency must be positive.")
    return float(freq_cm1 / float(np.asarray(qe_omega_to_cm1(1.0), dtype=float)))


def _qe_thz_to_omega(freq_thz: float) -> float:
    if freq_thz <= 0.0:
        raise ValueError("THz frequency must be positive.")
    return float(freq_thz / float(np.asarray(qe_omega_to_thz(1.0), dtype=float)))


def _to_builtin(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


def _load_json_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        raise ValueError("Input config must be a JSON object.")
    return cfg


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_to_builtin(payload), fh, indent=2, sort_keys=True)
        fh.write("\n")


def _resolve_kline(nk: int, mode: str) -> tuple[np.ndarray, str]:
    if nk <= 0:
        raise ValueError("nk must be positive.")
    if nk == 1:
        return np.array([0.0], dtype=float), "gamma"
    mode_eff = mode
    if mode_eff == "auto":
        mode_eff = "shifted" if (nk % 2 == 0) else "centered"
    if mode_eff == "shifted":
        if nk % 2 != 0:
            raise ValueError("shifted k-mesh requires even nk to avoid sampling Gamma exactly.")
        return -np.pi + (np.arange(nk, dtype=float) + 0.5) * (2.0 * np.pi / nk), mode_eff
    if mode_eff == "centered":
        step = 2.0 * np.pi / nk
        idx = np.arange(nk, dtype=float) - (nk // 2)
        return idx * step, mode_eff
    if mode_eff in {"legacy_endpoint", "legacy"}:
        # Legacy benchmark grid: includes both -pi and +pi endpoints.
        return np.linspace(-np.pi, np.pi, nk, endpoint=True), "legacy_endpoint"
    raise ValueError(f"Unknown k-mesh mode '{mode}'.")


def _build_kpoints(dim: int, nky: int, nkz: int, mode: str) -> tuple[list[tuple[float, ...]], dict[str, Any]]:
    if dim == 0:
        return [tuple()], {"dimension": 0, "mode_y": "gamma", "mode_z": "gamma", "nky": 1, "nkz": 1}
    if dim == 1:
        ky, mode_y = _resolve_kline(nky, mode)
        return [(float(v),) for v in ky], {"dimension": 1, "mode_y": mode_y, "mode_z": "none", "nky": nky, "nkz": 1}
    if dim == 2:
        ky, mode_y = _resolve_kline(nky, mode)
        kz, mode_z = _resolve_kline(nkz, mode)
        return [(float(a), float(b)) for a in ky for b in kz], {
            "dimension": 2,
            "mode_y": mode_y,
            "mode_z": mode_z,
            "nky": nky,
            "nkz": nkz,
        }
    raise ValueError("kmesh.dimension must be 0, 1, or 2.")


def _prepare_kmesh(cfg: dict[str, Any]) -> dict[str, Any]:
    kcfg = dict(cfg.get("kmesh", {}))
    dim = int(kcfg.get("dimension", 2))
    mode = str(kcfg.get("mode", "auto"))
    if mode == "hybrid_centered_shifted":
        mode_low_default = "centered"
        mode_high_default = "shifted"
    elif mode == "hybrid_shifted_centered":
        mode_low_default = "shifted"
        mode_high_default = "centered"
    else:
        mode_low_default = mode
        mode_high_default = mode

    nk = int(kcfg.get("nk", 1))
    nky = int(kcfg.get("nky", nk))
    nkz = int(kcfg.get("nkz", nk))
    nk_low = int(kcfg.get("nk_low", max(nky, nkz)))
    nky_low = int(kcfg.get("nky_low", max(nky, nk_low)))
    nkz_low = int(kcfg.get("nkz_low", max(nkz, nk_low)))
    low_cm1 = float(kcfg.get("low_cm1", 0.0))
    mode_low = str(kcfg.get("mode_low", mode_low_default))
    mode_high = str(kcfg.get("mode_high", mode_high_default))

    kpts_hi, info_hi = _build_kpoints(dim, nky=nky, nkz=nkz, mode=mode_high)
    kpts_lo, info_lo = _build_kpoints(dim, nky=nky_low, nkz=nkz_low, mode=mode_low)
    return {
        "dim": dim,
        "mode": mode,
        "mode_low": mode_low,
        "mode_high": mode_high,
        "low_cm1": low_cm1,
        "high": {"kpoints": kpts_hi, **info_hi},
        "low": {"kpoints": kpts_lo, **info_lo},
    }


def _periodic_kmesh_has_duplicates(kpoints: list[tuple[float, ...]]) -> bool:
    """Return whether a transverse mesh repeats a point modulo ``2 pi``."""

    if len(kpoints) <= 1:
        return False
    canonical: list[tuple[float, ...]] = []
    for kpoint in kpoints:
        values = np.asarray(kpoint, dtype=float)
        wrapped = np.mod(values + np.pi, 2.0 * np.pi) - np.pi
        wrapped[np.isclose(wrapped, np.pi, rtol=0.0, atol=1.0e-12)] = -np.pi
        canonical.append(tuple(float(v) for v in np.round(wrapped, decimals=12)))
    return len(set(canonical)) != len(canonical)


def _validated_eta_controls(
    solver_cfg: dict[str, Any],
) -> tuple[str, float, tuple[float, ...]]:
    """Validate causal lead regulators before any harmonic solve."""

    eta_scheme = str(
        solver_cfg.get("eta_scheme", "adaptive_global")
    ).lower().replace("-", "_")

    eta_fixed_raw = solver_cfg.get("eta_fixed", 1.0e-4)
    if isinstance(eta_fixed_raw, (bool, np.bool_)):
        raise ValueError("solver.eta_fixed must be a finite positive number.")
    try:
        eta_fixed = float(eta_fixed_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "solver.eta_fixed must be a finite positive number."
        ) from exc
    if not np.isfinite(eta_fixed) or eta_fixed <= 0.0:
        raise ValueError("solver.eta_fixed must be a finite positive number.")

    eta_values_raw = solver_cfg.get("eta_values", DEFAULT_ETA_VALUES)
    if isinstance(eta_values_raw, (str, bytes)) or not hasattr(
        eta_values_raw, "__iter__"
    ):
        raise ValueError(
            "solver.eta_values must be a non-empty sequence of finite "
            "positive, nonduplicate values."
        )
    try:
        eta_values = tuple(float(value) for value in eta_values_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "solver.eta_values must be a non-empty sequence of finite "
            "positive, nonduplicate values."
        ) from exc
    if (
        not eta_values
        or any(not np.isfinite(value) or value <= 0.0 for value in eta_values)
        or len(set(eta_values)) != len(eta_values)
    ):
        raise ValueError(
            "solver.eta_values must be a non-empty sequence of finite "
            "positive, nonduplicate values."
        )

    eta_device_raw = solver_cfg.get("eta_device", None)
    if eta_device_raw is not None:
        if isinstance(eta_device_raw, (bool, np.bool_)):
            raise ValueError(
                "solver.eta_device must be null or a finite non-negative "
                "number."
            )
        try:
            eta_device = float(eta_device_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "solver.eta_device must be null or a finite non-negative "
                "number."
            ) from exc
        if not np.isfinite(eta_device) or eta_device < 0.0:
            raise ValueError(
                "solver.eta_device must be null or a finite non-negative "
                "number."
            )

    return eta_scheme, eta_fixed, eta_values


def _source_geometry_contract(ifc: IFCData) -> dict[str, Any]:
    """Describe whether the source reader promises complete crystal geometry."""

    metadata = dict(ifc.metadata) if isinstance(ifc.metadata, dict) else {}
    source_format = str(metadata.get("source_format", "")).strip()
    promised_formats = {
        "qe_q2r_fc",
        "phonopy_force_constants",
    }
    explicitly_promised = metadata.get("geometry_promised", None)
    if explicitly_promised is None:
        geometry_promised = source_format in promised_formats
    else:
        geometry_promised = bool(explicitly_promised)
    return {
        "source_format": source_format,
        "geometry_promised": bool(geometry_promised),
    }


def _harmonic_release_preflight(
    cfg: dict[str, Any],
    *,
    calculation: str,
    kmesh: dict[str, Any] | None,
    results: dict[str, Any] | None = None,
    ifc_audit: dict[str, Any] | None = None,
    operator_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce and document the release-safe harmonic transport contract.

    The gate is opt-in through ``run.release_preflight`` so historical and
    diagnostic configurations remain runnable. Once requested, unsafe
    controls fail before the numerical solve and incomplete output grids fail
    before a result can be treated as release evidence.
    """

    run_cfg = dict(cfg.get("run", {}))
    solver_cfg = dict(cfg.get("solver", {}))
    requested = bool(run_cfg.get("release_preflight", False))
    phase = "results" if results is not None else "controls"
    failures: list[str] = []
    pass_reasons: list[str] = []
    checks: dict[str, bool] = {}

    def record(name: str, passed: bool, *, failure: str, success: str) -> None:
        checks[name] = bool(passed)
        if passed:
            pass_reasons.append(success)
        else:
            failures.append(failure)

    record(
        "requested",
        requested,
        failure=(
            "run.release_preflight is not enabled; this run is not release "
            "certified"
        ),
        success="run.release_preflight is explicitly enabled",
    )

    supported = calculation in {"transmission", "dos", "fcs"}
    record(
        "supported_calculation",
        supported,
        failure=(
            "harmonic release preflight supports only transmission, DOS, and "
            "FCS calculations"
        ),
        success=f"{calculation} has complete-grid release checks",
    )

    eta_scheme = str(
        solver_cfg.get("eta_scheme", "adaptive_global")
    ).lower().replace("-", "_")
    global_eta = eta_scheme in {"fixed", "adaptive_global"}
    record(
        "global_eta",
        global_eta,
        failure=(
            "solver.eta_scheme must be 'fixed' or 'adaptive_global'; per-q "
            "adaptive eta is not release-safe"
        ),
        success="one eta is shared by the complete q grid at each frequency",
    )

    try:
        validated_scheme, eta_fixed, eta_values = _validated_eta_controls(
            solver_cfg
        )
        causal_eta_controls = validated_scheme == eta_scheme
        eta_failure = ""
    except ValueError as exc:
        eta_fixed = np.nan
        eta_values = ()
        causal_eta_controls = False
        eta_failure = str(exc)
    record(
        "causal_eta_controls",
        causal_eta_controls,
        failure=eta_failure or "solver eta controls are invalid",
        success="lead eta controls are finite, positive, and nonduplicate",
    )

    min_fraction_raw = solver_cfg.get("min_success_fraction", 1.0)
    try:
        min_fraction = float(min_fraction_raw)
    except (TypeError, ValueError):
        min_fraction = np.nan
    complete_fraction = bool(np.isfinite(min_fraction) and min_fraction == 1.0)
    record(
        "complete_success_fraction",
        complete_fraction,
        failure="solver.min_success_fraction must equal 1.0 for release runs",
        success="all q points are required to succeed",
    )

    eta_device_raw = solver_cfg.get("eta_device", None)
    try:
        eta_device = 0.0 if eta_device_raw is None else float(eta_device_raw)
    except (TypeError, ValueError):
        eta_device = np.nan
    zero_device_eta = bool(np.isfinite(eta_device) and eta_device == 0.0)
    record(
        "zero_device_eta",
        zero_device_eta,
        failure=(
            "solver.eta_device must be null or exactly zero; a finite device "
            "regulator is an unaccounted bath"
        ),
        success="the finite device has no unaccounted regulator bath",
    )

    duplicate_sections: list[str] = []
    if kmesh is not None:
        for section in ("low", "high"):
            mesh = dict(kmesh.get(section, {}))
            points = list(mesh.get("kpoints", ()))
            if _periodic_kmesh_has_duplicates(points):
                duplicate_sections.append(section)
    unique_q_grid = bool(kmesh is not None and not duplicate_sections)
    record(
        "unique_periodic_q_grid",
        unique_q_grid,
        failure=(
            "transverse q grid is unavailable or contains periodic duplicate "
            "points; legacy_endpoint meshes are not release-safe"
        ),
        success="transverse q meshes contain each periodic point exactly once",
    )

    audit_present = bool(
        isinstance(ifc_audit, dict)
        and isinstance(ifc_audit.get("final"), dict)
    )
    record(
        "ifc_audit_present",
        audit_present,
        failure="the mandatory final IFC audit payload is absent",
        success="the mandatory final IFC audit payload is present",
    )
    final_ifc_audit = (
        dict(ifc_audit.get("final", {})) if audit_present else {}
    )
    record(
        "final_ifc_audit",
        final_ifc_audit.get("passed") is True,
        failure=(
            "the final IFC dataset failed the mandatory reciprocal, ASR, "
            "rotational, mapping, Hermiticity, or stability audit"
        ),
        success="the final IFC dataset passed every mandatory audit",
    )

    source_contract = (
        dict(ifc_audit.get("source", {})) if audit_present else {}
    )
    geometry_promised = source_contract.get("geometry_promised") is True
    final_metrics = dict(final_ifc_audit.get("metrics", {}))
    geometry_complete = bool(
        final_ifc_audit.get("mapping_valid") is True
        and final_metrics.get("geometry_metadata_complete") == 1.0
    )
    rotational_complete = bool(
        final_ifc_audit.get("rotational_geometry_complete") is True
    )
    rotational_applicable = bool(
        final_ifc_audit.get("rotational_applicable") is True
    )
    rotational_valid = bool(
        final_ifc_audit.get("rotational_valid") is True
    )
    record(
        "promised_mapping_geometry_complete",
        (not geometry_promised) or geometry_complete,
        failure=(
            "the IFC source format promises crystal geometry, but the final "
            "mapping geometry is incomplete or invalid"
        ),
        success=(
            "promised source geometry is complete and mapping-valid"
            if geometry_promised
            else "the source format does not promise complete geometry"
        ),
    )
    record(
        "promised_rotational_audit_applicable",
        (not geometry_promised)
        or (rotational_complete and rotational_applicable),
        failure=(
            "the IFC source format promises Cartesian geometry, but the final "
            "rotational audit is not applicable"
        ),
        success=(
            "the rotational audit is applicable to the promised geometry"
            if geometry_promised
            else "rotational applicability is not required by this source"
        ),
    )
    record(
        "promised_rotational_audit_valid",
        (not geometry_promised) or rotational_valid,
        failure=(
            "the final IFC rotational audit failed for a source that promises "
            "Cartesian geometry"
        ),
        success=(
            "the promised-geometry rotational audit passed"
            if geometry_promised
            else "rotational validity is governed by the final IFC audit"
        ),
    )

    model_cfg = dict(cfg.get("model", {}))
    ifc_cfg = dict(cfg.get("ifc", {}))
    try:
        onsite_pinning = float(model_cfg.get("onsite_pinning", 0.0))
    except (TypeError, ValueError):
        onsite_pinning = np.nan
    record(
        "zero_onsite_pinning",
        bool(np.isfinite(onsite_pinning) and onsite_pinning == 0.0),
        failure="model.onsite_pinning must be exactly zero in a release run",
        success="the solved operator has no artificial onsite pinning",
    )
    record(
        "no_negative_dx_inference",
        not bool(model_cfg.get("infer_fc01_from_negative_dx", False)),
        failure=(
            "model.infer_fc01_from_negative_dx must be false in a release run"
        ),
        success="no missing transport coupling is inferred",
    )
    record(
        "no_fc00_hermitization",
        not bool(model_cfg.get("enforce_hermitian_fc00", False)),
        failure=(
            "model.enforce_hermitian_fc00 must be false in a release run"
        ),
        success="the IFC onsite blocks are not silently Hermitized",
    )
    record(
        "ifc_masses",
        str(model_cfg.get("mass_mode", "ifc")).lower().replace("-", "_")
        == "ifc",
        failure="model.mass_mode must be 'ifc' in a release run",
        success="the final operator uses the audited IFC masses",
    )
    record(
        "no_nyquist_drop",
        not bool(model_cfg.get("drop_nyquist_transverse", False)),
        failure=(
            "model.drop_nyquist_transverse must be false in a release run"
        ),
        success="no transverse Nyquist support is removed",
    )
    record(
        "no_builder_nyquist_split",
        not bool(model_cfg.get("nyquist_split_half", False)),
        failure="model.nyquist_split_half must be false in a release run",
        success=(
            "Nyquist support is accepted only when represented explicitly by "
            "the source reader"
        ),
    )
    record(
        "no_transverse_term_cutoff",
        ifc_cfg.get("dy_cutoff", None) is None
        and ifc_cfg.get("dz_cutoff", None) is None,
        failure=(
            "ifc.dy_cutoff and ifc.dz_cutoff must be null in a release run"
        ),
        success="the complete audited transverse IFC support is retained",
    )
    dtype_raw = model_cfg.get("dtype", "complex128")
    try:
        safe_dtype = np.dtype(dtype_raw) == np.dtype(np.complex128)
    except (TypeError, ValueError):
        safe_dtype = False
    record(
        "complex128_operator",
        safe_dtype,
        failure="model.dtype must be complex128 in a release run",
        success="the final harmonic operator uses complex128",
    )

    operator_audit_present = bool(
        isinstance(operator_audit, dict)
        and operator_audit.get("schema")
        == "negfpy.material_kspace_operator_audit"
    )
    record(
        "operator_audit_present",
        operator_audit_present,
        failure="the mandatory final MaterialKspace operator audit is absent",
        success="the final MaterialKspace operator audit is present",
    )
    record(
        "final_operator_matches_ifc",
        bool(operator_audit_present and operator_audit.get("passed") is True),
        failure=(
            "the final MaterialKspace operator differs from the audited IFC "
            "masses, support, blocks, Hermiticity, or stability contract"
        ),
        success="the exact operator solved matches the audited final IFC",
    )

    if results is not None:
        summary = dict(results.get("summary", {}))
        record(
            "complete_frequency_grid",
            summary.get("complete_frequency_grid") is True,
            failure="result has an incomplete frequency grid",
            success="every requested frequency has a finite result",
        )
        complete_q = bool(
            summary.get("complete_q_grid") is True
            and summary.get("complete_kmesh") is True
        )
        record(
            "complete_q_grid",
            complete_q,
            failure="result omits one or more requested transverse q points",
            success="every requested transverse q point is represented",
        )
        record(
            "solver_release_safe",
            summary.get("release_safe") is True,
            failure="solver summary does not mark the result release-safe",
            success="solver completeness summary is release-safe",
        )

    passed = bool(requested and not failures)
    report = {
        "schema": "negfpy.harmonic_release_preflight",
        "schema_version": 2,
        "requested": requested,
        "enforced": requested,
        "phase": phase,
        "calculation": calculation,
        "passed": passed,
        "release_certified": bool(passed and phase == "results"),
        "checks": checks,
        "pass_reasons": pass_reasons,
        "failure_reasons": failures,
        "controls": {
            "eta_scheme": eta_scheme,
            "eta_fixed": eta_fixed,
            "eta_values": eta_values,
            "min_success_fraction": min_fraction_raw,
            "eta_device": eta_device_raw,
            "duplicate_qmesh_sections": duplicate_sections,
            "ifc_audit_present": audit_present,
            "operator_audit_present": operator_audit_present,
            "source_format": source_contract.get("source_format", ""),
            "geometry_promised": geometry_promised,
        },
    }
    if requested and failures:
        raise ValueError("Harmonic release preflight failed: " + "; ".join(failures))
    return report


def _default_kgrid(nk: int, centered: bool) -> np.ndarray:
    if nk <= 0:
        raise ValueError("nk must be positive.")
    if centered:
        step = 2.0 * np.pi / nk
        idx = np.arange(nk, dtype=float) - (nk // 2)
        return idx * step
    return -np.pi + (np.arange(nk, dtype=float) + 0.5) * (2.0 * np.pi / nk)


def _estimate_omega_max_from_ifc(
    ifc: IFCData,
    *,
    nkx: int,
    nky: int,
    nkz: int,
    centered_grid: bool,
    safety_factor: float = 1.02,
) -> float:
    kx = _default_kgrid(nkx, centered=centered_grid)
    ky = _default_kgrid(nky, centered=centered_grid)
    kz = _default_kgrid(nkz, centered=centered_grid)
    ndof = len(ifc.masses) * ifc.dof_per_atom
    mrep = np.repeat(np.asarray(ifc.masses, dtype=float), ifc.dof_per_atom)
    minv = np.diag(1.0 / np.sqrt(mrep))
    terms = [(int(t.dx), int(t.dy), int(t.dz), np.asarray(t.block, dtype=np.complex128)) for t in ifc.terms]

    wmax = 0.0
    for kxv in kx:
        for kyv in ky:
            for kzv in kz:
                phi = np.zeros((ndof, ndof), dtype=np.complex128)
                for dx, dy, dz, block in terms:
                    phi += block * np.exp(1j * (kxv * dx + kyv * dy + kzv * dz))
                dmat = minv @ phi @ minv
                dmat = 0.5 * (dmat + dmat.conj().T)
                vals = np.linalg.eigvalsh(dmat)
                wmax = max(wmax, float(np.sqrt(max(float(np.max(vals.real)), 0.0))))
    return float(max(wmax * safety_factor, 1e-8))


def _apply_transverse_cutoff(
    ifc: IFCData,
    *,
    dy_cutoff: int | None,
    dz_cutoff: int | None,
) -> tuple[IFCData, int]:
    if dy_cutoff is None and dz_cutoff is None:
        return ifc, 0

    keep_terms = []
    removed = 0
    for term in ifc.terms:
        if dy_cutoff is not None and abs(int(term.dy)) > dy_cutoff:
            removed += 1
            continue
        if dz_cutoff is not None and abs(int(term.dz)) > dz_cutoff:
            removed += 1
            continue
        keep_terms.append(term)

    if len(keep_terms) == 0:
        raise ValueError("All IFC terms were removed by dy/dz cutoffs.")
    if not any(t.dx == 0 and t.dy == 0 and t.dz == 0 for t in keep_terms):
        raise ValueError("dy/dz cutoff removed IFC self-term (0,0,0), invalid model.")

    metadata = dict(ifc.metadata)
    metadata["dy_cutoff"] = dy_cutoff
    metadata["dz_cutoff"] = dz_cutoff
    metadata["n_terms_removed_by_cutoff"] = int(removed)
    out = IFCData(
        masses=np.asarray(ifc.masses, dtype=float),
        dof_per_atom=ifc.dof_per_atom,
        terms=tuple(keep_terms),
        units=ifc.units,
        metadata=metadata,
        lattice_vectors=ifc.lattice_vectors,
        atom_positions=ifc.atom_positions,
        atom_symbols=ifc.atom_symbols,
        index_convention=ifc.index_convention,
    )
    return out, removed


def _log_omega_progress(
    *,
    cfg: dict[str, Any],
    calc_label: str,
    i: int,
    total: int,
    omega_qe: float,
    success_count: int,
    fail_count: int,
) -> None:
    run_cfg = dict(cfg.get("run", {}))
    if not bool(run_cfg.get("progress_omega", True)):
        return
    every = int(run_cfg.get("progress_every", 1))
    if every <= 0:
        every = 1
    idx = i + 1
    if (idx % every) != 0 and idx != total:
        return
    omega_cm1 = float(np.asarray(qe_omega_to_cm1(omega_qe), dtype=float))
    pct = 100.0 * float(idx) / float(max(total, 1))
    print(
        f"[{calc_label}] omega {idx}/{total} ({pct:5.1f}%) "
        f"w_qe={omega_qe:.6e} w_cm-1={omega_cm1:.3f} "
        f"ok={success_count} fail={fail_count}",
        flush=True,
    )


def _lattice_vectors_to_meters(lattice_vectors: np.ndarray, ifc_metadata: dict[str, Any]) -> np.ndarray:
    src = str(ifc_metadata.get("source_format", "")).lower()
    if src == "phonopy_force_constants":
        scale = ANGSTROM_M
    elif src == "qe_q2r_fc":
        scale = BOHR_M
    else:
        raise ValueError(
            "Unknown lattice-vector unit for area normalization. "
            "Supported source_format: phonopy_force_constants, qe_q2r_fc."
        )
    return np.asarray(lattice_vectors, dtype=float) * float(scale)


def _compute_transverse_area_m2(lattice_vectors: np.ndarray, transport_direction: int) -> float:
    lv = np.asarray(lattice_vectors, dtype=float)
    if lv.shape != (3, 3):
        raise ValueError("lattice_vectors must be shape (3,3) to compute transverse area.")
    tidx = int(transport_direction) - 1
    if tidx not in {0, 1, 2}:
        raise ValueError("transport_direction must be one of 1, 2, 3.")
    trans = [0, 1, 2]
    trans.remove(tidx)
    e = lv[tidx, :]
    t1 = lv[trans[0], :]
    t2 = lv[trans[1], :]
    return float(transverse_area_from_vectors(t1, t2, e))


def _compute_effective_area_m2(
    lattice_vectors_m: np.ndarray,
    *,
    transport_direction: int,
    thickness_m: float | None,
    thickness_direction: int | None,
) -> float:
    lv = np.asarray(lattice_vectors_m, dtype=float)
    tidx = int(transport_direction) - 1
    if tidx not in {0, 1, 2}:
        raise ValueError("transport_direction must be one of 1, 2, 3.")
    if thickness_m is None:
        return _compute_transverse_area_m2(lv, transport_direction=int(transport_direction))
    if thickness_m <= 0.0:
        raise ValueError("model.thickness_angstrom must be positive when provided.")

    trans_axes = [0, 1, 2]
    trans_axes.remove(tidx)
    if thickness_direction is None:
        # Heuristic: treat the longest transverse vector as vacuum/out-of-plane.
        norms = [float(np.linalg.norm(lv[a, :])) for a in trans_axes]
        thick_axis = trans_axes[int(np.argmax(norms))]
    else:
        thick_axis = int(thickness_direction) - 1
        if thick_axis not in trans_axes:
            raise ValueError("model.thickness_direction must be one of the transverse lattice directions.")
    inplane_axis = trans_axes[0] if trans_axes[1] == thick_axis else trans_axes[1]

    transport_vec = lv[tidx, :]
    inplane_vec = lv[inplane_axis, :]
    inplane_len = float(transverse_length_from_vector(inplane_vec, transport_vec))
    return float(inplane_len * float(thickness_m))


def _resolve_lattice_vectors_for_area(
    *,
    ifc_lattice_vectors: np.ndarray | None,
    ifc_metadata: dict[str, Any],
    lattice_vectors_override_angstrom: np.ndarray | None,
) -> np.ndarray | None:
    if lattice_vectors_override_angstrom is not None:
        return np.asarray(lattice_vectors_override_angstrom, dtype=float) * ANGSTROM_M
    if ifc_lattice_vectors is None:
        return None
    return _lattice_vectors_to_meters(np.asarray(ifc_lattice_vectors, dtype=float), dict(ifc_metadata))


def _thermal_conductance_from_spectrum(
    omega_qe: np.ndarray,
    transmission_vals: np.ndarray,
    temperatures_k: np.ndarray,
) -> np.ndarray:
    omega_qe = np.asarray(omega_qe, dtype=float)
    tvals = np.asarray(transmission_vals, dtype=float)
    temps = np.asarray(temperatures_k, dtype=float)
    if omega_qe.ndim != 1 or tvals.ndim != 1 or omega_qe.size != tvals.size:
        raise ValueError("omega_qe and transmission_vals must be 1D arrays of equal length.")
    if np.any(np.diff(omega_qe) <= 0.0):
        raise ValueError("omega_qe must be strictly increasing.")
    omega_rad_s = np.asarray(qe_omega_to_rad_s(omega_qe), dtype=float)
    gvals = np.zeros_like(temps, dtype=float)
    for i, t in enumerate(temps):
        if t <= 0.0:
            gvals[i] = 0.0
            continue
        x = (HBAR_J_S * omega_rad_s) / (KB_J_K * float(t))
        kernel = np.zeros_like(x)
        small = x < 1e-6
        mid = (x >= 1e-6) & (x < 700.0)
        kernel[small] = 1.0 - (x[small] ** 2) / 12.0
        # Stable form of x^2 * exp(x) / (exp(x)-1)^2
        # = x^2 * exp(-x) / (1 - exp(-x))^2
        y = np.exp(-x[mid])
        denom = (1.0 - y) ** 2
        kernel[mid] = (x[mid] ** 2) * y / denom
        integrand = KB_J_K * tvals * kernel
        gvals[i] = float(
            (1.0 / (2.0 * np.pi)) * trapezoid(integrand, omega_rad_s)
        )
    return gvals


def _load_transmission_spectrum(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    header_cols: list[str] | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                txt = line[1:].strip()
                if txt.startswith("meta_json:"):
                    js = txt.split("meta_json:", 1)[1].strip()
                    try:
                        meta = json.loads(js)
                    except Exception:
                        meta = {}
                elif txt and ("\t" in txt or "omega_qe" in txt):
                    header_cols = [c.strip() for c in txt.split("\t")]
                continue
            toks = line.split()
            rows.append([float(v) for v in toks])
    if len(rows) == 0:
        raise ValueError(f"No numeric rows found in transmission file '{path}'.")
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError("Transmission file must contain at least 4 numeric columns.")
    omega_qe = arr[:, 0]
    transmission = arr[:, 3]
    transmission_per_area = None
    if arr.shape[1] >= 5:
        transmission_per_area = arr[:, 4]
    elif header_cols is not None and "transmission_per_m2" in header_cols:
        idx = header_cols.index("transmission_per_m2")
        if idx < arr.shape[1]:
            transmission_per_area = arr[:, idx]
    return {
        "omega_qe": np.asarray(omega_qe, dtype=float),
        "transmission": np.asarray(transmission, dtype=float),
        "transmission_per_m2": None if transmission_per_area is None else np.asarray(transmission_per_area, dtype=float),
        "metadata": meta,
    }

def _axis_permutation_for_transport_direction(direction: int) -> tuple[int, int, int]:
    if direction == 1:
        return (0, 1, 2)
    if direction == 2:
        return (1, 0, 2)
    if direction == 3:
        return (2, 0, 1)
    raise ValueError("model.transport_direction must be one of: 1, 2, 3.")


def _reorient_ifc_for_transport_direction(ifc: IFCData, *, direction: int) -> IFCData:
    """Reindex IFC lattice directions so selected transport direction maps to +x.

    Direction convention:
    - 1: transport along lattice vector a1 (legacy/default behavior)
    - 2: transport along lattice vector a2
    - 3: transport along lattice vector a3
    """

    perm = _axis_permutation_for_transport_direction(int(direction))
    if perm == (0, 1, 2):
        return ifc

    terms: list[Any] = []
    for t in ifc.terms:
        vec = (int(t.dx), int(t.dy), int(t.dz))
        nvec = (vec[perm[0]], vec[perm[1]], vec[perm[2]])
        terms.append(replace(t, dx=int(nvec[0]), dy=int(nvec[1]), dz=int(nvec[2])))

    meta = dict(ifc.metadata)
    nr = meta.get("nr", None)
    if isinstance(nr, (list, tuple)) and len(nr) == 3:
        nr_t = (int(nr[perm[0]]), int(nr[perm[1]]), int(nr[perm[2]]))
        meta["nr"] = nr_t
    meta["transport_direction"] = int(direction)
    meta["transport_permutation"] = perm

    lattice_vectors = None
    if ifc.lattice_vectors is not None:
        lattice_vectors = np.asarray(ifc.lattice_vectors, dtype=float)[
            np.asarray(perm, dtype=int), :
        ].copy()
    atom_positions = None
    if ifc.atom_positions is not None:
        atom_positions = np.asarray(ifc.atom_positions, dtype=float)[
            :, np.asarray(perm, dtype=int)
        ].copy()

    return IFCData(
        masses=np.asarray(ifc.masses, dtype=float),
        dof_per_atom=int(ifc.dof_per_atom),
        terms=tuple(terms),
        units=ifc.units,
        metadata=meta,
        lattice_vectors=lattice_vectors,
        atom_positions=atom_positions,
        atom_symbols=ifc.atom_symbols,
        index_convention=ifc.index_convention,
    )


def _unwrap_transport_n1_minimum_image(
    ifc: IFCData,
    *,
    mode: str | None,
    tie_tolerance: float = 1e-12,
) -> tuple[IFCData, dict[str, Any]]:
    """Optionally reconstruct collapsed IFC axes with repeat 1 via minimum image.

    For any lattice axis whose repeat is 1, wrapped FFT indices collapse that
    shift to zero. This opt-in routine searches a provably complete finite set
    of integer shifts in the collapsed lattice-row subspace while holding every
    noncollapsed translation fixed. It splits the original weight over exactly
    tied shortest images. After transport reorientation this covers both the
    transport axis and any transverse axes with repeat 1.
    """

    exact_search = "collapsed_subspace_dual_bound_v1"
    info: dict[str, Any] = {
        "mode": None,
        "applied": False,
        "reason": None,
        "tie_tolerance": float(tie_tolerance),
        "ambiguous_pair_count": 0,
        "pairs_assigned_nonzero_shift": 0,
        "pairs_assigned_nonzero_dx": 0,
        "degenerate_images_weight_split": False,
        "minimum_image_search": None,
        "maximum_candidate_count": 0,
        "collapsed_axes": [],
    }
    mode_raw = None if mode is None else str(mode).strip()
    if mode_raw is None or mode_raw == "" or mode_raw.lower() in {"none", "off", "false"}:
        info["reason"] = "disabled"
        return ifc, info
    mode_norm = mode_raw.lower()
    if mode_norm not in {"auto", "minimum_image"}:
        raise ValueError("model.n1_transport_unwrap must be one of: null, auto, minimum_image.")
    info["mode"] = mode_norm

    if has_phonopy_images(ifc.metadata):
        # The phonopy reader has already distributed every pair over its
        # shortest periodic images, including repeat-one axes. Applying the
        # legacy workflow reconstruction again would remap those terms a
        # second time and change the physical IFC.
        info["reason"] = "already_mapped_by_reader"
        info["source_term_generation"] = ifc.metadata["term_generation"]
        return ifc, info

    nr = ifc.metadata.get("nr") if isinstance(ifc.metadata, dict) else None
    if not (isinstance(nr, (tuple, list)) and len(nr) == 3):
        info["reason"] = "nr_metadata_missing"
        return ifc, info
    try:
        repeats = tuple(int(v) for v in nr)
    except Exception:
        info["reason"] = "nr_metadata_invalid"
        return ifc, info
    collapsed_axes = tuple(i for i, n in enumerate(repeats) if n == 1)
    if len(collapsed_axes) == 0:
        info["reason"] = "no_repeat1_axis"
        return ifc, info
    info["collapsed_axes"] = [int(v) for v in collapsed_axes]

    if ifc.lattice_vectors is None or ifc.atom_positions is None:
        if mode_norm == "minimum_image":
            raise ValueError("model.n1_transport_unwrap=minimum_image requires IFC lattice_vectors and atom_positions.")
        info["reason"] = "geometry_missing"
        return ifc, info

    lv = np.asarray(ifc.lattice_vectors, dtype=float)
    frac = np.asarray(ifc.atom_positions, dtype=float)
    tolerance = float(tie_tolerance)
    nat = int(np.asarray(ifc.masses).size)
    dof = int(ifc.dof_per_atom)
    ndof = nat * dof
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tie_tolerance must be finite and nonnegative.")
    if lv.shape != (3, 3):
        raise ValueError("Invalid IFC lattice_vectors shape; expected (3,3).")
    if frac.shape != (nat, 3):
        raise ValueError(f"Invalid IFC atom_positions shape; expected ({nat},3).")
    if not np.all(np.isfinite(lv)) or not np.all(np.isfinite(frac)):
        raise ValueError("IFC lattice vectors and atom positions must be finite.")

    collapsed_indices = np.asarray(collapsed_axes, dtype=int)
    collapsed_basis = lv[collapsed_indices, :]
    gram = collapsed_basis @ collapsed_basis.T
    try:
        dual_basis = collapsed_basis.T @ np.linalg.inv(gram)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Collapsed lattice-row subspace must have full row rank."
        ) from exc
    if not np.all(np.isfinite(dual_basis)):
        raise ValueError("Collapsed lattice-row subspace is numerically singular.")
    subspace_condition = float(np.linalg.cond(gram))
    if not np.isfinite(subspace_condition):
        raise ValueError("Collapsed lattice-row subspace is numerically singular.")
    dual_column_norms = np.linalg.norm(dual_basis, axis=0)

    accum: dict[tuple[int, int, int], np.ndarray] = {}
    ambiguous = 0
    reassigned_nonzero = 0
    assigned_nonzero_dx = 0
    maximum_candidate_count = 0

    def _ensure_term(key: tuple[int, int, int]) -> np.ndarray:
        out = accum.get(key)
        if out is None:
            out = np.zeros((ndof, ndof), dtype=np.complex128)
            accum[key] = out
        return out

    def _bounded_candidate_shifts(
        ri: np.ndarray,
        rj: np.ndarray,
        original_shift: tuple[int, int, int],
    ) -> list[tuple[tuple[int, int, int], float]]:
        # Only collapsed components are variables. Contributions from every
        # noncollapsed integer translation remain part of the fixed Cartesian
        # displacement.
        fixed_shift = np.asarray(original_shift, dtype=float)
        fixed_shift[collapsed_indices] = 0.0
        fixed_cart = ((rj - ri) + fixed_shift) @ lv

        # Let B contain the collapsed lattice rows and p be fixed_cart. The
        # projection p_parallel = c B has c = p B^T (B B^T)^-1. For any
        # candidate inside a Cartesian radius R,
        #
        #   |c_i + n_i| <= sqrt(R^2 - |p_perp|^2) ||B_dual[:, i]||.
        #
        # A rounded-coordinate lattice image supplies a finite incumbent R.
        # Since the optimum is no farther away, these coordinate intervals
        # contain every optimum and every image tied within tie_tolerance.
        projection_coordinates = fixed_cart @ dual_basis
        perpendicular_cart = (
            fixed_cart - projection_coordinates @ collapsed_basis
        )
        incumbent_coordinates = tuple(
            int(round(-float(value))) for value in projection_coordinates
        )
        incumbent_cart = fixed_cart + (
            np.asarray(incumbent_coordinates, dtype=float) @ collapsed_basis
        )
        incumbent_distance = float(np.linalg.norm(incumbent_cart))
        distance_bound = incumbent_distance + tolerance
        perpendicular_sq = float(perpendicular_cart @ perpendicular_cart)
        parallel_bound = np.sqrt(
            max(0.0, distance_bound * distance_bound - perpendicular_sq)
        )
        coordinate_extents = parallel_bound * dual_column_norms

        # floor/ceil make these a conservative floating-point superset of the
        # exact ceil/floor integer bounds. Explicitly retain the incumbent too.
        lower = tuple(
            min(
                int(np.floor(-center - extent)),
                incumbent,
            )
            for center, extent, incumbent in zip(
                projection_coordinates,
                coordinate_extents,
                incumbent_coordinates,
            )
        )
        upper = tuple(
            max(
                int(np.ceil(-center + extent)),
                incumbent,
            )
            for center, extent, incumbent in zip(
                projection_coordinates,
                coordinate_extents,
                incumbent_coordinates,
            )
        )

        candidates: list[tuple[tuple[int, int, int], float]] = []
        ranges = tuple(range(lo, hi + 1) for lo, hi in zip(lower, upper))
        for collapsed_shift in product(*ranges):
            shift = list(original_shift)
            for axis, value in zip(collapsed_axes, collapsed_shift):
                shift[axis] = int(value)
            dcart = fixed_cart + (
                np.asarray(collapsed_shift, dtype=float) @ collapsed_basis
            )
            candidates.append(
                (
                    (int(shift[0]), int(shift[1]), int(shift[2])),
                    float(np.linalg.norm(dcart)),
                )
            )
        return candidates

    for term in ifc.terms:
        dx0, dy, dz = int(term.dx), int(term.dy), int(term.dz)
        block = np.asarray(term.block, dtype=np.complex128)
        if block.shape != (ndof, ndof):
            raise ValueError(f"Invalid IFC term block shape {block.shape}; expected ({ndof},{ndof}).")
        for i in range(nat):
            rs = i * dof
            ri = frac[i, :]
            for j in range(nat):
                cs = j * dof
                sub = block[rs : rs + dof, cs : cs + dof]
                if not np.any(sub):
                    continue
                rj = frac[j, :]

                candidate_shifts = _bounded_candidate_shifts(
                    ri, rj, (dx0, dy, dz)
                )
                maximum_candidate_count = max(
                    maximum_candidate_count, len(candidate_shifts)
                )

                dmin = min(d for _, d in candidate_shifts)
                candidates = sorted(
                    shift
                    for shift, d in candidate_shifts
                    if abs(d - dmin) <= tolerance
                )
                if len(candidates) > 1:
                    ambiguous += 1
                original_shift = (dx0, dy, dz)
                if candidates != [original_shift]:
                    reassigned_nonzero += 1
                if any(shift[0] != 0 for shift in candidates):
                    assigned_nonzero_dx += 1

                # A shortest-vector degeneracy represents one physical
                # atom-pair interaction distributed over equivalent periodic
                # images. Preserve its total weight exactly; duplicating the
                # full sub-block at every image would change D(q).
                weight = 1.0 / float(len(candidates))
                for shift in candidates:
                    _ensure_term(shift)[rs : rs + dof, cs : cs + dof] += (
                        weight * sub
                    )

    terms_new = tuple(IFCTerm(dx=k[0], dy=k[1], dz=k[2], block=v) for k, v in sorted(accum.items()))
    meta = dict(ifc.metadata)
    meta["n1_transport_unwrap"] = {
        "mode": "minimum_image",
        "applied": True,
        "collapsed_axes": [int(v) for v in collapsed_axes],
        "ambiguous_pair_count": int(ambiguous),
        "pairs_assigned_nonzero_shift": int(reassigned_nonzero),
        "pairs_assigned_nonzero_dx": int(assigned_nonzero_dx),
        "degenerate_images_weight_split": True,
        "minimum_image_search": exact_search,
        "maximum_candidate_count": int(maximum_candidate_count),
        "collapsed_subspace_condition_number": subspace_condition,
    }
    info["applied"] = True
    info["reason"] = "applied"
    info["ambiguous_pair_count"] = int(ambiguous)
    info["pairs_assigned_nonzero_shift"] = int(reassigned_nonzero)
    info["pairs_assigned_nonzero_dx"] = int(assigned_nonzero_dx)
    info["degenerate_images_weight_split"] = True
    info["minimum_image_search"] = exact_search
    info["maximum_candidate_count"] = int(maximum_candidate_count)
    info["collapsed_subspace_condition_number"] = subspace_condition
    return IFCData(
        masses=np.asarray(ifc.masses, dtype=float),
        dof_per_atom=int(ifc.dof_per_atom),
        terms=terms_new,
        units=ifc.units,
        metadata=meta,
        lattice_vectors=np.asarray(ifc.lattice_vectors, dtype=float),
        atom_positions=np.asarray(ifc.atom_positions, dtype=float),
        atom_symbols=ifc.atom_symbols,
        index_convention=ifc.index_convention,
    ), info


def _build_omega_grid(cfg: dict[str, Any], ifc: IFCData) -> tuple[np.ndarray, dict[str, Any]]:
    ocfg = dict(cfg.get("omega", {}))
    omega_min = float(ocfg.get("min", 0.0))
    n_points = int(ocfg.get("n_points", ocfg.get("nw", 160)))
    if n_points <= 1:
        raise ValueError("omega.n_points must be > 1.")

    omega_max_raw = ocfg.get("max", None)
    fmax_cm1 = ocfg.get("fmax_cm1", None)
    fmax_thz = ocfg.get("fmax_thz", None)
    auto_max = bool(ocfg.get("auto_max", True))

    if fmax_cm1 is not None:
        omega_max = _qe_cm1_to_omega(float(fmax_cm1))
        source = "fmax_cm1"
    elif fmax_thz is not None:
        omega_max = _qe_thz_to_omega(float(fmax_thz))
        source = "fmax_thz"
    elif omega_max_raw is not None:
        omega_max = float(omega_max_raw)
        source = "omega.max"
    elif auto_max:
        omega_max = _estimate_omega_max_from_ifc(
            ifc,
            nkx=int(ocfg.get("auto_sample_nk", 12)),
            nky=int(ocfg.get("auto_sample_nk", 12)),
            nkz=int(ocfg.get("auto_sample_nk", 12)),
            centered_grid=bool(ocfg.get("auto_centered_grid", False)),
            safety_factor=float(ocfg.get("safety_factor", 1.02)),
        )
        source = "auto_ifc_estimate"
    else:
        raise ValueError("No omega maximum specified. Set omega.max or omega.auto_max=true.")

    if omega_max <= omega_min:
        raise ValueError("Resolved omega max must be greater than omega min.")
    omegas = np.linspace(omega_min, omega_max, n_points)
    info = {
        "omega_min_qe": float(omega_min),
        "omega_max_qe": float(omega_max),
        "n_points": int(n_points),
        "omega_max_source": source,
        "omega_max_thz": float(np.asarray(qe_omega_to_thz(omega_max), dtype=float)),
        "omega_max_cm1": float(np.asarray(qe_omega_to_cm1(omega_max), dtype=float)),
    }
    return omegas, info

def _resolve_eta_values_for_omega(
    omega: float,
    omega_cm1: float,
    *,
    eta_values: tuple[float, ...],
    max_eta_over_omega: float | None,
    eta_ratio_cm1_min: float | None,
) -> tuple[float, ...]:
    if max_eta_over_omega is None:
        return eta_values
    apply_cap = eta_ratio_cm1_min is None or omega_cm1 >= eta_ratio_cm1_min
    if not apply_cap:
        return eta_values
    filtered = tuple(e for e in eta_values if (e / omega) <= max_eta_over_omega)
    return filtered if len(filtered) > 0 else (min(eta_values),)


def _resolve_parallel_solver_config(scfg: dict[str, Any]) -> dict[str, Any]:
    pcfg = dict(scfg.get("parallel", {}))
    enabled = bool(pcfg.get("enabled", False))
    backend = str(pcfg.get("backend", "thread")).lower()
    if backend not in {"thread", "process"}:
        raise ValueError("solver.parallel.backend must be one of: thread, process.")
    workers_raw = pcfg.get("workers", None)
    if workers_raw is None:
        workers = int(os.cpu_count() or 1)
    else:
        workers = int(workers_raw)
    workers = max(workers, 1)
    blas_threads_raw = pcfg.get("blas_threads", 1 if enabled else None)
    blas_threads = None if blas_threads_raw is None else max(int(blas_threads_raw), 1)
    return {
        "enabled": enabled and workers > 1,
        "backend": backend,
        "workers": workers,
        "blas_threads": blas_threads,
    }


@contextlib.contextmanager
def _openblas_thread_limit(n_threads: int | None):
    if n_threads is None:
        yield
        return

    lib_candidates = []
    for name in ("openblas", "openblasp", "libopenblas.so.0", "libopenblasp-r0.3.30.so"):
        loc = ctypes.util.find_library(name)
        if loc:
            lib_candidates.append(loc)
        lib_candidates.append(name)

    libs: list[ctypes.CDLL] = []
    for cand in dict.fromkeys(lib_candidates):
        try:
            libs.append(ctypes.CDLL(cand))
        except Exception:
            continue

    old_counts: list[tuple[Any, int]] = []
    for lib in libs:
        try:
            get_fn = getattr(lib, "openblas_get_num_threads")
            set_fn = getattr(lib, "openblas_set_num_threads")
            get_fn.restype = ctypes.c_int
            set_fn.argtypes = [ctypes.c_int]
            set_fn.restype = None
            old_counts.append((set_fn, int(get_fn())))
            set_fn(int(n_threads))
        except Exception:
            continue

    old_env = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ["OPENBLAS_NUM_THREADS"] = str(int(n_threads))
    os.environ["OMP_NUM_THREADS"] = str(int(n_threads))
    os.environ["MKL_NUM_THREADS"] = str(int(n_threads))

    try:
        yield
    finally:
        for set_fn, old in old_counts:
            try:
                set_fn(int(old))
            except Exception:
                pass
        for key, val in old_env.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val


def _parse_ky_kz(kpar: tuple[float, ...] | None) -> tuple[float, float]:
    if kpar is None or len(kpar) == 0:
        return 0.0, 0.0
    if len(kpar) == 1:
        return float(kpar[0]), 0.0
    if len(kpar) == 2:
        return float(kpar[0]), float(kpar[1])
    raise ValueError("kpar must contain at most two transverse components: (ky,) or (ky, kz).")


def _sum_k_terms(terms: dict[tuple[int, int], np.ndarray], ky: float, kz: float, ndof: int) -> np.ndarray:
    out = np.zeros((ndof, ndof), dtype=np.complex128)
    for (dy, dz), block in terms.items():
        out += np.asarray(block, dtype=np.complex128) * np.exp(1j * (ky * dy + kz * dz))
    return out


def _build_interface_contacts(params):
    """Build left/right lead and interface couplings for IFC bulk transport."""

    fc00_terms = {k: np.asarray(v, dtype=np.complex128) for k, v in params.fc00_terms.items()}
    if params.fc10_terms is None:
        fc10_terms = {(-dy, -dz): np.asarray(v, dtype=np.complex128).conj().T for (dy, dz), v in params.fc01_terms.items()}
    else:
        fc10_terms = {k: np.asarray(v, dtype=np.complex128) for k, v in params.fc10_terms.items()}

    # Mapping from IFC block convention to transport interface convention:
    # right interface coupling term in transport basis:
    # KR01(dy,dz) == FC10(-dy,-dz)^T
    fc_r01_terms = {(-dy, -dz): np.asarray(v, dtype=np.complex128).T for (dy, dz), v in fc10_terms.items()}

    masses = np.repeat(np.asarray(params.masses, dtype=float), int(params.dof_per_atom))
    mhalf = np.diag(1.0 / np.sqrt(masses))
    ndof = int(params.ndof)

    def _d00(ky: float, kz: float) -> np.ndarray:
        phi00 = _sum_k_terms(fc00_terms, ky=ky, kz=kz, ndof=ndof)
        if float(params.onsite_pinning) != 0.0:
            phi00 = phi00 + float(params.onsite_pinning) * np.eye(ndof, dtype=np.complex128)
        return mhalf @ phi00 @ mhalf

    def _d01_right(ky: float, kz: float) -> np.ndarray:
        return mhalf @ _sum_k_terms(fc_r01_terms, ky=ky, kz=kz, ndof=ndof) @ mhalf

    def _right_builder(kpar):
        ky, kz = _parse_ky_kz(kpar)
        d00 = _d00(ky, kz)
        d01 = _d01_right(ky, kz)
        return d00, d01, d01.conj().T

    def _left_builder(kpar):
        ky, kz = _parse_ky_kz(kpar)
        d00 = _d00(ky, kz)
        # LeadBlocks always uses the global increasing-layer orientation. The
        # core surface solver reverses d01/d10 for a left reservoir.
        d01 = _d01_right(ky, kz)
        return d00, d01, d01.conj().T

    def _vdl_right(kpar):
        ky, kz = _parse_ky_kz(kpar)
        return _d01_right(ky, kz)

    def _vdl_left(kpar):
        return _vdl_right(kpar).conj().T

    return LeadKSpace(blocks_builder=_left_builder), LeadKSpace(blocks_builder=_right_builder), _vdl_left, _vdl_right


def _drop_nyquist_transverse_terms(params, ifc_metadata: dict[str, Any]):
    if has_phonopy_images(ifc_metadata):
        raise ValueError("drop_nyquist_transverse is incompatible with resolved Phonopy images.")
    nr = ifc_metadata.get("nr") if isinstance(ifc_metadata, dict) else None
    if nr is None or len(nr) != 3:
        return params, {"dropped_dy": None, "dropped_dz": None, "n_dropped_fc00": 0, "n_dropped_fc01": 0, "n_dropped_fc10": 0}
    try:
        nr2 = int(nr[1])
        nr3 = int(nr[2])
    except Exception:
        return params, {"dropped_dy": None, "dropped_dz": None, "n_dropped_fc00": 0, "n_dropped_fc01": 0, "n_dropped_fc10": 0}

    drop_dy = (-nr2 // 2) if (nr2 > 1 and nr2 % 2 == 0) else None
    drop_dz = (-nr3 // 2) if (nr3 > 1 and nr3 % 2 == 0) else None
    if drop_dy is None and drop_dz is None:
        return params, {"dropped_dy": None, "dropped_dz": None, "n_dropped_fc00": 0, "n_dropped_fc01": 0, "n_dropped_fc10": 0}

    def _keep(key: tuple[int, int]) -> bool:
        dy, dz = int(key[0]), int(key[1])
        if drop_dy is not None and dy == drop_dy:
            return False
        if drop_dz is not None and dz == drop_dz:
            return False
        return True

    fc00 = {k: v for k, v in params.fc00_terms.items() if _keep(k)}
    fc01 = {k: v for k, v in params.fc01_terms.items() if _keep(k)}
    fc10 = None if params.fc10_terms is None else {k: v for k, v in params.fc10_terms.items() if _keep(k)}
    dropped = {
        "dropped_dy": drop_dy,
        "dropped_dz": drop_dz,
        "n_dropped_fc00": int(len(params.fc00_terms) - len(fc00)),
        "n_dropped_fc01": int(len(params.fc01_terms) - len(fc01)),
        "n_dropped_fc10": int(0 if params.fc10_terms is None else (len(params.fc10_terms) - len(fc10))),
    }
    return replace(params, fc00_terms=fc00, fc01_terms=fc01, fc10_terms=fc10), dropped


def _apply_mass_mode(params, mass_mode_raw: str):
    """Apply model.mass_mode to MaterialKspaceParams."""
    mass_mode = str(mass_mode_raw).lower().replace("-", "_")
    if mass_mode == "ifc":
        return params, mass_mode
    if mass_mode in {"unit", "ones", "legacy_unit"}:
        return replace(params, masses=np.ones_like(params.masses, dtype=float)), "unit"
    raise ValueError("model.mass_mode must be one of: ifc, unit.")


def _grouped_ifc_operator_terms(
    ifc: IFCData,
    principal_layer_size: int,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """Independently group final IFC terms into exact principal-layer blocks."""

    size = int(principal_layer_size)
    if size <= 0:
        raise ValueError("principal_layer_size must be positive.")
    base_ndof = int(np.asarray(ifc.masses).size) * int(ifc.dof_per_atom)
    ndof = size * base_ndof
    grouped: dict[str, dict[tuple[int, int], np.ndarray]] = {
        "fc00": {},
        "fc01": {},
        "fc10": {},
    }

    for term in ifc.terms:
        block = np.asarray(term.block, dtype=np.complex128)
        if block.shape != (base_ndof, base_ndof):
            raise ValueError("Final IFC term block has an unexpected shape.")
        for row_cell in range(size):
            column_absolute = row_cell + int(term.dx)
            layer_shift = column_absolute // size
            if layer_shift not in {-1, 0, 1}:
                raise ValueError(
                    "Final IFC support exceeds nearest-neighbor principal "
                    "layers after grouping."
                )
            column_cell = column_absolute - layer_shift * size
            name = {0: "fc00", 1: "fc01", -1: "fc10"}[layer_shift]
            key = (int(term.dy), int(term.dz))
            if key not in grouped[name]:
                grouped[name][key] = np.zeros(
                    (ndof, ndof), dtype=np.complex128
                )
            rows = slice(
                row_cell * base_ndof, (row_cell + 1) * base_ndof
            )
            columns = slice(
                column_cell * base_ndof, (column_cell + 1) * base_ndof
            )
            grouped[name][key][rows, columns] += block
    return grouped


def _operator_map_hash(
    masses: np.ndarray,
    maps: dict[str, dict[tuple[int, int], np.ndarray]],
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(masses, dtype="<f8").tobytes(order="C"))
    for name in ("fc00", "fc01", "fc10"):
        digest.update(name.encode("ascii"))
        for key in sorted(maps[name]):
            digest.update(np.asarray(key, dtype="<i8").tobytes(order="C"))
            digest.update(
                np.asarray(
                    maps[name][key], dtype="<c16", order="C"
                ).tobytes(order="C")
            )
    return digest.hexdigest()


def _audit_material_kspace_operator(
    ifc: IFCData,
    params,
    device,
    *,
    random_seed: int = 20260726,
    random_q_count: int = 4,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
    stability_atol: float = 1.0e-8,
) -> dict[str, Any]:
    """Audit the exact MaterialKspace operator used by the solver.

    This comparison independently regroups the already-audited final IFC.  It
    detects any post-audit mass replacement, support completion/removal,
    block Hermitization, pinning, or other builder mutation.
    """

    base_masses = np.asarray(ifc.masses, dtype=np.float64)
    params_masses = np.asarray(params.masses, dtype=np.float64)
    if params_masses.size % base_masses.size:
        raise ValueError(
            "MaterialKspace masses do not contain an integer number of final "
            "IFC cells."
        )
    principal_layer_size = int(params_masses.size // base_masses.size)
    expected_masses = np.tile(base_masses, principal_layer_size)
    expected = _grouped_ifc_operator_terms(ifc, principal_layer_size)
    actual = {
        "fc00": {
            tuple(map(int, key)): np.asarray(value)
            for key, value in params.fc00_terms.items()
        },
        "fc01": {
            tuple(map(int, key)): np.asarray(value)
            for key, value in params.fc01_terms.items()
        },
        "fc10": {
            tuple(map(int, key)): np.asarray(value)
            for key, value in (
                {} if params.fc10_terms is None else params.fc10_terms
            ).items()
        },
    }

    support_mismatches: dict[str, dict[str, list[list[int]]]] = {}
    maximum_block_error = 0.0
    block_scale = 1.0
    finite_blocks = True
    complex128_blocks = True
    for name in ("fc00", "fc01", "fc10"):
        expected_keys = set(expected[name])
        actual_keys = set(actual[name])
        support_mismatches[name] = {
            "missing": [list(key) for key in sorted(expected_keys - actual_keys)],
            "unexpected": [list(key) for key in sorted(actual_keys - expected_keys)],
        }
        for key in sorted(expected_keys & actual_keys):
            expected_block = np.asarray(expected[name][key])
            actual_block = np.asarray(actual[name][key])
            if actual_block.shape != expected_block.shape:
                maximum_block_error = float("inf")
                continue
            finite_blocks = bool(
                finite_blocks
                and np.all(np.isfinite(actual_block.real))
                and np.all(np.isfinite(actual_block.imag))
            )
            complex128_blocks = bool(
                complex128_blocks
                and actual_block.dtype == np.dtype(np.complex128)
            )
            block_scale = max(
                block_scale, float(np.max(np.abs(expected_block)))
            )
            maximum_block_error = max(
                maximum_block_error,
                float(np.max(np.abs(actual_block - expected_block))),
            )
    support_exact = all(
        not values["missing"] and not values["unexpected"]
        for values in support_mismatches.values()
    )
    block_threshold = float(atol + rtol * block_scale)

    def sum_terms(
        terms: dict[tuple[int, int], np.ndarray], ky: float, kz: float
    ) -> np.ndarray:
        return _sum_k_terms(
            terms,
            ky=ky,
            kz=kz,
            ndof=int(expected_masses.size * int(ifc.dof_per_atom)),
        )

    mass_vector = np.repeat(expected_masses, int(ifc.dof_per_atom))
    inverse_sqrt_mass = 1.0 / np.sqrt(mass_vector)

    def normalize(block: np.ndarray) -> np.ndarray:
        return (
            inverse_sqrt_mass[:, None]
            * np.asarray(block, dtype=np.complex128)
            * inverse_sqrt_mass[None, :]
        )

    rng = np.random.default_rng(int(random_seed))
    qpoints = [
        (0.0, 0.0, 0.0),
        (float(np.pi), 0.0, 0.0),
        (0.0, float(np.pi), 0.0),
        (0.0, 0.0, float(np.pi)),
    ]
    qpoints.extend(
        tuple(float(value) for value in row)
        for row in rng.uniform(
            -np.pi, np.pi, size=(int(random_q_count), 3)
        )
    )

    maximum_explicit_error = 0.0
    maximum_solved_error = 0.0
    maximum_device_block_error = 0.0
    maximum_hermiticity_error = 0.0
    minimum_eigenvalue = float("inf")
    operator_scale = 1.0
    for qx, ky, kz in qpoints:
        expected_d00 = normalize(sum_terms(expected["fc00"], ky, kz))
        expected_d01 = normalize(sum_terms(expected["fc01"], ky, kz))
        expected_d10 = normalize(sum_terms(expected["fc10"], ky, kz))
        expected_dq = (
            expected_d00
            + expected_d01 * np.exp(1j * qx)
            + expected_d10 * np.exp(-1j * qx)
        )

        actual_d00 = normalize(sum_terms(actual["fc00"], ky, kz))
        actual_d01 = normalize(sum_terms(actual["fc01"], ky, kz))
        actual_d10 = normalize(sum_terms(actual["fc10"], ky, kz))
        actual_explicit = (
            actual_d00
            + actual_d01 * np.exp(1j * qx)
            + actual_d10 * np.exp(-1j * qx)
        )

        solved_device = device.device((ky, kz))
        solved_d00 = np.asarray(solved_device.onsite_blocks[0])
        solved_d01 = (
            np.asarray(solved_device.coupling_blocks[0])
            if solved_device.coupling_blocks
            else actual_d01
        )
        solved_dq = (
            solved_d00
            + solved_d01 * np.exp(1j * qx)
            + solved_d01.conj().T * np.exp(-1j * qx)
        )
        for onsite in solved_device.onsite_blocks:
            maximum_device_block_error = max(
                maximum_device_block_error,
                float(np.max(np.abs(np.asarray(onsite) - actual_d00))),
            )
        for coupling in solved_device.coupling_blocks:
            maximum_device_block_error = max(
                maximum_device_block_error,
                float(np.max(np.abs(np.asarray(coupling) - actual_d01))),
            )

        operator_scale = max(
            operator_scale, float(np.max(np.abs(expected_dq)))
        )
        maximum_explicit_error = max(
            maximum_explicit_error,
            float(np.max(np.abs(actual_explicit - expected_dq))),
        )
        maximum_solved_error = max(
            maximum_solved_error,
            float(np.max(np.abs(solved_dq - expected_dq))),
        )
        maximum_hermiticity_error = max(
            maximum_hermiticity_error,
            float(np.max(np.abs(solved_dq - solved_dq.conj().T))),
        )
        eigenvalues = np.linalg.eigvalsh(
            0.5 * (solved_dq + solved_dq.conj().T)
        )
        minimum_eigenvalue = min(minimum_eigenvalue, float(eigenvalues[0]))

    operator_threshold = float(atol + rtol * operator_scale)
    checks = {
        "masses_exact": bool(np.array_equal(params_masses, expected_masses)),
        "support_exact": bool(support_exact),
        "blocks_finite": bool(finite_blocks),
        "blocks_complex128": bool(complex128_blocks),
        "blocks_exact": bool(maximum_block_error <= block_threshold),
        "zero_onsite_pinning": bool(float(params.onsite_pinning) == 0.0),
        "explicit_operator_matches_ifc": bool(
            maximum_explicit_error <= operator_threshold
        ),
        "solved_operator_matches_ifc": bool(
            maximum_solved_error <= operator_threshold
        ),
        "device_blocks_match_params": bool(
            maximum_device_block_error <= operator_threshold
        ),
        "hermitian": bool(
            maximum_hermiticity_error <= operator_threshold
        ),
        "stable": bool(minimum_eigenvalue >= -float(stability_atol)),
    }
    return {
        "schema": "negfpy.material_kspace_operator_audit",
        "schema_version": 1,
        "passed": bool(all(checks.values())),
        "checks": checks,
        "random_seed": int(random_seed),
        "qpoints": [list(qpoint) for qpoint in qpoints],
        "principal_layer_size": principal_layer_size,
        "expected_hash": _operator_map_hash(expected_masses, expected),
        "actual_hash": _operator_map_hash(params_masses, actual),
        "support_mismatches": support_mismatches,
        "metrics": {
            "maximum_block_error": maximum_block_error,
            "block_threshold": block_threshold,
            "maximum_explicit_operator_error": maximum_explicit_error,
            "maximum_solved_operator_error": maximum_solved_error,
            "maximum_device_block_error": maximum_device_block_error,
            "maximum_hermiticity_error": maximum_hermiticity_error,
            "operator_threshold": operator_threshold,
            "minimum_eigenvalue": minimum_eigenvalue,
            "stability_floor": -float(stability_atol),
        },
    }


def _apply_transverse_stability_controls(params, *, ifc_metadata: dict[str, Any], drop_nyquist: bool):
    """Apply legacy Nyquist controls only to unresolved grids."""
    nyquist_info = {"dropped_dy": None, "dropped_dz": None, "n_dropped_fc00": 0, "n_dropped_fc01": 0, "n_dropped_fc10": 0}
    out = params
    if drop_nyquist:
        out, nyquist_info = _drop_nyquist_transverse_terms(out, ifc_metadata=ifc_metadata)
    # For even transverse FFT grids, a signed-index convention stores only one
    # Nyquist sign (e.g. dy=-1 for nr2=2).  That is sufficient on the sampled
    # FFT mesh, but transport later evaluates continuous k_parallel phases
    # exp(i * ky * dy), where +nyquist and -nyquist are distinct.  Split any
    # ambiguous Nyquist terms into explicit +/- partners before enforcing
    # conjugate-pair completion.
    out, transverse_split_info = _split_transverse_nyquist_terms(out, ifc_metadata=ifc_metadata)
    # Both helpers leave reader-resolved shortest images unchanged.
    out, pm_sym_info = _enforce_transverse_pm_symmetry(out, ifc_metadata=ifc_metadata)
    pm_sym_info = dict(pm_sym_info)
    pm_sym_info["transverse_nyquist_split"] = transverse_split_info
    return out, nyquist_info, pm_sym_info


def _split_transverse_nyquist_terms(params, ifc_metadata: dict[str, Any] | None = None):
    """Split ambiguous transverse Nyquist terms into explicit +/- partners.

    For even transverse grids the signed FFT convention retains only one of the
    two Nyquist signs.  To evaluate continuous transverse k, we need both signs
    explicitly present.  We therefore split any unpaired Nyquist term evenly
    across its +/- partner.
    """

    if has_phonopy_images(ifc_metadata):
        # FC01(R) pairs with FC10(-R), not necessarily with another FC01.
        return params, {"enabled": False, "reason": "already_mapped_by_reader"}
    nr = ifc_metadata.get("nr") if isinstance(ifc_metadata, dict) else None
    if nr is None or len(nr) != 3:
        return params, {"enabled": False, "reason": "missing_nr_metadata"}
    try:
        nr2 = int(nr[1])
        nr3 = int(nr[2])
    except Exception:
        return params, {"enabled": False, "reason": "invalid_nr_metadata"}

    nyq_abs_dy = (nr2 // 2) if (nr2 > 1 and nr2 % 2 == 0) else None
    nyq_abs_dz = (nr3 // 2) if (nr3 > 1 and nr3 % 2 == 0) else None
    if nyq_abs_dy is None and nyq_abs_dz is None:
        return params, {"enabled": False, "reason": "no_even_transverse_grid"}

    def _touches_nyquist(key: tuple[int, int]) -> bool:
        dy, dz = int(key[0]), int(key[1])
        if nyq_abs_dy is not None and abs(dy) == nyq_abs_dy:
            return True
        if nyq_abs_dz is not None and abs(dz) == nyq_abs_dz:
            return True
        return False

    def _split_self_conjugate_terms(terms: dict[tuple[int, int], np.ndarray] | None):
        if terms is None:
            return None, {"n_terms_in": 0, "n_terms_out": 0, "n_split": 0}
        out = {k: np.asarray(v, dtype=np.complex128).copy() for k, v in terms.items()}
        n_split = 0
        for k in list(terms.keys()):
            if not _touches_nyquist(k):
                continue
            kp = (-int(k[0]), -int(k[1]))
            if kp in out or kp == k:
                continue
            block = np.asarray(out[k], dtype=np.complex128)
            out[k] = 0.5 * block
            out[kp] = 0.5 * block.conj().T
            n_split += 1
        return out, {
            "n_terms_in": int(len(terms)),
            "n_terms_out": int(len(out)),
            "n_split": int(n_split),
        }

    def _split_interface_terms(terms: dict[tuple[int, int], np.ndarray] | None):
        if terms is None:
            return None, {"n_terms_in": 0, "n_terms_out": 0, "n_split": 0}
        out = {k: np.asarray(v, dtype=np.complex128).copy() for k, v in terms.items()}
        n_split = 0
        for k in list(terms.keys()):
            if not _touches_nyquist(k):
                continue
            kp = (-int(k[0]), -int(k[1]))
            if kp in out or kp == k:
                continue
            block = np.asarray(out[k], dtype=np.complex128)
            out[k] = 0.5 * block
            out[kp] = 0.5 * block
            n_split += 1
        return out, {
            "n_terms_in": int(len(terms)),
            "n_terms_out": int(len(out)),
            "n_split": int(n_split),
        }

    fc00, info00 = _split_self_conjugate_terms(params.fc00_terms)
    fc01, info01 = _split_interface_terms(params.fc01_terms)
    fc10, info10 = _split_interface_terms(params.fc10_terms)
    info = {
        "enabled": True,
        "nyquist_abs_dy": nyq_abs_dy,
        "nyquist_abs_dz": nyq_abs_dz,
        "fc00": info00,
        "fc01": info01,
        "fc10": info10,
    }
    return replace(params, fc00_terms=fc00, fc01_terms=fc01, fc10_terms=fc10), info


def _enforce_transverse_pm_symmetry(params, ifc_metadata: dict[str, Any] | None = None):
    """Complete missing +/- transverse terms for Nyquist shifts only.

    - Onsite terms:   fc00(dy,dz) = fc00(-dy,-dz)^†
    - Interface terms: fc10(dy,dz) = fc01(-dy,-dz)^†

    Only terms touching Nyquist transverse indices are modified. Non-Nyquist
    force-constant terms are left unchanged.
    """

    if has_phonopy_images(ifc_metadata):
        return params, {"enabled": False, "reason": "already_mapped_by_reader"}
    nr = ifc_metadata.get("nr") if isinstance(ifc_metadata, dict) else None
    if nr is None or len(nr) != 3:
        return params, {"enabled": False, "reason": "missing_nr_metadata"}
    try:
        nr2 = int(nr[1])
        nr3 = int(nr[2])
    except Exception:
        return params, {"enabled": False, "reason": "invalid_nr_metadata"}
    nyq_abs_dy = (nr2 // 2) if (nr2 > 1 and nr2 % 2 == 0) else None
    nyq_abs_dz = (nr3 // 2) if (nr3 > 1 and nr3 % 2 == 0) else None
    if nyq_abs_dy is None and nyq_abs_dz is None:
        return params, {"enabled": False, "reason": "no_even_transverse_grid"}

    def _is_nyquist_key(key: tuple[int, int]) -> bool:
        dy, dz = int(key[0]), int(key[1])
        if nyq_abs_dy is not None and abs(dy) == nyq_abs_dy:
            return True
        if nyq_abs_dz is not None and abs(dz) == nyq_abs_dz:
            return True
        return False

    def _complete_self_conjugate_pairs(terms: dict[tuple[int, int], np.ndarray] | None):
        if terms is None:
            return None, {"n_terms_in": 0, "n_terms_out": 0, "n_pairs_added": 0, "n_self_hermitianized": 0}
        out = {k: np.asarray(v, dtype=np.complex128).copy() for k, v in terms.items()}
        n_added = 0
        n_self = 0
        for k in list(out.keys()):
            if not _is_nyquist_key(k):
                continue
            kp = (-int(k[0]), -int(k[1]))
            if k == kp:
                out[k] = 0.5 * (out[k] + out[k].conj().T)
                n_self += 1
                continue
            if kp not in out:
                out[kp] = out[k].conj().T
                n_added += 1
        return out, {
            "n_terms_in": int(len(terms)),
            "n_terms_out": int(len(out)),
            "n_pairs_added": int(n_added),
            "n_self_hermitianized": int(n_self),
        }

    def _complete_cross_conjugate_pairs(
        terms_01: dict[tuple[int, int], np.ndarray],
        terms_10: dict[tuple[int, int], np.ndarray] | None,
    ):
        out01 = {k: np.asarray(v, dtype=np.complex128).copy() for k, v in terms_01.items()}
        out10 = None if terms_10 is None else {k: np.asarray(v, dtype=np.complex128).copy() for k, v in terms_10.items()}
        if out10 is None:
            return out01, None, {"n_fc01_in": int(len(terms_01)), "n_fc01_out": int(len(out01)), "n_fc10_in": 0, "n_fc10_out": 0, "n_pairs_added_to_fc01": 0, "n_pairs_added_to_fc10": 0}

        add01 = 0
        add10 = 0

        for k, b01 in list(out01.items()):
            if not _is_nyquist_key(k):
                continue
            kp = (-int(k[0]), -int(k[1]))
            if kp not in out10:
                out10[kp] = b01.conj().T
                add10 += 1

        for k, b10 in list(out10.items()):
            if not _is_nyquist_key(k):
                continue
            kp = (-int(k[0]), -int(k[1]))
            if kp not in out01:
                out01[kp] = b10.conj().T
                add01 += 1

        info = {
            "n_fc01_in": int(len(terms_01)),
            "n_fc01_out": int(len(out01)),
            "n_fc10_in": int(len(terms_10)),
            "n_fc10_out": int(len(out10)),
            "n_pairs_added_to_fc01": int(add01),
            "n_pairs_added_to_fc10": int(add10),
        }
        return out01, out10, info

    fc00, info00 = _complete_self_conjugate_pairs(params.fc00_terms)
    fc01, fc10, info01_10 = _complete_cross_conjugate_pairs(params.fc01_terms, params.fc10_terms)
    info = {
        "enabled": True,
        "nyquist_abs_dy": nyq_abs_dy,
        "nyquist_abs_dz": nyq_abs_dz,
        "fc00": info00,
        "fc01_fc10": info01_10,
    }
    return replace(params, fc00_terms=fc00, fc01_terms=fc01, fc10_terms=fc10), info


def _lead_surface_dos_kavg_adaptive_global_eta(
    omega: float,
    lead,
    kpoints: list[tuple[float, ...]],
    eta_values: tuple[float, ...],
    min_success_fraction: float,
    *,
    normalize_per_mode: bool,
    surface_gf_method: str,
    negative_tolerance: float,
) -> tuple[float, dict[str, Any]]:
    n_total = len(kpoints)
    for eta in eta_values:
        vals: list[float] = []
        for kpar in kpoints:
            try:
                dval = lead_surface_dos(
                    omega=omega,
                    lead=lead,
                    eta=eta,
                    kpar=kpar if len(kpar) > 0 else None,
                    normalize_per_mode=normalize_per_mode,
                    surface_gf_method=surface_gf_method,
                )
            except Exception:
                continue
            if not np.isfinite(dval) or dval < -negative_tolerance:
                continue
            vals.append(float(max(dval, 0.0)))
        n_success = len(vals)
        success_fraction = float(n_success / n_total)
        if n_success > 0 and success_fraction >= min_success_fraction:
            return float(np.mean(vals)), {
                "n_total": int(n_total),
                "n_success": int(n_success),
                "n_failed": int(n_total - n_success),
                "success_fraction": success_fraction,
                "complete_kmesh": bool(n_success == n_total),
                "complete_q_grid": bool(n_success == n_total),
                "release_safe": bool(n_success == n_total),
                "release_unsafe_reason": (
                    None
                    if n_success == n_total
                    else "Brillouin-zone average omits failed k-points"
                ),
                "eta_selected": float(eta),
                "eta_histogram": {float(e): (int(n_success) if float(e) == float(eta) else 0) for e in eta_values},
            }
    raise RuntimeError("No eta value satisfied global adaptive DOS quality threshold.")


def _run_transmission_omega_task(task: dict[str, Any]) -> dict[str, Any]:
    i = int(task["index"])
    w = float(task["omega_qe"])
    if w <= 0.0:
        return {"index": i, "omega_qe": w, "value": 0.0, "eta_record": None, "failure": None, "n_rejected": 0}

    eta_scheme = str(task["eta_scheme"])
    eta_fixed = float(task["eta_fixed"])
    eta_values = tuple(float(v) for v in task["eta_values"])
    w_cm1 = float(task["omega_cm1"])
    collect_rejected = bool(task["collect_rejected"])

    common = dict(
        omega=w,
        device=task["device"],
        lead_left=task["lead_left"],
        lead_right=task["lead_right"],
        kpoints=task["kpoints"],
        eta_device=task["eta_device"],
        min_success_fraction=float(task["min_success_fraction"]),
        device_to_lead_left=task["device_to_lead_left"],
        device_to_lead_right=task["device_to_lead_right"],
        surface_gf_method=str(task["surface_gf_method"]),
        omega_scale=task["omega_scale"],
        nonnegative_tolerance=float(task["nonnegative_tolerance"]),
        max_channel_factor=task["max_channel_factor"],
        collect_rejected=collect_rejected,
    )

    try:
        if eta_scheme == "fixed":
            tavg, info = transmission_kavg_adaptive_global_eta(**common, eta_values=(eta_fixed,))
        elif eta_scheme == "adaptive_global":
            tavg, info = transmission_kavg_adaptive_global_eta(**common, eta_values=eta_values)
        else:
            tavg, info = transmission_kavg_adaptive(**common, eta_values=eta_values)
        tval = float(tavg)
    except Exception as exc:
        return {
            "index": i,
            "omega_qe": w,
            "value": np.nan,
            "eta_record": None,
            "failure": {"omega_qe": w, "omega_cm1": w_cm1, "error": str(exc)},
            "n_rejected": 0,
        }

    hist = dict(info.get("eta_histogram", {}))
    used = [float(e) for e, c in hist.items() if int(c) > 0]
    max_eta_used = max(used) if used else np.nan
    eta_record = {
        "omega_qe": w,
        "omega_cm1": w_cm1,
        "n_total_kpoints": int(info.get("n_total", len(task["kpoints"]))),
        "n_success_kpoints": int(info.get("n_success", 0)),
        "n_failed_kpoints": int(info.get("n_failed", 0)),
        "success_fraction": float(info.get("success_fraction", 0.0)),
        "complete_kmesh": bool(info.get("complete_kmesh", False)),
        "complete_q_grid": bool(info.get("complete_q_grid", False)),
        "release_safe": bool(info.get("release_safe", False)),
        "release_unsafe_reason": info.get(
            "release_unsafe_reason",
            None,
        ),
        "eta_histogram": hist,
        "eta_selected": info.get("eta_selected", None),
        "max_eta_used": None if not np.isfinite(max_eta_used) else float(max_eta_used),
        "max_eta_over_omega": None if not np.isfinite(max_eta_used) else float(max_eta_used / w),
    }
    return {
        "index": i,
        "omega_qe": w,
        "value": tval,
        "eta_record": eta_record,
        "failure": None,
        "n_rejected": int(info.get("n_rejected", 0)) if collect_rejected else 0,
    }


_TRANSMISSION_PROCESS_STATE: dict[str, Any] | None = None


def _set_transmission_process_state(state: dict[str, Any] | None) -> None:
    global _TRANSMISSION_PROCESS_STATE
    _TRANSMISSION_PROCESS_STATE = state


def _run_transmission_omega_task_process(light_task: dict[str, Any]) -> dict[str, Any]:
    state = _TRANSMISSION_PROCESS_STATE
    if state is None:
        raise RuntimeError("Transmission process state is not initialized.")
    w_cm1 = float(light_task["omega_cm1"])
    use_low = bool(light_task["use_low_kmesh"])
    full_task = {
        "index": int(light_task["index"]),
        "omega_qe": float(light_task["omega_qe"]),
        "eta_scheme": state["eta_scheme"],
        "eta_fixed": state["eta_fixed"],
        "eta_values": tuple(float(v) for v in light_task["eta_values"]),
        "omega_cm1": w_cm1,
        "collect_rejected": state["collect_rejected"],
        "device": state["device"],
        "lead_left": state["lead_left"],
        "lead_right": state["lead_right"],
        "kpoints": state["kpoints_low"] if use_low else state["kpoints_high"],
        "eta_device": state["eta_device"],
        "min_success_fraction": state["min_success_fraction"],
        "device_to_lead_left": state["device_to_lead_left"],
        "device_to_lead_right": state["device_to_lead_right"],
        "surface_gf_method": state["surface_gf_method"],
        "omega_scale": state["omega_scale"],
        "nonnegative_tolerance": state["nonnegative_tolerance"],
        "max_channel_factor": state["max_channel_factor"],
    }
    return _run_transmission_omega_task(full_task)


def _run_transmission(
    cfg: dict[str, Any],
    *,
    device,
    lead_left,
    lead_right,
    device_to_lead_left=None,
    device_to_lead_right=None,
    omegas: np.ndarray,
    kmesh: dict[str, Any],
) -> dict[str, Any]:
    scfg = dict(cfg.get("solver", {}))
    sgf_method = str(scfg.get("surface_gf_method", "generalized_eigen_svd"))
    eta_scheme, eta_fixed, eta_values_base = _validated_eta_controls(
        scfg
    )
    eta_device_raw = scfg.get("eta_device", None)
    eta_device = None if eta_device_raw is None else float(eta_device_raw)
    min_success_fraction = float(scfg.get("min_success_fraction", 1.0))
    nonnegative_tolerance = float(scfg.get("nonnegative_tolerance", 1e-8))
    max_channel_factor_raw = scfg.get("max_channel_factor", 1.5)
    max_channel_factor = None if max_channel_factor_raw is None else float(max_channel_factor_raw)
    collect_rejected = bool(scfg.get("collect_rejected", False))
    max_eta_over_omega_raw = scfg.get("max_eta_over_omega", None)
    max_eta_over_omega = None if max_eta_over_omega_raw is None else float(max_eta_over_omega_raw)
    eta_ratio_cm1_min_raw = scfg.get("eta_ratio_cm1_min", None)
    eta_ratio_cm1_min = None if eta_ratio_cm1_min_raw is None else float(eta_ratio_cm1_min_raw)
    parallel_cfg = _resolve_parallel_solver_config(scfg)

    omega_scale_mode = str(scfg.get("omega_scale_mode", "none")).lower()
    if omega_scale_mode == "ev":
        omega_scale = float(np.asarray(qe_ev_to_omega(1.0), dtype=float))
    elif omega_scale_mode == "none":
        omega_scale = None
    else:
        raise ValueError("solver.omega_scale_mode must be 'none' or 'ev'.")

    vals = np.zeros_like(omegas, dtype=float)
    omega_failures: list[dict[str, Any]] = []
    eta_records: list[dict[str, Any]] = []
    rejected_total = 0
    success_count = 0
    fail_count = 0
    eta_records_by_index: list[dict[str, Any] | None] = [None] * int(len(omegas))
    omega_failures_by_index: list[dict[str, Any] | None] = [None] * int(len(omegas))

    tasks_thread: list[dict[str, Any]] = []
    tasks_light: list[dict[str, Any]] = []
    for i, w in enumerate(omegas):
        w_float = float(w)
        if w_float <= 0.0:
            tasks_light.append(
                {
                    "index": i,
                    "omega_qe": w_float,
                    "eta_values": (),
                    "omega_cm1": 0.0,
                    "use_low_kmesh": True,
                }
            )
            tasks_thread.append(
                {
                    "index": i,
                    "omega_qe": w_float,
                    "eta_scheme": eta_scheme,
                    "eta_fixed": eta_fixed,
                    "eta_values": (),
                    "omega_cm1": 0.0,
                    "collect_rejected": collect_rejected,
                    "device": device,
                    "lead_left": lead_left,
                    "lead_right": lead_right,
                    "kpoints": [],
                    "eta_device": eta_device,
                    "min_success_fraction": min_success_fraction,
                    "device_to_lead_left": device_to_lead_left,
                    "device_to_lead_right": device_to_lead_right,
                    "surface_gf_method": sgf_method,
                    "omega_scale": omega_scale,
                    "nonnegative_tolerance": nonnegative_tolerance,
                    "max_channel_factor": max_channel_factor,
                }
            )
            continue
        w_cm1 = float(np.asarray(qe_omega_to_cm1(w_float), dtype=float))
        use_low = bool(w_cm1 <= float(kmesh["low_cm1"]))
        kpts = kmesh["low"]["kpoints"] if use_low else kmesh["high"]["kpoints"]
        eta_values = _resolve_eta_values_for_omega(
            w_float,
            w_cm1,
            eta_values=eta_values_base,
            max_eta_over_omega=max_eta_over_omega,
            eta_ratio_cm1_min=eta_ratio_cm1_min,
        )
        tasks_light.append(
            {
                "index": i,
                "omega_qe": w_float,
                "eta_values": eta_values,
                "omega_cm1": w_cm1,
                "use_low_kmesh": use_low,
            }
        )
        tasks_thread.append(
            {
                "index": i,
                "omega_qe": w_float,
                "eta_scheme": eta_scheme,
                "eta_fixed": eta_fixed,
                "eta_values": eta_values,
                "omega_cm1": w_cm1,
                "collect_rejected": collect_rejected,
                "device": device,
                "lead_left": lead_left,
                "lead_right": lead_right,
                "kpoints": kpts,
                "eta_device": eta_device,
                "min_success_fraction": min_success_fraction,
                "device_to_lead_left": device_to_lead_left,
                "device_to_lead_right": device_to_lead_right,
                "surface_gf_method": sgf_method,
                "omega_scale": omega_scale,
                "nonnegative_tolerance": nonnegative_tolerance,
                "max_channel_factor": max_channel_factor,
            }
        )

    def _consume_task_result(res: dict[str, Any], *, progress_index: int) -> None:
        nonlocal success_count, fail_count, rejected_total
        idx = int(res["index"])
        vals[idx] = float(res["value"])
        if res.get("failure") is not None:
            omega_failures_by_index[idx] = dict(res["failure"])
            fail_count += 1
        else:
            eta_record = res.get("eta_record")
            if eta_record is not None:
                eta_records_by_index[idx] = dict(eta_record)
            if collect_rejected:
                rejected_total += int(res.get("n_rejected", 0))
            success_count += 1
        _log_omega_progress(
            cfg=cfg,
            calc_label="transmission",
            i=progress_index,
            total=int(len(omegas)),
            omega_qe=float(res["omega_qe"]),
            success_count=success_count,
            fail_count=fail_count,
        )

    run_parallel = bool(parallel_cfg["enabled"]) and len(tasks_light) > 1
    with _openblas_thread_limit(parallel_cfg["blas_threads"] if run_parallel else None):
        if run_parallel:
            backend = str(parallel_cfg["backend"])
            done_count = 0
            if backend == "thread":
                with concurrent.futures.ThreadPoolExecutor(max_workers=int(parallel_cfg["workers"])) as ex:
                    futures = [ex.submit(_run_transmission_omega_task, t) for t in tasks_thread]
                    for fut in concurrent.futures.as_completed(futures):
                        done_count += 1
                        _consume_task_result(fut.result(), progress_index=done_count - 1)
            elif backend == "process":
                if os.name != "posix":
                    raise RuntimeError("solver.parallel.backend='process' currently requires POSIX (fork).")
                proc_state = {
                    "eta_scheme": eta_scheme,
                    "eta_fixed": eta_fixed,
                    "collect_rejected": collect_rejected,
                    "device": device,
                    "lead_left": lead_left,
                    "lead_right": lead_right,
                    "kpoints_low": kmesh["low"]["kpoints"],
                    "kpoints_high": kmesh["high"]["kpoints"],
                    "eta_device": eta_device,
                    "min_success_fraction": min_success_fraction,
                    "device_to_lead_left": device_to_lead_left,
                    "device_to_lead_right": device_to_lead_right,
                    "surface_gf_method": sgf_method,
                    "omega_scale": omega_scale,
                    "nonnegative_tolerance": nonnegative_tolerance,
                    "max_channel_factor": max_channel_factor,
                }
                _set_transmission_process_state(proc_state)
                try:
                    ctx = mp.get_context("fork")
                    with concurrent.futures.ProcessPoolExecutor(max_workers=int(parallel_cfg["workers"]), mp_context=ctx) as ex:
                        futures = [ex.submit(_run_transmission_omega_task_process, t) for t in tasks_light]
                        for fut in concurrent.futures.as_completed(futures):
                            done_count += 1
                            _consume_task_result(fut.result(), progress_index=done_count - 1)
                finally:
                    _set_transmission_process_state(None)
            else:
                raise RuntimeError(f"Unsupported parallel backend '{backend}'.")
        else:
            for i, task in enumerate(tasks_thread):
                _consume_task_result(_run_transmission_omega_task(task), progress_index=i)

    eta_records = [r for r in eta_records_by_index if r is not None]
    omega_failures = [f for f in omega_failures_by_index if f is not None]

    if np.all(~np.isfinite(vals)):
        raise RuntimeError("Transmission calculation failed for all omega points.")

    vals = np.where(np.isfinite(vals), vals, np.nan)
    vals = np.where(vals < 0.0, np.maximum(vals, -1e-12), vals)
    vals = np.where(np.isfinite(vals), np.clip(vals, 0.0, None), np.nan)
    max_ratio = max((r["max_eta_over_omega"] for r in eta_records if r["max_eta_over_omega"] is not None), default=None)
    positive_omega_count = int(np.count_nonzero(omegas > 0.0))
    complete_frequency_grid = bool(np.all(np.isfinite(vals)) and not omega_failures)
    complete_kmesh = bool(
        len(eta_records) == positive_omega_count
        and all(record["complete_kmesh"] for record in eta_records)
    )
    complete_q_grid = bool(
        len(eta_records) == positive_omega_count
        and all(record["complete_q_grid"] for record in eta_records)
    )
    release_safe = bool(
        complete_frequency_grid
        and complete_q_grid
        and all(record["release_safe"] for record in eta_records)
    )
    return {
        "values": vals,
        "eta_records": eta_records,
        "omega_failures": omega_failures,
        "n_rejected_total": int(rejected_total),
        "summary": {
            "surface_gf_method": sgf_method,
            "eta_scheme": eta_scheme,
            "eta_fixed": eta_fixed,
            "eta_values_base": eta_values_base,
            "eta_device": eta_device,
            "min_success_fraction": min_success_fraction,
            "parallel": {
                "enabled": bool(parallel_cfg["enabled"]),
                "backend": str(parallel_cfg["backend"]),
                "workers": int(parallel_cfg["workers"]),
                "blas_threads": parallel_cfg["blas_threads"],
            },
            "max_eta_over_omega": max_ratio,
            "n_omega_failures": len(omega_failures),
            "complete_frequency_grid": complete_frequency_grid,
            "complete_kmesh": complete_kmesh,
            "complete_q_grid": complete_q_grid,
            "release_safe": release_safe,
        },
    }

def _run_dos(
    cfg: dict[str, Any],
    *,
    lead,
    omegas: np.ndarray,
    kmesh: dict[str, Any],
) -> dict[str, Any]:
    scfg = dict(cfg.get("solver", {}))
    dcfg = dict(cfg.get("dos", {}))

    sgf_method = str(scfg.get("surface_gf_method", "generalized_eigen_svd"))
    eta_scheme, eta_fixed, eta_values_base = _validated_eta_controls(
        scfg
    )
    min_success_fraction = float(scfg.get("min_success_fraction", 1.0))
    max_eta_over_omega_raw = scfg.get("max_eta_over_omega", None)
    max_eta_over_omega = None if max_eta_over_omega_raw is None else float(max_eta_over_omega_raw)
    eta_ratio_cm1_min_raw = scfg.get("eta_ratio_cm1_min", None)
    eta_ratio_cm1_min = None if eta_ratio_cm1_min_raw is None else float(eta_ratio_cm1_min_raw)

    normalize_per_mode = bool(dcfg.get("normalize_per_mode", False))
    negative_tolerance = float(dcfg.get("negative_tolerance", 1e-12))

    vals = np.zeros_like(omegas, dtype=float)
    omega_failures: list[dict[str, Any]] = []
    eta_records: list[dict[str, Any]] = []
    success_count = 0
    fail_count = 0

    for i, w in enumerate(omegas):
        if w < 0.0:
            vals[i] = np.nan
            fail_count += 1
            _log_omega_progress(
                cfg=cfg,
                calc_label="dos",
                i=i,
                total=int(len(omegas)),
                omega_qe=float(w),
                success_count=success_count,
                fail_count=fail_count,
            )
            continue
        w_cm1 = float(np.asarray(qe_omega_to_cm1(w), dtype=float))
        kpts = kmesh["low"]["kpoints"] if w_cm1 <= float(kmesh["low_cm1"]) else kmesh["high"]["kpoints"]
        eta_values = _resolve_eta_values_for_omega(
            float(max(w, 1e-30)),
            w_cm1,
            eta_values=eta_values_base,
            max_eta_over_omega=max_eta_over_omega,
            eta_ratio_cm1_min=eta_ratio_cm1_min,
        )
        try:
            if eta_scheme == "fixed":
                dval = lead_surface_dos_kavg(
                    omega=float(w),
                    lead=lead,
                    kpoints=kpts,
                    eta=eta_fixed,
                    normalize_per_mode=normalize_per_mode,
                    surface_gf_method=sgf_method,
                )
                info: dict[str, Any] = {
                    "n_total": int(len(kpts)),
                    "n_success": int(len(kpts)),
                    "n_failed": 0,
                    "success_fraction": 1.0,
                    "complete_kmesh": True,
                    "complete_q_grid": True,
                    "release_safe": True,
                    "eta_selected": float(eta_fixed),
                    "eta_histogram": {float(eta_fixed): int(len(kpts))},
                }
            elif eta_scheme == "adaptive_global":
                dval, info = _lead_surface_dos_kavg_adaptive_global_eta(
                    omega=float(w),
                    lead=lead,
                    kpoints=kpts,
                    eta_values=eta_values,
                    min_success_fraction=min_success_fraction,
                    normalize_per_mode=normalize_per_mode,
                    surface_gf_method=sgf_method,
                    negative_tolerance=negative_tolerance,
                )
            else:
                dval, info = lead_surface_dos_kavg_adaptive(
                    omega=float(w),
                    lead=lead,
                    kpoints=kpts,
                    eta_values=eta_values,
                    min_success_fraction=min_success_fraction,
                    normalize_per_mode=normalize_per_mode,
                    surface_gf_method=sgf_method,
                )
            vals[i] = float(max(dval, 0.0))
        except Exception as exc:
            vals[i] = np.nan
            omega_failures.append({"omega_qe": float(w), "omega_cm1": w_cm1, "error": str(exc)})
            fail_count += 1
            _log_omega_progress(
                cfg=cfg,
                calc_label="dos",
                i=i,
                total=int(len(omegas)),
                omega_qe=float(w),
                success_count=success_count,
                fail_count=fail_count,
            )
            continue

        hist = dict(info.get("eta_histogram", {}))
        used = [float(e) for e, c in hist.items() if int(c) > 0]
        max_eta_used = max(used) if used else np.nan
        eta_records.append(
            {
                "omega_qe": float(w),
                "omega_cm1": w_cm1,
                "n_total_kpoints": int(info.get("n_total", len(kpts))),
                "n_success_kpoints": int(info.get("n_success", 0)),
                "n_failed_kpoints": int(info.get("n_failed", 0)),
                "success_fraction": float(info.get("success_fraction", 0.0)),
                "complete_kmesh": bool(info.get("complete_kmesh", False)),
                "complete_q_grid": bool(info.get("complete_q_grid", False)),
                "release_safe": bool(info.get("release_safe", False)),
                "release_unsafe_reason": info.get(
                    "release_unsafe_reason",
                    None,
                ),
                "eta_histogram": hist,
                "eta_selected": info.get("eta_selected", None),
                "max_eta_used": None if not np.isfinite(max_eta_used) else float(max_eta_used),
                "max_eta_over_omega": None
                if not np.isfinite(max_eta_used) or w <= 0.0
                else float(max_eta_used / float(w)),
            }
        )
        success_count += 1
        _log_omega_progress(
            cfg=cfg,
            calc_label="dos",
            i=i,
            total=int(len(omegas)),
            omega_qe=float(w),
            success_count=success_count,
            fail_count=fail_count,
        )

    if np.all(~np.isfinite(vals)):
        raise RuntimeError("DOS calculation failed for all omega points.")
    max_ratio = max((r["max_eta_over_omega"] for r in eta_records if r["max_eta_over_omega"] is not None), default=None)
    nonnegative_omega_count = int(np.count_nonzero(omegas >= 0.0))
    complete_frequency_grid = bool(np.all(np.isfinite(vals)) and not omega_failures)
    complete_kmesh = bool(
        len(eta_records) == nonnegative_omega_count
        and all(record["complete_kmesh"] for record in eta_records)
    )
    complete_q_grid = bool(
        len(eta_records) == nonnegative_omega_count
        and all(record["complete_q_grid"] for record in eta_records)
    )
    release_safe = bool(
        complete_frequency_grid
        and complete_q_grid
        and all(record["release_safe"] for record in eta_records)
    )
    return {
        "values": vals,
        "eta_records": eta_records,
        "omega_failures": omega_failures,
        "summary": {
            "surface_gf_method": sgf_method,
            "eta_scheme": eta_scheme,
            "eta_fixed": eta_fixed,
            "eta_values_base": eta_values_base,
            "min_success_fraction": min_success_fraction,
            "normalize_per_mode": normalize_per_mode,
            "max_eta_over_omega": max_ratio,
            "n_omega_failures": len(omega_failures),
            "complete_frequency_grid": complete_frequency_grid,
            "complete_kmesh": complete_kmesh,
            "complete_q_grid": complete_q_grid,
            "release_safe": release_safe,
        },
    }


def _run_thermal_conductance(cfg: dict[str, Any], *, cfg_dir: Path) -> dict[str, Any]:
    tcfg = dict(cfg.get("thermal", {}))
    src_rel = tcfg.get("transmission_path", None)
    report_rel = tcfg.get("transmission_report_path", None)
    if src_rel is None and report_rel is None:
        raise ValueError(
            "Provide thermal.transmission_path or thermal.transmission_report_path "
            "for thermal_conductance calculation."
        )
    if src_rel is None:
        report_path = _resolve_path(cfg_dir, report_rel).resolve()
        rep = _load_json_config(report_path)
        outputs = dict(rep.get("outputs", {}))
        data_ref = outputs.get("data", None)
        if data_ref is None:
            raise ValueError("transmission report does not contain outputs.data.")
        transmission_path = Path(data_ref)
        if not transmission_path.is_absolute():
            candidate_cwd = transmission_path.resolve()
            if candidate_cwd.exists():
                transmission_path = candidate_cwd
            else:
                transmission_path = (report_path.parent / transmission_path).resolve()
    else:
        transmission_path = _resolve_path(cfg_dir, src_rel).resolve()
    spec = _load_transmission_spectrum(transmission_path)

    t_min = float(tcfg.get("temperature_min_k", 0.0))
    t_max = float(tcfg.get("temperature_max_k", 400.0))
    n_t = int(tcfg.get("n_temperature_points", 161))
    if n_t <= 1:
        raise ValueError("thermal.n_temperature_points must be > 1.")
    if t_max < t_min:
        raise ValueError("thermal.temperature_max_k must be >= thermal.temperature_min_k.")
    temperatures_k = np.linspace(t_min, t_max, n_t, dtype=float)

    g_lattice = _thermal_conductance_from_spectrum(
        omega_qe=np.asarray(spec["omega_qe"], dtype=float),
        transmission_vals=np.asarray(spec["transmission"], dtype=float),
        temperatures_k=temperatures_k,
    )

    g_area = None
    if spec.get("transmission_per_m2") is not None:
        g_area = _thermal_conductance_from_spectrum(
            omega_qe=np.asarray(spec["omega_qe"], dtype=float),
            transmission_vals=np.asarray(spec["transmission_per_m2"], dtype=float),
            temperatures_k=temperatures_k,
        )
    return {
        "temperatures_k": temperatures_k,
        "conductance_w_per_k": g_lattice,
        "conductance_per_area_w_m2_k": g_area,
        "summary": {
            "transmission_path": str(transmission_path),
            "temperature_min_k": t_min,
            "temperature_max_k": t_max,
            "n_temperature_points": n_t,
            "has_transmission_per_m2": bool(spec.get("transmission_per_m2") is not None),
            "transmission_metadata": dict(spec.get("metadata", {})),
        },
    }


def _run_dispersion(cfg: dict[str, Any], *, lead) -> dict[str, Any]:
    dcfg = dict(cfg.get("dispersion", {}))
    kx_min = float(dcfg.get("kx_min", 0.0))
    kx_max = float(dcfg.get("kx_max", np.pi))
    n_kx = int(dcfg.get("n_kx", 240))
    if n_kx <= 1:
        raise ValueError("dispersion.n_kx must be > 1.")
    kpar_raw = dcfg.get("kpar", [0.0, 0.0])
    if not isinstance(kpar_raw, list) or len(kpar_raw) > 2:
        raise ValueError("dispersion.kpar must be a list with 0-2 values.")
    if len(kpar_raw) == 0:
        ky, kz = 0.0, 0.0
    elif len(kpar_raw) == 1:
        ky, kz = float(kpar_raw[0]), 0.0
    else:
        ky, kz = float(kpar_raw[0]), float(kpar_raw[1])
    negative_tolerance = float(dcfg.get("negative_tolerance", 1e-8))
    allow_unstable = bool(dcfg.get("allow_unstable", False))

    kx = np.linspace(kx_min, kx_max, n_kx)
    omega4 = lead_phonon_dispersion_3d(
        lead=lead,
        kx_points=kx,
        ky_points=[ky],
        kz_points=[kz],
        negative_tolerance=negative_tolerance,
        allow_unstable=allow_unstable,
    )
    bands = omega4[:, 0, 0, :]
    return {
        "kx": kx,
        "bands_qe": bands,
        "bands_cm1": np.asarray(qe_omega_to_cm1(bands), dtype=float),
        "summary": {
            "kpar": [ky, kz],
            "n_kx": int(n_kx),
            "n_modes": int(bands.shape[1]),
            "negative_tolerance": negative_tolerance,
            "allow_unstable": allow_unstable,
        },
    }


def _save_spectrum_data(
    path: Path,
    omegas: np.ndarray,
    values: np.ndarray,
    value_name: str,
    *,
    extra_columns: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x_thz = np.asarray(qe_omega_to_thz(omegas), dtype=float)
    x_cm1 = np.asarray(qe_omega_to_cm1(omegas), dtype=float)
    extra_columns = {} if extra_columns is None else dict(extra_columns)
    metadata = {} if metadata is None else dict(metadata)
    for k, v in extra_columns.items():
        arr = np.asarray(v, dtype=float)
        if arr.shape != np.asarray(omegas).shape:
            raise ValueError(f"extra column '{k}' must have same shape as omegas.")
        extra_columns[k] = arr
    with path.open("w", encoding="utf-8") as fh:
        if len(metadata) > 0:
            fh.write(f"# meta_json: {json.dumps(_to_builtin(metadata), sort_keys=True)}\n")
        header = ["omega_qe", "freq_thz", "freq_cm^-1", value_name] + list(extra_columns.keys())
        fh.write("# " + "\t".join(header) + "\n")
        for i, (w, thz, cm1, v) in enumerate(zip(omegas, x_thz, x_cm1, values)):
            v_str = "nan" if not np.isfinite(v) else f"{float(v):.12e}"
            row = [f"{float(w):.10e}", f"{float(thz):.8f}", f"{float(cm1):.8f}", v_str]
            for key in extra_columns:
                vv = float(extra_columns[key][i])
                row.append("nan" if not np.isfinite(vv) else f"{vv:.12e}")
            fh.write("\t".join(row) + "\n")


def _save_dispersion_data(path: Path, kx: np.ndarray, bands_qe: np.ndarray, bands_cm1: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        cols = "\t".join(f"mode{i}" for i in range(bands_qe.shape[1]))
        cols_cm1 = "\t".join(f"mode{i}_cm1" for i in range(bands_qe.shape[1]))
        fh.write(f"# kx\tkx_over_pi\t{cols}\t{cols_cm1}\n")
        for i in range(kx.size):
            qe_vals = "\t".join(f"{float(v):.12e}" for v in bands_qe[i])
            cm_vals = "\t".join(f"{float(v):.8f}" for v in bands_cm1[i])
            fh.write(f"{float(kx[i]):.10e}\t{float(kx[i]/np.pi):.10e}\t{qe_vals}\t{cm_vals}\n")


def _save_thermal_conductance_data(
    path: Path,
    temperatures_k: np.ndarray,
    conductance_w_per_k: np.ndarray,
    *,
    conductance_per_area_w_m2_k: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {} if metadata is None else dict(metadata)
    with path.open("w", encoding="utf-8") as fh:
        if len(metadata) > 0:
            fh.write(f"# meta_json: {json.dumps(_to_builtin(metadata), sort_keys=True)}\n")
        if conductance_per_area_w_m2_k is None:
            fh.write("# temperature_K\tconductance_W_per_K\n")
            for t, g in zip(temperatures_k, conductance_w_per_k):
                fh.write(f"{float(t):.8f}\t{float(g):.12e}\n")
        else:
            fh.write("# temperature_K\tconductance_W_per_K\tconductance_per_area_W_per_m2K\n")
            for t, g, ga in zip(temperatures_k, conductance_w_per_k, conductance_per_area_w_m2_k):
                fh.write(f"{float(t):.8f}\t{float(g):.12e}\t{float(ga):.12e}\n")


def _plot_spectrum(path: Path, x: np.ndarray, y: np.ndarray, *, xlabel: str, ylabel: str, title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x, y, color="tab:blue", lw=1.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220)


def _plot_thermal_conductance(path: Path, temperatures_k: np.ndarray, conductance: np.ndarray, *, ylabel: str, title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(temperatures_k, conductance, color="tab:red", lw=1.8)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=220)


def _plot_curve_with_band(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    y_std: np.ndarray | None,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(x, y, color="tab:blue", lw=1.8, label="mean")
    if y_std is not None:
        ys = np.asarray(y_std, dtype=float)
        ax.fill_between(x, y - ys, y + ys, color="tab:blue", alpha=0.22, label=r"$\pm$ std")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    if y_std is not None:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=220)


def _plot_dispersion(path: Path, kx: np.ndarray, bands_cm1: np.ndarray, *, title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for m in range(bands_cm1.shape[1]):
        ax.plot(kx / np.pi, bands_cm1[:, m], color="tab:blue", lw=1.0, alpha=0.65)
    ax.set_xlabel(r"$k_x / \pi$")
    ax.set_ylabel(r"Frequency (cm$^{-1}$)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)


def _compute_fcs_k_moments(
    cfg: dict[str, Any],
    *,
    device,
    lead_left,
    lead_right,
    device_to_lead_left,
    device_to_lead_right,
    omegas: np.ndarray,
    kmesh: dict[str, Any],
) -> dict[str, np.ndarray]:
    scfg = dict(cfg.get("solver", {}))
    sgf_method = str(scfg.get("surface_gf_method", "generalized_eigen_svd"))
    eta_scheme, eta_fixed, eta_values_base = _validated_eta_controls(
        scfg
    )
    eta_device_raw = scfg.get("eta_device", None)
    eta_device = None if eta_device_raw is None else float(eta_device_raw)
    min_success_fraction = float(scfg.get("min_success_fraction", 1.0))
    nonnegative_tolerance = float(scfg.get("nonnegative_tolerance", 1e-8))
    max_eta_over_omega_raw = scfg.get("max_eta_over_omega", None)
    max_eta_over_omega = None if max_eta_over_omega_raw is None else float(max_eta_over_omega_raw)
    eta_ratio_cm1_min_raw = scfg.get("eta_ratio_cm1_min", None)
    eta_ratio_cm1_min = None if eta_ratio_cm1_min_raw is None else float(eta_ratio_cm1_min_raw)
    if eta_scheme not in {"fixed", "adaptive_global"}:
        eta_scheme = "adaptive_global"

    n_omega = int(len(omegas))
    t_mean = np.full((n_omega,), np.nan, dtype=float)
    t2_mean = np.full((n_omega,), np.nan, dtype=float)
    eta_selected = np.full((n_omega,), np.nan, dtype=float)
    n_k_success = np.zeros((n_omega,), dtype=int)
    n_k_total = np.zeros((n_omega,), dtype=int)
    omega_failures: list[dict[str, Any]] = []

    for i, w in enumerate(omegas):
        if w <= 0.0:
            t_mean[i] = 0.0
            t2_mean[i] = 0.0
            continue
        w_cm1 = float(np.asarray(qe_omega_to_cm1(w), dtype=float))
        kpts = kmesh["low"]["kpoints"] if w_cm1 <= float(kmesh["low_cm1"]) else kmesh["high"]["kpoints"]
        n_k_total[i] = int(len(kpts))
        eta_values = _resolve_eta_values_for_omega(
            float(w),
            w_cm1,
            eta_values=eta_values_base,
            max_eta_over_omega=max_eta_over_omega,
            eta_ratio_cm1_min=eta_ratio_cm1_min,
        )
        eta_try = (eta_fixed,) if eta_scheme == "fixed" else eta_values

        accepted: np.ndarray | None = None
        used_eta = np.nan
        for eta in eta_try:
            vals: list[float] = []
            for kpar in kpts:
                try:
                    tval = transmission(
                        omega=float(w),
                        device=device,
                        lead_left=lead_left,
                        lead_right=lead_right,
                        eta=float(eta),
                        eta_device=eta_device,
                        kpar=kpar,
                        device_to_lead_left=device_to_lead_left,
                        device_to_lead_right=device_to_lead_right,
                        surface_gf_method=sgf_method,
                    )
                except Exception:
                    continue
                if (not np.isfinite(tval)) or (tval < -nonnegative_tolerance):
                    continue
                vals.append(float(max(tval, 0.0)))
            frac = float(len(vals) / max(len(kpts), 1))
            if len(vals) > 0 and frac >= min_success_fraction:
                accepted = np.asarray(vals, dtype=float)
                used_eta = float(eta)
                break

        if accepted is None:
            omega_failures.append({"omega_qe": float(w), "omega_cm1": w_cm1, "reason": "no_eta_passed_threshold"})
            continue

        t_mean[i] = float(np.mean(accepted))
        t2_mean[i] = float(np.mean(accepted * accepted))
        eta_selected[i] = float(used_eta)
        n_k_success[i] = int(accepted.size)

    return {
        "t_mean": t_mean,
        "t2_mean": t2_mean,
        "eta_selected": eta_selected,
        "n_k_success": n_k_success,
        "n_k_total": n_k_total,
        "omega_failures": omega_failures,
    }


def _run_fcs(
    cfg: dict[str, Any],
    *,
    omegas: np.ndarray,
    kmesh: dict[str, Any],
    device,
    lead_left,
    lead_right,
    device_to_lead_left,
    device_to_lead_right,
    area_m2: float | None,
) -> dict[str, Any]:
    fcfg = dict(cfg.get("fcs", {}))
    x_mode = str(fcfg.get("x", "temperature")).lower().replace("-", "_")
    y_mode = str(fcfg.get("y", "conductance_per_area")).lower().replace("-", "_")
    if x_mode not in {"temperature", "temperature_bias"}:
        raise ValueError("fcs.x must be 'temperature' or 'temperature_bias'.")
    if y_mode not in {"heat_current", "heat_current_per_area", "conductance", "conductance_per_area"}:
        raise ValueError("fcs.y must be one of: heat_current, heat_current_per_area, conductance, conductance_per_area.")

    t_min = float(fcfg.get("temperature_min_k", 50.0))
    t_max = float(fcfg.get("temperature_max_k", 1000.0))
    n_points = int(fcfg.get("n_points", 120))
    tau_s = float(fcfg.get("measurement_time_s", 1e-6))
    if n_points < 2:
        raise ValueError("fcs.n_points must be >= 2.")
    if tau_s <= 0.0:
        raise ValueError("fcs.measurement_time_s must be positive.")

    moments = _compute_fcs_k_moments(
        cfg,
        device=device,
        lead_left=lead_left,
        lead_right=lead_right,
        device_to_lead_left=device_to_lead_left,
        device_to_lead_right=device_to_lead_right,
        omegas=omegas,
        kmesh=kmesh,
    )

    omega_rad_s = np.asarray(qe_omega_to_rad_s(omegas), dtype=float)
    valid = np.isfinite(moments["t_mean"]) & np.isfinite(moments["t2_mean"])
    positive = omegas > 0.0
    complete_kmesh = bool(
        np.all(
            np.asarray(moments["n_k_success"])[positive]
            == np.asarray(moments["n_k_total"])[positive]
        )
    )
    complete_q_grid = complete_kmesh
    complete_frequency_grid = bool(np.all(valid))
    release_safe = bool(
        complete_q_grid
        and complete_frequency_grid
        and not moments["omega_failures"]
    )
    if int(np.sum(valid)) < 2:
        raise RuntimeError("FCS failed: insufficient converged omega points.")
    om = omega_rad_s[valid]
    t1 = np.asarray(moments["t_mean"], dtype=float)[valid]
    t2 = np.asarray(moments["t2_mean"], dtype=float)[valid]

    if x_mode == "temperature":
        temp_mode = str(fcfg.get("temperature_mode", "fixed_delta")).lower().replace("-", "_")
        if temp_mode == "fixed_right":
            tr_fixed = float(fcfg.get("temperature_right_k", 300.0))
            xvals = np.linspace(t_min, t_max, n_points, endpoint=True)
            t_left = xvals
            t_right = np.full_like(xvals, tr_fixed)
            x_label = "Temperature Left (K)"
        else:
            dT = float(fcfg.get("delta_t_k", 10.0))
            if dT <= 0.0:
                raise ValueError("fcs.delta_t_k must be positive.")
            xvals = np.linspace(t_min, t_max, n_points, endpoint=True)
            t_left = xvals + 0.5 * dT
            t_right = xvals - 0.5 * dT
            x_label = "Average Temperature (K)"
    else:
        tavg = float(fcfg.get("temperature_avg_k", 300.0))
        xvals = np.linspace(t_min, t_max, n_points, endpoint=True)
        t_left = tavg + 0.5 * xvals
        t_right = tavg - 0.5 * xvals
        x_label = "Temperature Bias (K)"

    if np.any(t_left <= 0.0) or np.any(t_right <= 0.0):
        raise ValueError("FCS sweep generates non-positive temperatures.")

    y = np.zeros_like(xvals, dtype=float)
    y_std = np.zeros_like(xvals, dtype=float)
    c1 = np.zeros_like(xvals, dtype=float)
    c2 = np.zeros_like(xvals, dtype=float)

    for i in range(xvals.size):
        cc = heat_current_cumulants_from_k_moments(
            omega_rad_s=om,
            t_mean_vs_omega=t1,
            t2_mean_vs_omega=t2,
            temp_left_k=float(t_left[i]),
            temp_right_k=float(t_right[i]),
        )
        uu = heat_current_uncertainty(cc, measurement_time_s=tau_s)
        c1[i] = float(cc.c1_j_per_s)
        c2[i] = float(cc.c2_j2_per_s)

        if y_mode in {"conductance", "conductance_per_area"}:
            dtemp = float(t_left[i] - t_right[i])
            if abs(dtemp) < 1e-12:
                y[i] = np.nan
                y_std[i] = np.nan
            else:
                y[i] = float(c1[i] / dtemp)
                y_std[i] = float(uu.std_current_j_per_s / abs(dtemp))
        else:
            y[i] = float(c1[i])
            y_std[i] = float(uu.std_current_j_per_s)

    if y_mode in {"heat_current_per_area", "conductance_per_area"}:
        if area_m2 is None or area_m2 <= 0.0:
            raise ValueError("FCS y-mode requests per-area quantity but area is unavailable.")
        y = y / float(area_m2)
        y_std = y_std / float(area_m2)

    if y_mode == "heat_current":
        y_label = "Heat Current (J/s)"
    elif y_mode == "heat_current_per_area":
        y_label = "Heat Current per Area (J/s/m^2)"
    elif y_mode == "conductance":
        y_label = "Thermal Conductance (W/K)"
    else:
        y_label = "Thermal Conductance per Area (W/m^2/K)"

    return {
        "x_mode": x_mode,
        "x_label": x_label,
        "y_mode": y_mode,
        "y_label": y_label,
        "x": xvals,
        "temp_left_k": t_left,
        "temp_right_k": t_right,
        "y": y,
        "y_std": y_std,
        "c1_j_per_s": c1,
        "c2_j2_per_s": c2,
        "measurement_time_s": float(tau_s),
        "omega_qe": np.asarray(omegas, dtype=float),
        "omega_rad_s_valid": om,
        "t_mean_valid": t1,
        "t2_mean_valid": t2,
        "t_mean": np.asarray(moments["t_mean"], dtype=float),
        "t2_mean": np.asarray(moments["t2_mean"], dtype=float),
        "eta_selected": np.asarray(moments["eta_selected"], dtype=float),
        "n_k_success": np.asarray(moments["n_k_success"], dtype=int),
        "n_k_total": np.asarray(moments["n_k_total"], dtype=int),
        "omega_failures": list(moments["omega_failures"]),
        "n_omega_converged": int(np.sum(valid)),
        "n_omega_total": int(len(omegas)),
        "summary": {
            "x_mode": x_mode,
            "y_mode": y_mode,
            "measurement_time_s": float(tau_s),
            "n_omega_converged": int(np.sum(valid)),
            "n_omega_total": int(len(omegas)),
            "complete_frequency_grid": complete_frequency_grid,
            "complete_kmesh": complete_kmesh,
            "complete_q_grid": complete_q_grid,
            "release_safe": release_safe,
        },
    }

def _default_template() -> dict[str, Any]:
    return {
        "run": {
            "name": "bulk_transport_run",
            "calculation": "transmission",
            "output_dir": "outputs/bulk_ifc_runs",
            "output_mode": "flat",
            "studies_root": "studies",
            "study": "bulk_study",
            "material": "material",
            "timestamped_run_dir": True,
            "write_input_snapshot": True,
            "manifest_jsonl": "manifest.jsonl",
            "write_plot": True,
            "write_plot_per_area": True,
            "write_data": True,
            "write_report": True,
            "release_preflight": True,
            "x_unit": "cm-1",
            "progress_omega": True,
            "progress_every": 1,
        },
        "ifc": {
            "path": "si444.fc",
            "left_path": "si444.fc",
            "center_path": "si444.fc",
            "right_path": "si444.fc",
            "reader": "qe",
            "enforce_asr": False,
            "dy_cutoff": None,
            "dz_cutoff": None,
        },
        "model": {
            "transport_direction": 1,
            "n_layers": 30,
            "principal_layer_size": 2,
            "auto_principal_layer_enlargement": True,
            "infer_fc01_from_negative_dx": False,
            "enforce_hermitian_fc00": False,
            "nyquist_split_half": False,
            "dtype": "complex128",
            "mass_mode": "ifc",
            "drop_nyquist_transverse": False,
            "n1_transport_unwrap": "auto",
            "onsite_pinning": 0.0,
            "thickness_angstrom": None,
            "thickness_direction": None,
            "lattice_vectors_angstrom": None,
        },
        "kmesh": {
            "dimension": 2,
            "mode": "auto",
            "nk": 18,
            "nk_low": 24,
            "low_cm1": 120.0,
        },
        "omega": {
            "min": 0.0,
            "max": None,
            "n_points": 160,
            "auto_max": True,
            "auto_sample_nk": 12,
            "safety_factor": 1.02,
            "fmax_thz": None,
            "fmax_cm1": None,
        },
        "solver": {
            "surface_gf_method": "generalized_eigen_svd",
            "eta_scheme": "adaptive_global",
            "eta_fixed": 1e-4,
            "eta_values": list(DEFAULT_ETA_VALUES),
            "eta_device": None,
            "min_success_fraction": 1.0,
            "max_channel_factor": 1.5,
            "nonnegative_tolerance": 1e-8,
            "collect_rejected": False,
            "max_eta_over_omega": None,
            "eta_ratio_cm1_min": None,
            "omega_scale_mode": "none",
            "parallel": {
                "enabled": False,
                "backend": "thread",
                "workers": None,
                "blas_threads": None,
            },
        },
        "dos": {
            "normalize_per_mode": False,
            "negative_tolerance": 1e-12,
        },
        "dispersion": {
            "kpar": [0.0, 0.0],
            "kx_min": 0.0,
            "kx_max": float(np.pi),
            "n_kx": 240,
            "negative_tolerance": 1e-8,
            "allow_unstable": False,
        },
        "thermal": {
            "transmission_path": "transmission.tsv",
            "transmission_report_path": None,
            "temperature_min_k": 0.0,
            "temperature_max_k": 400.0,
            "n_temperature_points": 161,
        },
        "fcs": {
            "x": "temperature",
            "y": "conductance_per_area",
            "temperature_mode": "fixed_delta",
            "temperature_min_k": 50.0,
            "temperature_max_k": 1000.0,
            "temperature_right_k": 300.0,
            "temperature_avg_k": 300.0,
            "delta_t_k": 10.0,
            "n_points": 120,
            "measurement_time_s": 1e-6,
        },
    }


def write_input_template(path: str | Path) -> Path:
    out = Path(path)
    _save_json(out, _default_template())
    return out


def run_ifc_bulk(config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path).resolve()
    cfg_dir = cfg_path.parent
    cfg = _load_json_config(cfg_path)
    run_cfg = dict(cfg.get("run", {}))
    calc_type = str(run_cfg.get("calculation", "transmission")).lower()
    if calc_type not in {"transmission", "dos", "dispersion", "thermal_conductance", "fcs"}:
        raise ValueError("run.calculation must be one of: transmission, dos, dispersion, thermal_conductance, fcs.")

    run_name = str(run_cfg.get("name", f"{calc_type}_{cfg_path.stem}"))
    run_name_safe = _sanitize_token(run_name)
    output_mode = str(run_cfg.get("output_mode", "flat")).lower()
    output_dir_flat = _resolve_path(cfg_dir, run_cfg.get("output_dir", "outputs/bulk_ifc_runs")).resolve()
    studies_root = _resolve_path(cfg_dir, run_cfg.get("studies_root", "studies")).resolve()
    study_name = _sanitize_token(str(run_cfg.get("study", "bulk_study")))
    material_name = _sanitize_token(str(run_cfg.get("material", "material")))
    timestamped_run_dir = bool(run_cfg.get("timestamped_run_dir", True))
    write_input_snapshot = bool(run_cfg.get("write_input_snapshot", True))
    manifest_jsonl_name = str(run_cfg.get("manifest_jsonl", "manifest.jsonl"))
    if output_mode == "flat":
        output_dir = output_dir_flat
        study_root = None
        run_dir_name = None
        manifest_path = None
    elif output_mode == "study":
        run_dir_name = f"{_utc_stamp()}_{run_name_safe}" if timestamped_run_dir else run_name_safe
        study_root = studies_root / study_name / material_name
        output_dir = study_root / "runs" / run_dir_name
        manifest_path = study_root / manifest_jsonl_name
        (study_root / "inputs" / "configs").mkdir(parents=True, exist_ok=True)
        (study_root / "inputs" / "ifc").mkdir(parents=True, exist_ok=True)
        (study_root / "analysis" / "figures").mkdir(parents=True, exist_ok=True)
        (study_root / "analysis" / "tables").mkdir(parents=True, exist_ok=True)
    else:
        raise ValueError("run.output_mode must be one of: flat, study.")
    write_plot = bool(run_cfg.get("write_plot", True))
    write_plot_per_area = bool(run_cfg.get("write_plot_per_area", True))
    write_data = bool(run_cfg.get("write_data", True))
    write_report = bool(run_cfg.get("write_report", True))
    x_unit = str(run_cfg.get("x_unit", "cm-1")).lower()
    if x_unit not in {"cm-1", "thz", "qe"}:
        raise ValueError("run.x_unit must be one of: cm-1, thz, qe.")

    if calc_type == "thermal_conductance":
        _harmonic_release_preflight(
            cfg,
            calculation=calc_type,
            kmesh=None,
            results=None,
        )
        t0 = time.perf_counter()
        started = _utc_now_iso()
        cfg_path_abs = cfg_path.resolve()
        workspace_root, git_head, git_is_dirty, package_version = _source_provenance()
        cfg_sha256 = _sha256_file(cfg_path_abs)

        results = _run_thermal_conductance(cfg, cfg_dir=cfg_dir)
        release_preflight = _harmonic_release_preflight(
            cfg,
            calculation=calc_type,
            kmesh=None,
            results=results,
        )
        temperatures_k = np.asarray(results["temperatures_k"], dtype=float)
        g_lattice = np.asarray(results["conductance_w_per_k"], dtype=float)
        g_area = results.get("conductance_per_area_w_m2_k", None)
        g_area_arr = None if g_area is None else np.asarray(g_area, dtype=float)

        output_dir.mkdir(parents=True, exist_ok=True)
        if write_input_snapshot and (output_dir / "input.json").resolve() != cfg_path:
            _save_json(output_dir / "input.json", cfg)

        outputs: dict[str, str] = {}
        data_default = "thermal_conductance.tsv" if output_mode == "study" else f"{run_name_safe}_thermal_conductance.tsv"
        data_path = output_dir / run_cfg.get("data_filename", data_default)
        if write_data:
            _save_thermal_conductance_data(
                data_path,
                temperatures_k=temperatures_k,
                conductance_w_per_k=g_lattice,
                conductance_per_area_w_m2_k=g_area_arr,
                metadata={"summary": dict(results.get("summary", {}))},
            )
            outputs["data"] = str(data_path)

        if write_plot:
            plot_default = "thermal_conductance.png" if output_mode == "study" else f"{run_name_safe}_thermal_conductance.png"
            plot_path = output_dir / run_cfg.get("plot_filename", plot_default)
            _plot_thermal_conductance(
                plot_path,
                temperatures_k=temperatures_k,
                conductance=g_lattice,
                ylabel="Thermal Conductance (W/K)",
                title=f"Thermal Conductance ({run_name})",
            )
            outputs["plot"] = str(plot_path)
            if g_area_arr is not None:
                plot_area_path = output_dir / run_cfg.get(
                    "plot_area_filename",
                    ("thermal_conductance_per_area.png" if output_mode == "study" else f"{run_name_safe}_thermal_conductance_per_area.png"),
                )
                _plot_thermal_conductance(
                    plot_area_path,
                    temperatures_k=temperatures_k,
                    conductance=g_area_arr,
                    ylabel=r"Thermal Conductance per Area (W/m$^2$/K)",
                    title=f"Thermal Conductance per Area ({run_name})",
                )
                outputs["plot_per_area"] = str(plot_area_path)

        runtime = time.perf_counter() - t0
        finished = _utc_now_iso()
        report = {
            "run": {
                "name": run_name,
                "calculation": calc_type,
                "output_mode": output_mode,
                "input_config": str(cfg_path_abs),
                "started_utc": started,
                "finished_utc": finished,
                "runtime_seconds": float(runtime),
                "run_dir": str(output_dir.resolve()),
            },
            "thermal": dict(results.get("summary", {})),
            "outputs": outputs,
            "provenance": {
                "config_sha256": cfg_sha256,
                "release_preflight": release_preflight,
                "git_head": git_head,
                "git_dirty": git_is_dirty,
                "package_version": package_version,
                "hostname": socket.gethostname(),
                "workspace": None if workspace_root is None else str(workspace_root),
            },
        }
        if output_mode == "study":
            report["study"] = {
                "root": str(study_root.resolve()) if study_root is not None else None,
                "study": study_name,
                "material": material_name,
                "run_dir_name": run_dir_name,
                "manifest_jsonl": (str(manifest_path.resolve()) if manifest_path is not None else None),
            }
        if write_report:
            report_default = "thermal_conductance_report.json" if output_mode == "study" else f"{run_name_safe}_thermal_conductance_report.json"
            report_path = output_dir / run_cfg.get("report_filename", report_default)
            outputs["report"] = str(report_path)
            _save_json(report_path, report)
        if output_mode == "study" and manifest_path is not None:
            _append_manifest_jsonl(
                manifest_path,
                {
                    "created_utc": finished,
                    "run_name": run_name,
                    "calculation": calc_type,
                    "run_dir": str(output_dir.resolve()),
                    "config_path": str(cfg_path_abs),
                    "config_sha256": cfg_sha256,
                    "release_preflight": release_preflight,
                    "git_head": git_head,
                    "git_dirty": git_is_dirty,
                },
            )
        return report

    ifc_cfg = dict(cfg.get("ifc", {}))
    ifc_path_raw = ifc_cfg.get("path", "si444.fc")
    ifc_path = _resolve_path(cfg_dir, ifc_path_raw)
    left_path = _resolve_path(cfg_dir, ifc_cfg.get("left_path", ifc_path_raw))
    center_path = _resolve_path(cfg_dir, ifc_cfg.get("center_path", ifc_path_raw))
    right_path = _resolve_path(cfg_dir, ifc_cfg.get("right_path", ifc_path_raw))
    if left_path != center_path or right_path != center_path:
        raise NotImplementedError(
            "Different left/center/right IFC files are not implemented in this bulk runner yet. "
            "Set left_path=center_path=right_path or use ifc.path for identical leads/device."
        )
    ifc_path = center_path
    reader = str(ifc_cfg.get("reader", "qe")).strip().lower()
    enforce_asr = bool(ifc_cfg.get("enforce_asr", False))
    dy_cutoff = ifc_cfg.get("dy_cutoff", None)
    dz_cutoff = ifc_cfg.get("dz_cutoff", None)
    if dy_cutoff is not None:
        dy_cutoff = int(dy_cutoff)
    if dz_cutoff is not None:
        dz_cutoff = int(dz_cutoff)

    t0 = time.perf_counter()
    started = _utc_now_iso()
    ifc_path = ifc_path.resolve()
    cfg_path_abs = cfg_path.resolve()
    workspace_root, git_head, git_is_dirty, package_version = _source_provenance()
    cfg_sha256 = _sha256_file(cfg_path_abs)
    ifc_sha256 = _sha256_file(ifc_path)

    geometry_keys = ("unitcell_poscar", "supercell_poscar", "poscar_path")
    descriptor_requested = any(ifc_cfg.get(key) is not None for key in (*geometry_keys, "supercell"))
    if descriptor_requested and reader != "phonopy":
        raise ValueError("Explicit POSCAR geometry and supercell repeats require ifc.reader='phonopy'.")
    source: Any = ifc_path
    input_files = {"ifc": {"path": str(ifc_path), "sha256": ifc_sha256}}
    if descriptor_requested:
        source = {"force_constants_path": ifc_path}
        for key in geometry_keys:
            if ifc_cfg.get(key) is not None:
                geometry_path = _resolve_path(cfg_dir, ifc_cfg[key]).resolve()
                source[key] = geometry_path
                input_files[key] = {"path": str(geometry_path), "sha256": _sha256_file(geometry_path)}
        if ifc_cfg.get("supercell") is not None:
            source["supercell"] = ifc_cfg["supercell"]
    ifc_raw = read_ifc(source, reader=reader)
    release_requested = bool(run_cfg.get("release_preflight", False))
    raw_ifc_audit = audit_ifc_data(ifc_raw)
    n_terms_raw = len(ifc_raw.terms)
    asr_residual_max = None
    if enforce_asr:
        ifc_work, asr_residual_max = enforce_translational_asr_on_self_term(ifc_raw)
    else:
        ifc_work = ifc_raw
    mcfg = dict(cfg.get("model", {}))
    transport_direction = int(mcfg.get("transport_direction", 1))
    thickness_angstrom_raw = mcfg.get("thickness_angstrom", None)
    thickness_angstrom = None if thickness_angstrom_raw is None else float(thickness_angstrom_raw)
    thickness_direction_raw = mcfg.get("thickness_direction", None)
    thickness_direction = None if thickness_direction_raw is None else int(thickness_direction_raw)
    lv_override_raw = mcfg.get("lattice_vectors_angstrom", None)
    lattice_vectors_override_angstrom = None
    if lv_override_raw is not None:
        lattice_vectors_override_angstrom = np.asarray(lv_override_raw, dtype=float)
        if lattice_vectors_override_angstrom.shape != (3, 3):
            raise ValueError("model.lattice_vectors_angstrom must be a 3x3 array when provided.")

    ifc_oriented = _reorient_ifc_for_transport_direction(ifc_work, direction=transport_direction)
    ifc_filtered, n_terms_removed = _apply_transverse_cutoff(ifc_oriented, dy_cutoff=dy_cutoff, dz_cutoff=dz_cutoff)
    n1_unwrap_mode = mcfg.get("n1_transport_unwrap", "auto")
    ifc_model, n1_unwrap_info = _unwrap_transport_n1_minimum_image(ifc_filtered, mode=n1_unwrap_mode)
    resolved_images = has_phonopy_images(ifc_model.metadata)
    enforce_hermitian = bool(mcfg.get("enforce_hermitian_fc00", not release_requested))
    hermitian_info = None
    if resolved_images and enforce_hermitian:
        if release_requested:
            raise ValueError("model.enforce_hermitian_fc00 must be false in a release run")
        # Audit the same paired operator used for grouping and frequency bounds.
        # The source audit above always describes the unmodified input.
        ifc_model, hermitian_info = phonopy_hermitian_part(ifc_model)
    final_ifc_audit = audit_ifc_data(ifc_model)
    ifc_audit = ifc_audit_payload(
        raw=raw_ifc_audit,
        final=final_ifc_audit,
        release_preflight=release_requested,
    )
    ifc_audit["source"] = _source_geometry_contract(ifc_raw)
    if release_requested and not final_ifc_audit.passed:
        failure_detail = "; ".join(final_ifc_audit.errors)
        if not failure_detail:
            failure_detail = "one or more mandatory IFC checks failed"
        raise ValueError(
            "Harmonic IFC release preflight failed: final IFC audit did not "
            f"pass: {failure_detail}"
        )

    n_layers = int(mcfg.get("n_layers", 30))
    build_cfg = BuildConfig(
        onsite_pinning=float(mcfg.get("onsite_pinning", 0.0)),
        principal_layer_size=(None if mcfg.get("principal_layer_size", None) is None else int(mcfg["principal_layer_size"])),
        auto_principal_layer_enlargement=bool(mcfg.get("auto_principal_layer_enlargement", True)),
        infer_fc01_from_negative_dx=bool(mcfg.get("infer_fc01_from_negative_dx", not release_requested)),
        enforce_hermitian_fc00=enforce_hermitian,
        nyquist_split_half=bool(mcfg.get("nyquist_split_half", False)),
        dtype=str(mcfg.get("dtype", "complex128")),
    )
    # The Phonopy convention was applied once, before the final IFC audit.
    grouping_cfg = replace(build_cfg, enforce_hermitian_fc00=False) if resolved_images else build_cfg
    params = build_material_kspace_params(ifc=ifc_model, config=grouping_cfg)
    params, mass_mode = _apply_mass_mode(params, mcfg.get("mass_mode", "ifc"))
    drop_nyquist = bool(mcfg.get("drop_nyquist_transverse", False))
    if release_requested:
        nyquist_info = {
            "enabled": False,
            "reason": "release_exact_audited_operator",
            "n_dropped_fc00": 0,
            "n_dropped_fc01": 0,
            "n_dropped_fc10": 0,
        }
        pm_sym_info = {
            "enabled": False,
            "reason": "release_exact_audited_operator",
        }
    else:
        params, nyquist_info, pm_sym_info = _apply_transverse_stability_controls(
            params,
            ifc_metadata=dict(ifc_model.metadata),
            drop_nyquist=drop_nyquist,
        )

    lead_left, lead_right, device_to_lead_left, device_to_lead_right = _build_interface_contacts(params)
    device = material_kspace_device(n_layers=n_layers, params=params)
    operator_audit = _audit_material_kspace_operator(
        ifc_model,
        params,
        device,
    )

    kmesh_info = _prepare_kmesh(cfg)
    _harmonic_release_preflight(
        cfg,
        calculation=calc_type,
        kmesh=kmesh_info,
        results=None,
        ifc_audit=ifc_audit,
        operator_audit=operator_audit,
    )
    results: dict[str, Any]
    omega_info: dict[str, Any] | None = None
    omegas: np.ndarray | None = None

    if calc_type in {"transmission", "dos", "fcs"}:
        omegas, omega_info = _build_omega_grid(cfg, ifc_model)
        if calc_type == "transmission":
            results = _run_transmission(
                cfg,
                device=device,
                lead_left=lead_left,
                lead_right=lead_right,
                device_to_lead_left=device_to_lead_left,
                device_to_lead_right=device_to_lead_right,
                omegas=omegas,
                kmesh=kmesh_info,
            )
        elif calc_type == "fcs":
            lv_m = _resolve_lattice_vectors_for_area(
                ifc_lattice_vectors=(
                    None if ifc_raw.lattice_vectors is None else np.asarray(ifc_raw.lattice_vectors, dtype=float)
                ),
                ifc_metadata=dict(ifc_raw.metadata),
                lattice_vectors_override_angstrom=lattice_vectors_override_angstrom,
            )
            area_m2: float | None = None
            if lv_m is not None:
                thickness_m = None if thickness_angstrom is None else float(thickness_angstrom) * ANGSTROM_M
                area_m2 = _compute_effective_area_m2(
                    lv_m,
                    transport_direction=int(transport_direction),
                    thickness_m=thickness_m,
                    thickness_direction=thickness_direction,
                )
            results = _run_fcs(
                cfg,
                omegas=omegas,
                kmesh=kmesh_info,
                device=device,
                lead_left=lead_left,
                lead_right=lead_right,
                device_to_lead_left=device_to_lead_left,
                device_to_lead_right=device_to_lead_right,
                area_m2=area_m2,
            )
        else:
            results = _run_dos(cfg, lead=lead_right, omegas=omegas, kmesh=kmesh_info)
    else:
        results = _run_dispersion(cfg, lead=lead_right)

    release_preflight = _harmonic_release_preflight(
        cfg,
        calculation=calc_type,
        kmesh=kmesh_info,
        results=results,
        ifc_audit=ifc_audit,
        operator_audit=operator_audit,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if write_input_snapshot and (output_dir / "input.json").resolve() != cfg_path:
        _save_json(output_dir / "input.json", cfg)
    outputs: dict[str, str] = {}
    is_study_mode = output_mode == "study"

    if calc_type in {"transmission", "dos"} and omegas is not None:
        values = np.asarray(results["values"], dtype=float)
        transmission_per_m2: np.ndarray | None = None
        data_meta: dict[str, Any] | None = None
        if calc_type == "transmission":
            data_meta = {
                "transport_direction": int(transport_direction),
                "thickness_angstrom": thickness_angstrom,
                "thickness_direction": thickness_direction,
                "lattice_vectors_override_angstrom": None
                if lattice_vectors_override_angstrom is None
                else np.asarray(lattice_vectors_override_angstrom, dtype=float).tolist(),
                "atom_symbols": None if ifc_raw.atom_symbols is None else list(ifc_raw.atom_symbols),
                "lattice_vectors_raw": None
                if ifc_raw.lattice_vectors is None
                else np.asarray(ifc_raw.lattice_vectors, dtype=float).tolist(),
                "source_format": str(ifc_raw.metadata.get("source_format", "")),
            }
            lv_m = _resolve_lattice_vectors_for_area(
                ifc_lattice_vectors=(
                    None if ifc_raw.lattice_vectors is None else np.asarray(ifc_raw.lattice_vectors, dtype=float)
                ),
                ifc_metadata=dict(ifc_raw.metadata),
                lattice_vectors_override_angstrom=lattice_vectors_override_angstrom,
            )
            if lv_m is not None:
                try:
                    thickness_m = None if thickness_angstrom is None else float(thickness_angstrom) * ANGSTROM_M
                    area_m2 = _compute_effective_area_m2(
                        lv_m,
                        transport_direction=int(transport_direction),
                        thickness_m=thickness_m,
                        thickness_direction=thickness_direction,
                    )
                    data_meta["transverse_area_m2"] = float(area_m2)
                    if area_m2 > 0.0:
                        transmission_per_m2 = np.asarray(values, dtype=float) / float(area_m2)
                except Exception as exc:
                    data_meta["transverse_area_error"] = str(exc)
        data_default = f"{calc_type}.tsv" if is_study_mode else f"{run_name_safe}_{calc_type}.tsv"
        data_path = output_dir / run_cfg.get("data_filename", data_default)
        if write_data:
            val_name = "transmission" if calc_type == "transmission" else "surface_dos"
            extra_cols: dict[str, np.ndarray] | None = (
                {"transmission_per_m2": transmission_per_m2}
                if (calc_type == "transmission" and transmission_per_m2 is not None)
                else None
            )
            _save_spectrum_data(
                data_path,
                omegas=omegas,
                values=values,
                value_name=val_name,
                extra_columns=extra_cols,
                metadata=data_meta,
            )
            outputs["data"] = str(data_path)
        if write_plot:
            plot_default = f"{calc_type}.png" if is_study_mode else f"{run_name_safe}_{calc_type}.png"
            plot_path = output_dir / run_cfg.get("plot_filename", plot_default)
            if x_unit == "thz":
                x = np.asarray(qe_omega_to_thz(omegas), dtype=float)
                xlabel = "Frequency (THz)"
            elif x_unit == "qe":
                x = np.asarray(omegas, dtype=float)
                xlabel = "Frequency (QE internal omega unit)"
            else:
                x = np.asarray(qe_omega_to_cm1(omegas), dtype=float)
                xlabel = r"Frequency (cm$^{-1}$)"
            ylabel = r"$T(\omega)$" if calc_type == "transmission" else "Surface DOS"
            _plot_spectrum(plot_path, x=x, y=values, xlabel=xlabel, ylabel=ylabel, title=f"{calc_type.capitalize()} ({run_name})")
            outputs["plot"] = str(plot_path)
            if calc_type == "transmission" and write_plot_per_area and transmission_per_m2 is not None:
                plot_area_default = "transmission_per_area.png" if is_study_mode else f"{run_name_safe}_transmission_per_area.png"
                plot_area_path = output_dir / run_cfg.get("plot_per_area_filename", plot_area_default)
                _plot_spectrum(
                    plot_area_path,
                    x=x,
                    y=transmission_per_m2,
                    xlabel=xlabel,
                    ylabel=r"$T(\omega)$/Area (m$^{-2}$)",
                    title=f"Transmission per Area ({run_name})",
                )
                outputs["plot_per_area"] = str(plot_area_path)

        eta_default = f"{calc_type}_eta_diag.json" if is_study_mode else f"{run_name_safe}_{calc_type}_eta_diag.json"
        eta_diag_path = output_dir / run_cfg.get("eta_diag_filename", eta_default)
        _save_json(
            eta_diag_path,
            {
                "eta_records": results.get("eta_records", []),
                "omega_failures": results.get("omega_failures", []),
                "n_rejected_total": results.get("n_rejected_total", 0),
                "summary": results.get("summary", {}),
            },
        )
        outputs["eta_diagnostics"] = str(eta_diag_path)
    elif calc_type == "fcs" and omegas is not None:
        xvals = np.asarray(results["x"], dtype=float)
        t_left = np.asarray(results["temp_left_k"], dtype=float)
        t_right = np.asarray(results["temp_right_k"], dtype=float)
        y = np.asarray(results["y"], dtype=float)
        y_std = np.asarray(results["y_std"], dtype=float)
        c1 = np.asarray(results["c1_j_per_s"], dtype=float)
        c2 = np.asarray(results["c2_j2_per_s"], dtype=float)

        data_default = "fcs.tsv" if is_study_mode else f"{run_name_safe}_fcs.tsv"
        data_path = output_dir / run_cfg.get("data_filename", data_default)
        if write_data:
            with data_path.open("w", encoding="utf-8") as fh:
                fh.write(
                    "# x\ttemp_left_K\ttemp_right_K\ty\ty_std\ty_minus_std\ty_plus_std\tc1_J_per_s\tc2_J2_per_s\n"
                )
                for xx, tl, tr, yy, ss, cc1, cc2 in zip(xvals, t_left, t_right, y, y_std, c1, c2):
                    fh.write(
                        f"{xx:.10e}\t{tl:.10e}\t{tr:.10e}\t{yy:.10e}\t{ss:.10e}\t"
                        f"{(yy-ss):.10e}\t{(yy+ss):.10e}\t{cc1:.10e}\t{cc2:.10e}\n"
                    )
            outputs["data"] = str(data_path)

        if write_plot:
            plot_default = "fcs.png" if is_study_mode else f"{run_name_safe}_fcs.png"
            plot_path = output_dir / run_cfg.get("plot_filename", plot_default)
            _plot_curve_with_band(
                plot_path,
                x=xvals,
                y=y,
                y_std=y_std,
                xlabel=str(results.get("x_label", "x")),
                ylabel=str(results.get("y_label", "y")),
                title=f"FCS ({run_name})",
            )
            outputs["plot"] = str(plot_path)

        moments_default = "fcs_moments.npz" if is_study_mode else f"{run_name_safe}_fcs_moments.npz"
        moments_path = output_dir / run_cfg.get("moments_filename", moments_default)
        np.savez(
            moments_path,
            omega_qe=np.asarray(results.get("omega_qe", []), dtype=float),
            t_mean=np.asarray(results.get("t_mean", []), dtype=float),
            t2_mean=np.asarray(results.get("t2_mean", []), dtype=float),
            eta_selected=np.asarray(results.get("eta_selected", []), dtype=float),
            n_k_success=np.asarray(results.get("n_k_success", []), dtype=int),
            n_k_total=np.asarray(results.get("n_k_total", []), dtype=int),
        )
        outputs["moments"] = str(moments_path)

        diag_default = "fcs_diag.json" if is_study_mode else f"{run_name_safe}_fcs_diag.json"
        diag_path = output_dir / run_cfg.get("diag_filename", diag_default)
        _save_json(
            diag_path,
            {
                "x_mode": results.get("x_mode"),
                "y_mode": results.get("y_mode"),
                "measurement_time_s": results.get("measurement_time_s"),
                "n_omega_converged": results.get("n_omega_converged"),
                "n_omega_total": results.get("n_omega_total"),
                "summary": results.get("summary", {}),
                "omega_failures": results.get("omega_failures", []),
            },
        )
        outputs["diagnostics"] = str(diag_path)
    else:
        kx = np.asarray(results["kx"], dtype=float)
        bands_qe = np.asarray(results["bands_qe"], dtype=float)
        bands_cm1 = np.asarray(results["bands_cm1"], dtype=float)
        data_default = f"{calc_type}.tsv" if is_study_mode else f"{run_name_safe}_{calc_type}.tsv"
        data_path = output_dir / run_cfg.get("data_filename", data_default)
        if write_data:
            _save_dispersion_data(data_path, kx=kx, bands_qe=bands_qe, bands_cm1=bands_cm1)
            outputs["data"] = str(data_path)
        if write_plot:
            plot_default = f"{calc_type}.png" if is_study_mode else f"{run_name_safe}_{calc_type}.png"
            plot_path = output_dir / run_cfg.get("plot_filename", plot_default)
            _plot_dispersion(plot_path, kx=kx, bands_cm1=bands_cm1, title=f"Dispersion ({run_name})")
            outputs["plot"] = str(plot_path)

    runtime = time.perf_counter() - t0
    finished = _utc_now_iso()

    report = {
        "run": {
            "name": run_name,
            "calculation": calc_type,
            "output_mode": output_mode,
            "input_config": str(cfg_path_abs),
            "started_utc": started,
            "finished_utc": finished,
            "runtime_seconds": float(runtime),
            "run_dir": str(output_dir.resolve()),
        },
        "ifc": {
            "path": str(ifc_path),
            "sha256": ifc_sha256,
            "input_files": input_files,
            "reader": reader,
            "enforce_asr": enforce_asr,
            "asr_residual_max": asr_residual_max,
            "n_terms_raw": int(n_terms_raw),
            "n_terms_after_filter": int(len(ifc_filtered.terms)),
            "n_terms_after_n1_unwrap": int(len(ifc_model.terms)),
            "n_terms_removed_by_cutoff": int(n_terms_removed),
            "dy_cutoff": dy_cutoff,
            "dz_cutoff": dz_cutoff,
            "n_atoms": int(len(ifc_model.masses)),
            "dof_per_atom": int(ifc_model.dof_per_atom),
            "atom_symbols": None if ifc_model.atom_symbols is None else list(ifc_model.atom_symbols),
            "lattice_vectors": None if ifc_model.lattice_vectors is None else np.asarray(ifc_model.lattice_vectors).tolist(),
            "metadata": dict(ifc_model.metadata),
            "audit": ifc_audit,
            "operator_audit": operator_audit,
            "phonopy_hermitian_correction": hermitian_info,
            "correction": {
                "name": "translational_asr_on_self_term",
                "requested": bool(enforce_asr),
                "applied": bool(enforce_asr),
                "maximum_residual_before_correction": asr_residual_max,
                "raw_audit_passed": bool(raw_ifc_audit.passed),
                "final_audit_passed": bool(final_ifc_audit.passed),
            },
        },
        "model": {
            "transport_direction": int(transport_direction),
            "n_layers": int(n_layers),
            "principal_layer_size": build_cfg.principal_layer_size,
            "auto_principal_layer_enlargement": bool(build_cfg.auto_principal_layer_enlargement),
            "infer_fc01_from_negative_dx": bool(build_cfg.infer_fc01_from_negative_dx),
            "enforce_hermitian_fc00": bool(build_cfg.enforce_hermitian_fc00),
            "nyquist_split_half": bool(build_cfg.nyquist_split_half),
            "skipped_signed_grid_controls": [
                key for key in ("infer_fc01_from_negative_dx", "nyquist_split_half")
                if resolved_images and getattr(build_cfg, key)
            ],
            "mass_mode": mass_mode,
            "drop_nyquist_transverse": bool(drop_nyquist),
            "n1_transport_unwrap": n1_unwrap_mode,
            "n1_transport_unwrap_info": n1_unwrap_info,
            "nyquist_filter": nyquist_info,
            "enforce_transverse_pm_symmetry": bool(pm_sym_info["enabled"]),
            "pm_symmetry": pm_sym_info,
            "onsite_pinning": float(build_cfg.onsite_pinning),
            "thickness_angstrom": thickness_angstrom,
            "thickness_direction": thickness_direction,
            "lattice_vectors_angstrom": None
            if lattice_vectors_override_angstrom is None
            else np.asarray(lattice_vectors_override_angstrom, dtype=float).tolist(),
            "ndof": int(params.ndof),
            "n_atoms_per_principal_layer": int(params.n_atoms),
        },
        "kmesh": {
            "dimension": int(kmesh_info["dim"]),
            "mode": str(kmesh_info["mode"]),
            "mode_low": str(kmesh_info["mode_low"]),
            "mode_high": str(kmesh_info["mode_high"]),
            "low_cm1": float(kmesh_info["low_cm1"]),
            "high": {k: v for k, v in kmesh_info["high"].items() if k != "kpoints"},
            "low": {k: v for k, v in kmesh_info["low"].items() if k != "kpoints"},
        },
        "omega": omega_info,
        "solver_summary": results.get("summary", {}),
        "provenance": {
            "config_sha256": cfg_sha256,
            "release_preflight": release_preflight,
            "workspace": None if workspace_root is None else str(workspace_root),
            "git_head": git_head,
            "git_dirty": git_is_dirty,
            "package_version": package_version,
            "hostname": socket.gethostname(),
        },
        "outputs": outputs,
    }
    if output_mode == "study":
        report["study"] = {
            "root": str(study_root.resolve()) if study_root is not None else None,
            "study": study_name,
            "material": material_name,
            "run_dir_name": run_dir_name,
            "manifest_jsonl": str(manifest_path.resolve()) if manifest_path is not None else None,
        }

    if write_report:
        report_default = f"{calc_type}_report.json" if is_study_mode else f"{run_name_safe}_{calc_type}_report.json"
        report_path = output_dir / run_cfg.get("report_filename", report_default)
        report["outputs"]["report"] = str(report_path)
        _save_json(report_path, report)
    if output_mode == "study" and manifest_path is not None:
        manifest_row = {
            "timestamp_utc": finished,
            "run_name": run_name,
            "calculation": calc_type,
            "run_dir": str(output_dir.resolve()),
            "report": report["outputs"].get("report", None),
            "ifc_path": str(ifc_path),
            "ifc_sha256": ifc_sha256,
            "release_preflight": release_preflight,
            "git_head": git_head,
            "git_dirty": git_is_dirty,
        }
        _append_manifest_jsonl(manifest_path, manifest_row)
    return report
