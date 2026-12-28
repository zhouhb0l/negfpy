"""Bounded IFC analysis, provenance, numerical qualification and exports."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .adapter import describe_mode, load_model, sha256, source_identity
from .config import parse_json, validate_config
from .reference import verify_reference
from .thermal import conductance_weight, trapezoid_node_weights


def builtin(value):
    if isinstance(value, dict):
        return {str(k): builtin(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return builtin(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, complex):
        return {"real": builtin(value.real), "imag": builtin(value.imag)}
    return value


def write_json(path, value):
    path.write_text(json.dumps(builtin(value), indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(builtin(row.get(key)))
                                   if isinstance(row.get(key), (list, dict, tuple))
                                   else builtin(row.get(key))) for key in columns})


def analysis_identity():
    # Only hash runtime code, never the rest of site-packages in an installation.
    package = Path(__file__).resolve().parent
    return {"mode_analysis/" + p.name: sha256(p) for p in sorted(package.glob("*.py"))}


def _input_files_match(model, config_path, digest):
    inputs = model.provenance["inputs"]
    paths = model.input_paths or {}
    try:
        return (sha256(config_path) == digest and bool(inputs) and paths.keys() == inputs.keys()
                and all(sha256(path) == inputs[key]["sha256"] for key, path in paths.items()))
    except OSError:
        return False


def _grid(model, settings):
    from negfpy.workflows.ifc_bulk import _periodic_kmesh_has_duplicates

    frequencies = np.asarray(model.frequencies, float)
    if (frequencies.ndim != 1 or len(frequencies) > settings["max_frequency_nodes"]
            or not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0)
            or np.any(np.diff(frequencies) <= 0)):
        raise ValueError("Frequency grid must be bounded, finite, nonnegative and strictly increasing.")
    positive = frequencies[frequencies > 0]
    if len(positive) < 2:
        raise ValueError("At least two positive frequency nodes are required.")
    for section in ("low", "high"):
        qpoints = model.kmesh[section]["kpoints"]
        if (not 1 <= len(qpoints) <= settings["max_q_points"]
                or not np.isfinite(np.asarray(qpoints, float)).all()
                or _periodic_kmesh_has_duplicates(qpoints)):
            raise ValueError("Each transverse mesh needs distinct, finite q points within the limit.")
    return positive


def _check_point(result, ref, original_ref, settings):
    """Compare both incidence directions with the independent contact solve."""
    diagnostics = result["diagnostics"]
    reference = diagnostics.get("caroli_reference")
    if not diagnostics.get("caroli_reference_available") or not reference:
        raise ValueError("The independent Caroli reference is unavailable.")
    if not np.isfinite([ref, original_ref]).all():
        raise ValueError("Nonfinite harmonic transmission reference.")
    flux_error, comparison = 0., 0.
    passive = 0. <= reference["passivity_relative_violation"] <= 1e-7
    for side, direction, key in (("left", "left_to_right", "lr"), ("right", "right_to_left", "rl")):
        tau = result["tau_" + side]
        reflected = result["reflection_" + side].sum(axis=0)
        total = result["total_" + key]
        trace = reference["total_" + direction]
        imag = reference["trace_imaginary_" + direction]
        if not (np.isfinite([total, trace, imag]).all() and np.isfinite(tau + reflected).all()):
            raise ValueError("Nonfinite scattering or Caroli trace.")
        passive &= abs(imag) <= 1e-8 * max(1., abs(trace))
        flux_error = max(flux_error, float(np.max(np.abs(tau + reflected - 1.), initial=0.)))
        comparison = max(comparison, abs(total - trace) / max(1., abs(trace), abs(total)))
    # Retain the original check against the selected public harmonic function.
    total_l = result["total_lr"]
    comparison = max(comparison, abs(total_l - ref) / max(1., abs(ref), abs(total_l)))
    passed = (passive and comparison <= settings["caroli_tolerance"]
              and flux_error <= settings["flux_tolerance"])
    return {"physical_checks_passed": bool(passed), "physical_total_left": total_l,
            "physical_total_right": result["total_rl"], "caroli_diagnostic_eta": ref,
            "caroli_original_eta": original_ref, "relative_caroli_difference": comparison,
            "flux_balance_error": flux_error}


def _point_records(base, result, model, blocks, qualified, weight, temperature):
    """Finish a whole point before committing any rows to the saved result."""
    modes, pairs = [], []
    prefix = f"point_{base['point_id']}_"
    arrays = {prefix + key: result[key] for key in ("t_lr", "t_rl", "r_ll", "r_rr")}
    for side in ("left", "right"):
        transmission = result["tau_" + side]
        reflection = result["reflection_" + side].sum(axis=0)
        for role in ("incoming", "outgoing"):
            records = result[f"{side}_{role}"]
            arrays[f"{prefix}{side}_{role}_vectors"] = (
                np.column_stack([r["vector"] for r in records]) if records
                else np.empty((len(blocks[side][0]), 0), dtype=complex))
            for mi, record in enumerate(records):
                description = describe_mode(record, model, tuple(base["q_phase_rad"]),
                                            blocks[side], base["omega_internal"])
                tau = float(transmission[mi]) if role == "incoming" else None
                modes.append(base | description | {
                    "mode_id": mi, "side": side, "role": role, "qualified": qualified,
                    "transmission": tau,
                    "reflection": float(reflection[mi]) if role == "incoming" else None,
                    "conductance_sample_W_per_K": weight * tau if tau is not None and qualified else None,
                    "temperature_k": temperature,
                    "integration_scope": "positive sampled frequency window only"})
    for direction, key in (("left_to_right", "probability_lr"), ("right_to_left", "probability_rl"),
                           ("left_reflection", "reflection_left"), ("right_reflection", "reflection_right")):
        for (outgoing, incoming), value in np.ndenumerate(result[key]):
            pairs.append(base | {"direction": direction, "incoming_mode_id": incoming,
                                 "outgoing_mode_id": outgoing, "probability": float(value),
                                 "qualified": qualified})
    return modes, pairs, arrays


def run(cfg: dict, *, config_path: Path, harmonic_root: Path, output: Path,
        saved_archive_override: Path | None = None) -> dict:
    started = time.perf_counter()
    snapshot = config_path.read_bytes()
    if json.dumps(parse_json(snapshot), sort_keys=True) != json.dumps(cfg, sort_keys=True):
        raise ValueError("Evaluated settings must match the supplied analysis JSON.")
    validate_config(cfg)
    if output.exists() or output.is_symlink():
        raise ValueError("Use a fresh output directory.")
    if saved_archive_override is not None and "saved_image_ifc2" not in cfg:
        raise ValueError("--saved-ifc2 requires a saved-image input with an explicit hash.")
    initial_source = verify_reference(harmonic_root)
    from negfpy.core.types import LeadBlocks
    from negfpy.core.negf import transmission
    from negfpy.modeling import qe_omega_to_cm1, qe_omega_to_rad_s
    from .scattering import analyze_point

    analysis_sources = analysis_identity()
    analysis_input_hash = hashlib.sha256(snapshot).hexdigest()
    settings = cfg["analysis"]
    eta = settings["caroli_eta"]
    temperature = settings["temperature_k"]
    if "saved_image_ifc2" in cfg:
        from .image_adapter import load_image_model
        archive_spec = cfg["saved_image_ifc2"]
        archive = (saved_archive_override or (config_path.parent / archive_spec["path"])).resolve()
        model = load_image_model(harmonic_root, archive, cfg,
                                 expected_sha256=archive_spec["sha256"])
    else:
        model = load_model(harmonic_root, cfg["harmonic_input"])
    if initial_source != model.provenance["harmonic_source"]:
        raise ValueError("Harmonic implementation changed during model construction.")
    source_audits_passed = (model.audits["raw_ifc_passed"] and model.audits["mapped_ifc_passed"]
                            and bool(model.audits["operator"]["passed"]))
    positive = _grid(model, settings)
    physical = np.asarray(qe_omega_to_rad_s(positive), float)
    quad = trapezoid_node_weights(physical)
    thermal = conductance_weight(physical, temperature)
    # No missing zero node is silently supplied to the modal integration.
    by_frequency = []
    points, modes, pairs, arrays = [], [], [], {}
    original_eta = float(model.original_config["solver"]["eta_fixed"])
    surface_method = str(model.original_config["solver"]["surface_gf_method"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "input.json").write_bytes(snapshot)
    totals = {"modal_left": "physical_total_left", "modal_right": "physical_total_right",
              "caroli_diagnostic_eta": "caroli_diagnostic_eta", "caroli_original_eta": "caroli_original_eta"}
    qids = {}
    for fi, omega in enumerate(positive):
        cm1 = float(qe_omega_to_cm1(omega))
        section = "low" if cm1 < float(model.kmesh["low_cm1"]) else "high"
        qpoints = [tuple(q) for q in model.kmesh[section]["kpoints"]]
        aggregate = {"frequency_index": fi, "omega_internal": omega, "frequency_cm1": cm1,
                     "modal_left": 0., "modal_right": 0., "caroli_diagnostic_eta": 0.,
                     "caroli_original_eta": 0., "qualified": True,
                     "out_of_plane_weighted": 0., "longitudinal_weighted": 0.,
                     "longitudinal_unassigned": 0.}
        for q in qpoints:
            qid = qids.setdefault(q, len(qids))
            pid = len(points)
            kpar = q or None
            base = {"point_id": pid, "frequency_index": fi, "q_id": qid,
                    "q_phase_rad": list(q), "q_weight": 1 / len(qpoints),
                    "omega_internal": omega, "frequency_cm1": cm1}
            point = base | {"qualified": False}
            try:
                blocks = {"left": model.left.blocks(kpar), "right": model.right.blocks(kpar)}
                kwargs = dict(omega=float(omega), device=model.device.device(kpar),
                              lead_left=LeadBlocks(*blocks["left"]), lead_right=LeadBlocks(*blocks["right"]),
                              device_to_lead_left=model.coupling_left(kpar),
                              device_to_lead_right=model.coupling_right(kpar), surface_gf_method=surface_method)
                result = analyze_point(**kwargs, eta=eta)
                point["diagnostics"] = result["diagnostics"]
                if result["valid"]:
                    checks = _check_point(result, float(transmission(**kwargs, eta=eta, eta_device=0.)),
                                          float(transmission(**kwargs, eta=original_eta, eta_device=0.)), settings)
                    qualified = checks["physical_checks_passed"] and source_audits_passed
                    records, pair_rows, matrices = _point_records(
                        base, result, model, blocks, qualified, quad[fi]*thermal[fi]/len(qpoints), temperature)
                    modes.extend(records)
                    pairs.extend(pair_rows)
                    arrays.update(matrices)
                    point.update(checks, qualified=qualified, physical_modes_valid=True)
                    for key, field in totals.items():
                        aggregate[key] += checks[field] / len(qpoints)
                    for entry in records:
                        if entry["side"] != "left" or entry["role"] != "incoming":
                            continue
                        tau = entry["transmission"] / len(qpoints)
                        aggregate["out_of_plane_weighted"] += tau * entry["out_of_plane_weight"]
                        if entry["longitudinal_weight"] is None:
                            aggregate["longitudinal_unassigned"] += tau
                        else:
                            aggregate["longitudinal_weighted"] += tau * entry["longitudinal_weight"]
                else:
                    point["failure"] = result["diagnostics"].get("failure_code", "unresolved_modes")
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                point["failure"] = f"{type(exc).__name__}: {exc}"
            if "failure" in point:
                for key in (*totals, "out_of_plane_weighted", "longitudinal_weighted", "longitudinal_unassigned"):
                    aggregate[key] = np.nan
            aggregate["qualified"] &= point["qualified"]
            points.append(point)
        by_frequency.append(aggregate)
        print(f"{cfg['run']['name']}: {fi + 1}/{len(positive)} positive frequencies, "
              f"{cm1:.3f} cm^-1, qualified={aggregate['qualified']}", flush=True)
    unchanged = source_identity(harmonic_root) == initial_source
    analysis_unchanged = analysis_identity() == analysis_sources
    inputs_unchanged = _input_files_match(model, config_path, analysis_input_hash)
    if not (unchanged and analysis_unchanged and inputs_unchanged):
        reason = ("harmonic_source_changed_during_run" if not unchanged else
                  "analysis_source_changed_during_run" if not analysis_unchanged else "input_changed_during_run")
        for point in points:
            point.update(qualified=False, qualification_failure=reason)
        for entry in modes + pairs + by_frequency:
            entry["qualified"] = False
    qualified_count = sum(bool(p["qualified"]) for p in points)
    all_qualified = bool(points) and qualified_count == len(points)
    if not all_qualified:
        for entry in modes:
            entry["conductance_sample_W_per_K"] = None
    spectrum = np.array([f["modal_left"] for f in by_frequency])
    conductance = float(np.dot(quad * thermal, spectrum)) if all_qualified else None
    weighted = {}
    if all_qualified and conductance is not None and conductance > 0:
        for field in ("out_of_plane_weighted", "longitudinal_weighted", "longitudinal_unassigned"):
            value = float(np.dot(quad * thermal, [f[field] for f in by_frequency]))
            weighted[field] = {"conductance_W_per_K": value, "share": value / conductance}
    report = {
        "schema": "negf.mode-analysis.report.v1",
        "status": "passed_bounded_analysis" if all_qualified else "incomplete_or_failed_analysis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "name": cfg["run"]["name"],
        "method": "physical lead modes with real-frequency wave-function matching",
        "summary": {"total_points": len(points), "qualified_points": qualified_count,
                    "physical_checks_passed_points": sum(bool(p.get("physical_checks_passed", False)) for p in points),
                    "source_model_audits_passed": source_audits_passed,
                    "positive_frequency_nodes": len(positive), "q_points": len(qids),
                    "zero_frequency": "not evaluated; excluded from integration window",
                    "source_unchanged": unchanged,
                    "inputs_unchanged": inputs_unchanged,
                    "analysis_source_unchanged": analysis_unchanged,
                    "max_relative_caroli_difference": max((p["relative_caroli_difference"] for p in points if "relative_caroli_difference" in p), default=None),
                    "max_flux_balance_error": max((p["flux_balance_error"] for p in points if "flux_balance_error" in p), default=None),
                    "runtime_seconds": time.perf_counter() - started},
        "settings": settings, "original_eta": original_eta,
        "thermal": {"temperature_k": temperature, "conductance_W_per_K": conductance,
                    "scope": "sampled positive-frequency window; coarse quadrature; per transverse cell",
                    "minimum_cm1": float(qe_omega_to_cm1(positive[0])),
                    "maximum_cm1": float(qe_omega_to_cm1(positive[-1])),
                    "polarization_weighted_diagnostics": weighted,
                    "polarization_policy": "kinetic (mass-weighted) character; no forced LA/TA/ZA/optical labels; degenerate groups are basis dependent unless symmetry fixes them"},
        "provenance": model.provenance | {"analysis_input_sha256": analysis_input_hash,
            "analysis_sources": analysis_sources},
        "source_model_audits": model.audits,
        "scope": "bounded implementation check; no IFC, mesh, eta or material-accuracy certification",
        "points": points,
    }
    write_json(output / "modes.json", modes)
    mode_columns = ["point_id", "frequency_index", "q_id", "q_phase_rad", "q_weight", "frequency_cm1",
                    "side", "role", "mode_id", "degeneracy_group", "phase_per_cell", "unfolded_phase_rad",
                    "unfolding_purity", "unfolding_valid", "primitive_band_index_at_k", "primitive_band_subspace_indices_at_k", "primitive_band_assignment_valid", "primitive_band_overlap",
                    "velocity_normal_m_per_s", "transmission", "reflection",
                    "polarization_x", "polarization_y", "polarization_z", "longitudinal_weight",
                    "out_of_plane_weight", "conductance_sample_W_per_K", "qualified"]
    write_csv(output / "modes.csv", modes, mode_columns)
    ranked = sorted((m for m in modes if m["side"] == "left" and m["role"] == "incoming"),
                    key=lambda m: m["conductance_sample_W_per_K"], reverse=True) if all_qualified else []
    write_csv(output / "ranked_mode_samples.csv", ranked, mode_columns)
    write_csv(output / "mode_pairs.csv", pairs,
              ["point_id", "frequency_cm1", "q_id", "direction", "incoming_mode_id", "outgoing_mode_id", "probability", "qualified"])
    write_csv(output / "spectrum.csv", by_frequency, ["frequency_index", "frequency_cm1", "modal_left", "modal_right",
              "caroli_diagnostic_eta", "caroli_original_eta", "out_of_plane_weighted", "longitudinal_weighted", "longitudinal_unassigned", "qualified"])
    np.savez_compressed(output / "amplitudes_and_vectors.npz", **arrays)
    from .plots import make_plots
    make_plots(output, cfg, modes, by_frequency, points, arrays, physical, thermal)
    write_json(output / "report.json", report)
    checksums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file())
    (output / "SHA256SUMS").write_text(checksums)
    return report
