"""Integrity checks and physical channel association for saved-run figures.

These functions perform no transport calculation. Channel association uses
lead-state metadata and mass-weighted vectors, never transmission amplitudes.
The identical ordered atomic/Cartesian basis is a caller precondition; this is
not a correspondence algorithm for dissimilar materials or rotated crystals.
"""
from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from .adapter import sha256
from .config import MAX_CAROLI_ERROR, MAX_FLUX_ERROR, read_json
from .thermal import conductance_weight, trapezoid_node_weights


def verify_manifest(directory: Path, *, flat: bool = False) -> str:
    """Check complete file coverage and bytes; this is not an external signature."""
    directory = Path(directory).expanduser().resolve()
    manifest = directory / "SHA256SUMS"
    if not directory.is_dir() or not manifest.is_file() or manifest.is_symlink():
        raise ValueError("A saved results directory with a regular SHA256SUMS is required.")
    declared = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if match is None:
            raise ValueError("Malformed saved-run SHA256SUMS entry.")
        digest, name = match.groups()
        relative = PurePosixPath(name)
        if (relative.is_absolute() or any(part in ("", ".", "..") for part in name.split("/"))
                or "\\" in name or name == "SHA256SUMS" or name in declared
                or (flat and len(relative.parts) != 1)):
            raise ValueError("Unsafe or duplicate saved-run manifest filename: " + name)
        declared[name] = digest.lower()
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or (flat and path.is_dir()):
            raise ValueError("Saved-run symlinks or unsupported subdirectories: " + path.name)
        if path.is_file() and path != manifest:
            actual.add(path.relative_to(directory).as_posix())
    if not declared or actual != set(declared):
        raise ValueError("Saved-run manifest does not cover exactly the existing files.")
    for name, expected in declared.items():
        if sha256(directory / name) != expected:
            raise ValueError("Saved-run SHA256 mismatch: " + name)
    return sha256(manifest)


def _number(record: dict, key: str, *, positive: bool = False) -> float:
    if not isinstance(record, dict):
        raise ValueError("Malformed saved numeric record.")
    value = record.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or (positive and value <= 0)):
        raise ValueError("Missing or invalid saved numeric field: " + key)
    return float(value)


def _index(record: dict, key: str) -> int:
    if not isinstance(record, dict):
        raise ValueError("Malformed saved index record.")
    value = record.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("Missing or invalid saved index: " + key)
    return value


def _close(actual, expected, label, *, atol=1e-10, rtol=1e-8):
    try:
        actual, expected = np.asarray(actual, float), np.asarray(expected, float)
        valid = (actual.shape == expected.shape and np.isfinite(actual).all()
                 and np.isfinite(expected).all()
                 and np.allclose(actual, expected, rtol=rtol, atol=atol))
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Inconsistent saved " + label + ".")


def _validate_saved_data(report, modes, arrays, spectrum):
    """Cross-check exported views of one completed run, without solving physics."""
    points = report["points"]
    summary, settings = report["summary"], report.get("settings", {})
    flux_limit = _number(settings, "flux_tolerance", positive=True)
    caroli_limit = _number(settings, "caroli_tolerance", positive=True)
    if flux_limit > MAX_FLUX_ERROR or caroli_limit > MAX_CAROLI_ERROR:
        raise ValueError("Saved checks exceed the supported tolerances.")
    audits = report.get("source_model_audits", {})
    if (not isinstance(audits, dict) or audits.get("raw_ifc_passed") is not True
            or audits.get("mapped_ifc_passed") is not True
            or not isinstance(audits.get("operator"), dict)
            or audits["operator"].get("passed") is not True):
        raise ValueError("Saved source model audits contradict passed qualification.")
    provenance = report.get("provenance", {})
    if (not isinstance(provenance, dict)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", str(provenance.get("analysis_input_sha256", "")))
            or not isinstance(provenance.get("harmonic_source"), dict)
            or not provenance["harmonic_source"]
            or not isinstance(provenance.get("analysis_sources"), dict)
            or not provenance["analysis_sources"]
            or any(not re.fullmatch(r"[0-9a-fA-F]{64}", str(value))
                   for value in provenance["analysis_sources"].values())):
        raise ValueError("Missing or malformed saved source provenance.")
    by_id, by_frequency, q_values = {}, {}, {}
    for point in points:
        pid, fi, qid = (_index(point, key) for key in ("point_id", "frequency_index", "q_id"))
        q = np.asarray(point.get("q_phase_rad"), dtype=float)
        if (pid in by_id or q.ndim != 1 or not np.isfinite(q).all()
                or point.get("physical_checks_passed") is not True
                or point.get("physical_modes_valid") is not True
                or point.get("diagnostics", {}).get("real_axis_device_eta_zero") is not True):
            raise ValueError("Saved point IDs, wavevectors or physical acceptance are inconsistent.")
        if qid in q_values:
            _close(q, q_values[qid], "q identity", atol=1e-12, rtol=0)
        q_values[qid] = q
        _number(point, "frequency_cm1", positive=True)
        _number(point, "q_weight", positive=True)
        for key, limit in (("flux_balance_error", flux_limit), ("relative_caroli_difference", caroli_limit)):
            if not 0 <= _number(point, key) <= limit:
                raise ValueError("Saved point exceeds its original " + key + " limit.")
        by_id[pid] = point
        by_frequency.setdefault(fi, []).append(point)
    if (_index(summary, "positive_frequency_nodes") != len(spectrum)
            or _index(summary, "q_points") != len(q_values)
            or set(by_frequency) != set(range(len(spectrum)))):
        raise ValueError("Saved frequency/q coverage differs from the report summary.")

    grouped = {(pid, side, role): [] for pid in by_id for side in ("left", "right")
               for role in ("incoming", "outgoing")}
    for mode in modes:
        pid, fi, qid = (_index(mode, key) for key in ("point_id", "frequency_index", "q_id"))
        key = (pid, mode.get("side"), mode.get("role"))
        if key not in grouped or fi != by_id[pid]["frequency_index"] or qid != by_id[pid]["q_id"]:
            raise ValueError("Saved mode does not belong to its reported point/side/role.")
        _close(mode.get("q_phase_rad"), by_id[pid]["q_phase_rad"], "mode q identity")
        for field in ("frequency_cm1", "q_weight"):
            _close(_number(mode, field), _number(by_id[pid], field), "mode " + field)
        _index(mode, "mode_id")
        weights = [_number(mode, "polarization_" + axis) for axis in "xyz"]
        if any(not -1e-8 <= value <= 1+1e-8 for value in weights):
            raise ValueError("Invalid saved mass-weighted polarization.")
        _close(sum(weights), 1., "Cartesian polarization sum")
        if not -1e-8 <= _number(mode, "out_of_plane_weight") <= 1+1e-8:
            raise ValueError("Invalid saved out-of-plane polarization character.")
        if "longitudinal_weight" not in mode or (mode["longitudinal_weight"] is not None
                and not -1e-8 <= _number(mode, "longitudinal_weight") <= 1+1e-8):
            raise ValueError("Invalid saved longitudinal polarization character.")
        grouped[key].append(mode)
    expected_arrays = set()
    for pid, point in by_id.items():
        groups = {}
        for side in ("left", "right"):
            for role in ("incoming", "outgoing"):
                records = sorted(grouped[pid, side, role], key=lambda m: m["mode_id"])
                if [m["mode_id"] for m in records] != list(range(len(records))):
                    raise ValueError("Saved mode IDs are repeated or incomplete.")
                groups[side, role] = records
                name = f"point_{pid}_{side}_{role}_vectors"
                expected_arrays.add(name)
                vectors = arrays.get(name)
                if vectors is None or vectors.ndim != 2 or vectors.shape[0] < 1 or vectors.shape[1] != len(records):
                    raise ValueError("Saved mode-vector dimensions do not match records: " + name)
                _close(np.sum(np.abs(vectors)**2, axis=0), np.ones(len(records)), "mode-vector norms", atol=1e-6)
        for name, out_side, in_side in (("t_lr", "right", "left"), ("t_rl", "left", "right"),
                                        ("r_ll", "left", "left"), ("r_rr", "right", "right")):
            array_name = f"point_{pid}_{name}"
            expected_arrays.add(array_name)
            matrix = arrays.get(array_name)
            shape = (len(groups[out_side, "outgoing"]), len(groups[in_side, "incoming"]))
            if matrix is None or matrix.ndim != 2 or matrix.shape != shape:
                raise ValueError("Saved scattering dimensions do not match records: " + array_name)
            values = np.sum(np.abs(matrix)**2, axis=0)
            field = "transmission" if name.startswith("t") else "reflection"
            _close([_number(m, field) for m in groups[in_side, "incoming"]], values, "mode " + field)
            if name.startswith("t"):
                _close(_number(point, "physical_total_" + in_side), values.sum(), "point mode sum")
        for side in ("left", "right"):
            records = groups[side, "incoming"]
            balance = np.asarray([m["transmission"] + m["reflection"] for m in records])
            if np.any(np.abs(balance - 1) > flux_limit):
                raise ValueError("Saved amplitudes fail the original incident flux limit.")
    if set(arrays) != expected_arrays:
        raise ValueError("Saved array names do not cover exactly the reported points.")

    frequencies = np.asarray([row["frequency_cm1"] for row in spectrum])
    if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("Saved spectrum must have increasing positive frequencies.")
    for fi, row in enumerate(spectrum):
        sample = by_frequency[fi]
        if row["frequency_index"] != fi or len({p["q_id"] for p in sample}) != len(sample):
            raise ValueError("Saved spectrum order or frequency/q coverage is inconsistent.")
        _close(sum(p["q_weight"] for p in sample), 1., "transverse quadrature weights")
        for point in sample:
            _close(point["frequency_cm1"], frequencies[fi], "point frequency")
        for field, point_field in (("modal_left", "physical_total_left"), ("modal_right", "physical_total_right"),
                                   ("caroli_diagnostic_eta", "caroli_diagnostic_eta"), ("caroli_original_eta", "caroli_original_eta")):
            _close(row.get(field), sum(p["q_weight"] * _number(p, point_field) for p in sample), "spectrum " + field)
        incoming = [m for p in sample for m in grouped[p["point_id"], "left", "incoming"]]
        for field, character in (("out_of_plane_weighted", "out_of_plane_weight"),
                                  ("longitudinal_weighted", "longitudinal_weight"),
                                  ("longitudinal_unassigned", None)):
            value = sum(m["q_weight"] * m["transmission"] *
                        (float(m.get("longitudinal_weight") is None) if character is None else (m.get(character) or 0.))
                        for m in incoming)
            _close(row.get(field), value, "spectrum polarization")
    thermal = report.get("thermal", {})
    temperature = _number(thermal, "temperature_k", positive=True)
    omega = frequencies * (2*np.pi*29979245800.)
    node_weights = trapezoid_node_weights(omega) * conductance_weight(omega, temperature)
    _close(_number(thermal, "minimum_cm1"), frequencies[0], "thermal minimum")
    _close(_number(thermal, "maximum_cm1"), frequencies[-1], "thermal maximum")
    integral = np.dot(node_weights, [row["modal_left"] for row in spectrum])
    _close(_number(thermal, "conductance_W_per_K"), integral, "thermal integral", atol=1e-24)
    for mode in modes:
        if mode["role"] == "incoming":
            _close(_number(mode, "temperature_k"), temperature, "mode temperature")
            expected = node_weights[mode["frequency_index"]] * mode["q_weight"] * mode["transmission"]
            _close(_number(mode, "conductance_sample_W_per_K"), expected, "thermal sample", atol=1e-24)


def load_saved_run(results: Path) -> tuple[dict, list[dict], dict[str, np.ndarray], list[dict]]:
    """Verify a completed saved result and read its data without pickle support.

    Every regular file except SHA256SUMS must occur exactly once in the
    manifest. This verifies internal file integrity, not an external signature
    or new scientific convergence. Returned numeric arrays are read-only.
    """
    results = Path(results).expanduser().resolve()
    original_manifest = verify_manifest(results)
    required = {"report.json", "modes.json", "amplitudes_and_vectors.npz", "spectrum.csv"}
    if any(not (results / name).is_file() for name in required):
        raise ValueError("Saved-run manifest is missing required analysis outputs.")

    report = read_json(results / "report.json")
    if not isinstance(report, dict) or report.get("schema") != "negf.mode-analysis.report.v1":
        raise ValueError("Unsupported saved mode-analysis report schema.")
    summary = report.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError("Malformed saved mode-analysis summary.")
    total = summary.get("total_points", 0)
    if (report.get("status") != "passed_bounded_analysis"
            or summary.get("inputs_unchanged", True) is not True
            or not isinstance(total, int) or isinstance(total, bool) or total <= 0
            or summary.get("qualified_points") != total
            or summary.get("physical_checks_passed_points") != total
            or any(summary.get(key) is not True for key in
                   ("source_model_audits_passed", "source_unchanged", "analysis_source_unchanged"))
            or not isinstance(report.get("points"), list) or len(report["points"]) != total
            or any(not isinstance(point, dict) or point.get("qualified") is not True
                   for point in report["points"])):
        raise ValueError("Saved run is not a complete passed bounded mode analysis.")
    modes = read_json(results / "modes.json")
    if not isinstance(modes, list) or any(not isinstance(r, dict) or r.get("qualified") is not True for r in modes):
        raise ValueError("Saved mode records contain an unqualified or malformed state.")
    arrays = {}
    with np.load(results / "amplitudes_and_vectors.npz", allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Saved analysis archive repeats an array name.")
        for name in archive.files:
            array = np.array(archive[name], copy=True)
            if array.dtype.kind not in "biufc" or not np.isfinite(array).all():
                raise ValueError("Saved analysis array is nonnumeric or nonfinite: " + name)
            array.setflags(write=False)
            arrays[name] = array
    with (results / "spectrum.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {"frequency_index", "frequency_cm1", "modal_left", "modal_right", "qualified",
                   "caroli_diagnostic_eta", "caroli_original_eta", "out_of_plane_weighted",
                   "longitudinal_weighted", "longitudinal_unassigned"}
        if (not reader.fieldnames or not columns.issubset(reader.fieldnames)
                or len(set(reader.fieldnames)) != len(reader.fieldnames)):
            raise ValueError("Saved spectrum has an unsupported header.")
        spectrum = []
        for row in reader:
            if row.get("qualified") != "True" or None in row or any(value is None for value in row.values()):
                raise ValueError("Saved spectrum contains an unqualified frequency node.")
            typed = {key: (True if key == "qualified" else
                           int(value) if key == "frequency_index" else float(value))
                     for key, value in row.items()}
            if not all(np.isfinite(value) for key, value in typed.items() if key != "qualified"):
                raise ValueError("Saved spectrum contains a nonfinite value.")
            spectrum.append(typed)
    if not spectrum or len({row["frequency_index"] for row in spectrum}) != len(spectrum):
        raise ValueError("Saved spectrum is empty or repeats a frequency index.")
    _validate_saved_data(report, modes, arrays, spectrum)
    if verify_manifest(results) != original_manifest:
        raise ValueError("Saved files changed during validation.")
    return report, modes, arrays, spectrum


def align_identical_modes(
    incoming_records: list[dict], outgoing_records: list[dict],
    incoming_vectors: np.ndarray, outgoing_vectors: np.ndarray, *,
    phase_tolerance: float = 1e-6, overlap_tolerance: float = 1e-6,
    minimum_overlap_margin: float = 1e-3,
) -> dict:
    """Certify a unique same-state permutation in an identical lead basis.

    Vector columns and record order must both follow source mode_id=0,...,n-1.
    Incoming columns are sorted by primitive Bloch phase, then local band.
    Outgoing rows follow independently matched physical states. No source
    matrix is modified and no transmission amplitudes are consulted. Explicit
    degeneracy or weak/ambiguous association raises ValueError rather than
    selecting a basis inside a degenerate subspace.
    """
    tolerances = (phase_tolerance, overlap_tolerance, minimum_overlap_margin)
    if not all(np.isfinite(x) and x > 0 for x in tolerances):
        raise ValueError("Alignment tolerances must be finite and positive.")
    incoming = np.asarray(incoming_vectors)
    outgoing = np.asarray(outgoing_vectors)
    count = len(incoming_records)
    if (count != len(outgoing_records) or incoming.ndim != 2 or outgoing.ndim != 2
            or incoming.shape != outgoing.shape or incoming.shape[1] != count
            or incoming.shape[0] < 1 or incoming.dtype.kind not in "iufc"
            or outgoing.dtype.kind not in "iufc"
            or not np.isfinite(incoming).all() or not np.isfinite(outgoing).all()):
        raise ValueError("Identical-basis alignment needs equal finite vector matrices and record counts.")
    if count == 0:
        return {"certified": True, "incoming_order": [], "outgoing_order": [],
                "labels": [], "overlaps": [], "phase_residuals": [],
                "overlap_margins": [], "method": "metadata-and-vector-overlap; no amplitudes"}

    for records, expected_role in ((incoming_records, "incoming"), (outgoing_records, "outgoing")):
        groups = []
        for index, record in enumerate(records):
            subspace = record.get("primitive_band_subspace_indices_at_k")
            band = record.get("primitive_band_index_at_k")
            if (record.get("mode_id") != index or record.get("role") != expected_role
                    or record.get("qualified") is not True
                    or record.get("unfolding_valid") is not True
                    or record.get("primitive_band_assignment_valid") is not True
                    or not isinstance(subspace, list) or len(subspace) != 1 or subspace[0] != band):
                raise ValueError("Physical alignment requires qualified, ordered, nondegenerate branch assignments.")
            purity = record.get("unfolding_purity", float("nan"))
            branch_overlap = record.get("primitive_band_subspace_overlap", record.get("primitive_band_overlap", float("nan")))
            if (not np.isfinite(purity) or not np.isfinite(branch_overlap)
                    or purity < 1-overlap_tolerance or branch_overlap < 1-overlap_tolerance):
                raise ValueError("Unfolding or local branch assignment is insufficiently pure.")
            for key in ("unfolded_phase_rad", "frequency_cm1", "velocity_normal_m_per_s"):
                if not np.isfinite(record.get(key, float("nan"))):
                    raise ValueError("Nonfinite or missing physical mode metadata: " + key)
            group = record.get("degeneracy_group")
            if group is None:
                raise ValueError("Physical alignment requires explicit degeneracy metadata.")
            groups.append(group)
        if len(set(groups)) != count:
            raise ValueError("Degenerate mode groups require subspace sums, not individual physical alignment.")

    origin = incoming_records[0]
    q_origin = np.asarray(origin.get("q_phase_rad", []), dtype=float)
    for record in incoming_records + outgoing_records:
        q = np.asarray(record.get("q_phase_rad", []), dtype=float)
        if (record.get("point_id") != origin.get("point_id")
                or record.get("q_id") != origin.get("q_id") or q.shape != q_origin.shape
                or not np.isfinite(q).all()
                or np.max(np.abs(np.angle(np.exp(1j*(q-q_origin)))), initial=0) > phase_tolerance
                or not np.isclose(record["frequency_cm1"], origin["frequency_cm1"], rtol=1e-12, atol=1e-10)):
            raise ValueError("Mode association cannot cross frequency or transverse-q points.")
    norms_in = np.sum(np.abs(incoming)**2, axis=0)
    norms_out = np.sum(np.abs(outgoing)**2, axis=0)
    if np.any(norms_in <= 0) or np.any(norms_out <= 0):
        raise ValueError("Physical mode vectors must have nonzero norm.")
    overlaps = np.abs(outgoing.conj().T @ incoming)**2 / (norms_out[:, None] * norms_in[None, :])
    phase_in = np.array([r["unfolded_phase_rad"] for r in incoming_records])
    phase_out = np.array([r["unfolded_phase_rad"] for r in outgoing_records])
    differences = np.abs(np.angle(np.exp(1j*(phase_out[:, None]-phase_in[None, :]))))
    bands_in = np.array([r["primitive_band_index_at_k"] for r in incoming_records])
    bands_out = np.array([r["primitive_band_index_at_k"] for r in outgoing_records])
    velocity_in = np.array([r["velocity_normal_m_per_s"] for r in incoming_records])
    velocity_out = np.array([r["velocity_normal_m_per_s"] for r in outgoing_records])
    same_velocity = np.isclose(velocity_out[:, None], velocity_in[None, :], rtol=1e-5, atol=1e-6)
    admissible = ((differences <= phase_tolerance) & (bands_out[:, None] == bands_in[None, :])
                  & same_velocity & (velocity_out[:, None] * velocity_in[None, :] > 0))
    try:
        rows, columns = linear_sum_assignment(np.where(admissible, 1-overlaps, np.inf))
    except ValueError as exc:
        raise ValueError("No complete same-wavevector, same-branch physical association exists.") from exc
    outgoing_for_incoming = np.empty(count, dtype=int)
    outgoing_for_incoming[columns] = rows
    margins = np.empty(count)
    for row, col in zip(rows, columns, strict=True):
        match = overlaps[row, col]
        alternatives = np.concatenate((np.delete(overlaps[:, col], row),
                                       np.delete(overlaps[row, :], col)))
        margin = float(match - np.max(alternatives, initial=0.0))
        margins[col] = margin
        if match < 1-overlap_tolerance or margin < minimum_overlap_margin:
            raise ValueError("Vector association is weak or ambiguous; retain subspace-level results.")
    order = sorted(range(count), key=lambda i: (phase_in[i], bands_in[i], i))
    outgoing_order = outgoing_for_incoming[order]
    return {"certified": True, "incoming_order": order,
            "outgoing_order": outgoing_order.tolist(),
            "labels": [f"M{i+1}" for i in range(count)],
            "overlaps": overlaps[outgoing_order, order].tolist(),
            "phase_residuals": differences[outgoing_order, order].tolist(),
            "overlap_margins": margins[order].tolist(),
            "method": "qualified same-q/same-frequency primitive phase and local band; normalized vector overlap; no amplitudes"}


def representative_channels(report, modes, arrays):
    """Use the same physical channels for the scattering figure and the gallery."""
    eligible = [p for p in report["points"] if arrays[f"point_{p['point_id']}_t_lr"].size]
    if not eligible:
        raise ValueError("No qualified open channels are available for a scattering figure.")
    chosen = max(eligible, key=lambda p: (arrays[f"point_{p['point_id']}_t_lr"].shape[1], -p["point_id"]))
    pid = chosen["point_id"]
    def records(side, role):
        return sorted((m for m in modes if m["point_id"] == pid and m["side"] == side
                       and m["role"] == role), key=lambda m: m["mode_id"])
    incoming, transmitted, reflected = records("left", "incoming"), records("right", "outgoing"), records("left", "outgoing")
    alignment = align_identical_modes(incoming, transmitted,
        arrays[f"point_{pid}_left_incoming_vectors"], arrays[f"point_{pid}_right_outgoing_vectors"])
    return chosen, incoming, transmitted, reflected, alignment
