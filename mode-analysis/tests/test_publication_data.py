from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from mode_analysis.publication_data import align_identical_modes, load_saved_run


def _record(index, phase, *, role="incoming"):
    return {"point_id": 7, "q_id": 0, "q_phase_rad": [0.4], "frequency_cm1": 500.0,
            "mode_id": index, "role": role, "qualified": True,
            "degeneracy_group": index, "unfolding_valid": True,
            "unfolding_purity": 1.0, "unfolded_phase_rad": phase,
            "primitive_band_index_at_k": index,
            "primitive_band_subspace_indices_at_k": [index],
            "primitive_band_assignment_valid": True,
            "primitive_band_subspace_overlap": 1.0,
            "velocity_normal_m_per_s": 2000.0 + 100*index}


def _permuted_case():
    incoming = [_record(i, phase) for i, phase in enumerate([0.5, -0.4, 0.1])]
    permutation = [2, 0, 1]
    outgoing = [dict(incoming[i], role="outgoing", mode_id=j)
                for j, i in enumerate(permutation)]
    vectors_in = np.eye(3, dtype=complex) * np.exp(1j*np.array([0.2, 0.7, -0.4]))
    vectors_out = np.eye(3, dtype=complex)[:, permutation] * np.exp(1j*np.array([0.8, -1.2, 0.1]))
    return incoming, outgoing, vectors_in, vectors_out


def test_alignment_uses_physical_permutation_and_is_phase_gauge_invariant():
    incoming, outgoing, vi, vo = _permuted_case()
    original_in, original_out = vi.copy(), vo.copy()
    result = align_identical_modes(incoming, outgoing, vi, vo)
    assert result["certified"]
    assert result["incoming_order"] == [1, 2, 0]
    assert result["outgoing_order"] == [2, 0, 1]
    assert result["labels"] == ["M1", "M2", "M3"]
    np.testing.assert_allclose(result["overlaps"], 1.0, atol=1e-14)
    np.testing.assert_allclose(result["phase_residuals"], 0.0, atol=1e-14)
    np.testing.assert_array_equal(vi, original_in)
    np.testing.assert_array_equal(vo, original_out)


def test_alignment_checks_periodic_phase_and_rejects_different_wavevectors():
    incoming = [_record(0, np.pi - 2e-8)]
    outgoing = [dict(incoming[0], role="outgoing", unfolded_phase_rad=-np.pi + 2e-8)]
    vectors = np.array([[1.0], [0.0]], dtype=complex)
    result = align_identical_modes(incoming, outgoing, vectors, vectors)
    np.testing.assert_allclose(result["phase_residuals"], [4e-8], atol=1e-14)
    outgoing[0]["unfolded_phase_rad"] += 1e-3
    with pytest.raises(ValueError, match="No complete"):
        align_identical_modes(incoming, outgoing, vectors, vectors)


def test_alignment_refuses_degenerate_or_ambiguous_individual_labels():
    incoming, outgoing, vi, vo = _permuted_case()
    incoming[0]["primitive_band_subspace_indices_at_k"] = [0, 1]
    with pytest.raises(ValueError, match="nondegenerate"):
        align_identical_modes(incoming, outgoing, vi, vo)
    incoming, outgoing, vi, vo = _permuted_case()
    # Artificially coincident state vectors cannot establish distinct physical
    # labels even when incorrect metadata claims independent singleton bands.
    vi[:] = np.array([[1], [0], [0]])
    vo[:] = np.array([[1], [0], [0]])
    with pytest.raises(ValueError, match="ambiguous"):
        align_identical_modes(incoming, outgoing, vi, vo)


def _manifest(directory):
    text = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
                   for path in sorted(directory.iterdir()) if path.name != "SHA256SUMS")
    (directory/"SHA256SUMS").write_text(text)


def _saved_run(directory):
    from mode_analysis.thermal import conductance_weight, trapezoid_node_weights

    directory.mkdir()
    frequencies = np.array([500., 600.])
    weights = trapezoid_node_weights(frequencies * 2*np.pi*29979245800.)
    weights *= conductance_weight(frequencies * 2*np.pi*29979245800., 300.)
    points, modes, arrays = [], [], {}
    for fi, frequency in enumerate(frequencies):
        pid = 7 + fi
        base = {"point_id": pid, "frequency_index": fi, "q_id": 0,
                "q_phase_rad": [0.4], "q_weight": 1., "frequency_cm1": float(frequency)}
        points.append(base | {"qualified": True, "physical_checks_passed": True,
                              "physical_modes_valid": True, "physical_total_left": 1.,
                              "physical_total_right": 1., "caroli_diagnostic_eta": 1.,
                              "caroli_original_eta": 1., "flux_balance_error": 0.,
                              "relative_caroli_difference": 0.,
                              "diagnostics": {"real_axis_device_eta_zero": True}})
        for side in ("left", "right"):
            for role in ("incoming", "outgoing"):
                modes.append(_record(0, 0.1, role=role) | base | {
                    "side": side, "temperature_k": 300., "polarization_x": 1.,
                    "polarization_y": 0., "polarization_z": 0., "out_of_plane_weight": 0.,
                    "longitudinal_weight": 1., "transmission": 1. if role == "incoming" else None,
                    "reflection": 0. if role == "incoming" else None,
                    "conductance_sample_W_per_K": float(weights[fi]) if role == "incoming" else None})
                arrays[f"point_{pid}_{side}_{role}_vectors"] = np.array([[1.], [0.], [0.]], complex)
        for name in ("t_lr", "t_rl", "r_ll", "r_rr"):
            arrays[f"point_{pid}_{name}"] = np.array([[1. if name.startswith("t") else 0.]], complex)
    report = {"schema": "negf.mode-analysis.report.v1", "status": "passed_bounded_analysis",
              "name": "synthetic", "summary": {"total_points": 2, "qualified_points": 2,
                          "physical_checks_passed_points": 2, "positive_frequency_nodes": 2, "q_points": 1,
                          "source_model_audits_passed": True,
                          "source_unchanged": True, "analysis_source_unchanged": True},
              "settings": {"flux_tolerance": 1e-7, "caroli_tolerance": 1e-4},
              "thermal": {"temperature_k": 300., "minimum_cm1": 500., "maximum_cm1": 600.,
                          "conductance_W_per_K": float(weights.sum())},
              "source_model_audits": {"raw_ifc_passed": True, "mapped_ifc_passed": True,
                                      "operator": {"passed": True}},
              "provenance": {"analysis_input_sha256": "0"*64, "harmonic_source": {"fixture": True},
                             "analysis_sources": {"mode_analysis/runner.py": "1"*64}},
              "points": points}
    (directory/"report.json").write_text(json.dumps(report))
    (directory/"modes.json").write_text(json.dumps(modes))
    np.savez_compressed(directory/"amplitudes_and_vectors.npz", **arrays)
    (directory/"spectrum.csv").write_text(
        "frequency_index,frequency_cm1,modal_left,modal_right,caroli_diagnostic_eta,caroli_original_eta,"
        "out_of_plane_weighted,longitudinal_weighted,longitudinal_unassigned,qualified\n"
        "0,500,1,1,1,1,0,1,0,True\n1,600,1,1,1,1,0,1,0,True\n")
    _manifest(directory)


def test_saved_run_checks_every_digest_and_returns_read_only_numeric_arrays(tmp_path):
    directory = tmp_path/"run"
    _saved_run(directory)
    report, modes, arrays, spectrum = load_saved_run(directory)
    assert report["status"] == "passed_bounded_analysis"
    assert modes[0]["qualified"]
    assert spectrum[0]["frequency_cm1"] == 500.0
    assert not arrays["point_7_t_lr"].flags.writeable
    (directory/"spectrum.csv").write_text("frequency_index,frequency_cm1,modal_left,qualified\n0,500,0,True\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_saved_run(directory)


def test_saved_run_refuses_unmanifested_files_and_pickle_payloads(tmp_path):
    directory = tmp_path/"run"
    _saved_run(directory)
    extra = directory/"extra.txt"
    extra.write_text("unverified")
    with pytest.raises(ValueError, match="exactly the existing files"):
        load_saved_run(directory)
    extra.unlink()
    np.savez_compressed(directory/"amplitudes_and_vectors.npz", bad=np.array([{"x": 1}], dtype=object))
    _manifest(directory)
    with pytest.raises(ValueError, match="Object arrays"):
        load_saved_run(directory)
