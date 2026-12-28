"""Bounded end-to-end exports and qualification gates on an analytic toy model.

Only loading and figure rendering are replaced.  The actual lead-mode, wave
matching, selected Caroli, mode-description, thermal and export paths execute.
"""

import csv
import hashlib
import json

import numpy as np
import pytest

from negfpy.core.types import Device1D, DeviceKSpace, LeadKSpace
from mode_analysis.adapter import HarmonicModel
from mode_analysis import plots, runner


def _rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _run_fixture(tmp_path, monkeypatch, *, audit_passes=True, source_changes=False):
    scale = 1e-6
    onsite = np.diag([2.0, 2.3, 2.8])*scale
    forward = np.diag([-1.0, -.8, -.6])*scale
    lead = LeadKSpace(lambda q: (onsite, forward, forward.conj().T))
    device = DeviceKSpace(lambda q: Device1D([onsite]*2, [forward]))
    identity = {"fixture_source": "stable"}
    fixture = tmp_path / "chain.dat"
    fixture.write_text("analytic chain")
    model = HarmonicModel(
        input_paths={"fixture": fixture},
        params=None, device=device, left=lead, right=lead,
        coupling_left=lambda q: forward.conj().T,
        coupling_right=lambda q: forward,
        frequencies=np.array([0., .0008, .0011, .0014]),
        kmesh={"low_cm1": 0., "low": {"kpoints": [(0., 0.)]},
               "high": {"kpoints": [(0., 0.)]}},
        lattice_angstrom=np.diag([2., 3., 10.]), primitive_atoms=1,
        principal_cells=1,
        provenance={"harmonic_source": identity, "inputs": {"fixture": {"sha256": runner.sha256(fixture)}}},
        audits={"raw_ifc_passed": audit_passes, "mapped_ifc_passed": True,
                "operator": {"passed": True}},
        original_config={"solver": {"eta_fixed": 1e-8, "surface_gf_method": "sancho_rubio"}},
    )
    cfg = {
        "schema": "negf.mode-analysis.input.v1", "harmonic_input": "fixture.json",
        "run": {"name": "analytic-chain-export"},
        "analysis": {"frequency_policy": "all_original_positive_nodes",
                     "temperature_k": 300., "caroli_eta": 1e-10,
                     "caroli_tolerance": 1e-5, "flux_tolerance": 1e-7,
                     "max_frequency_nodes": 4, "max_q_points": 1,
                     "two_dimensional": False},
    }
    config_path = tmp_path/"input.json"
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(runner, "verify_reference", lambda root: identity)
    monkeypatch.setattr(runner, "load_model", lambda *args: model)
    monkeypatch.setattr(runner, "source_identity", lambda root: {
        "fixture_source": "changed" if source_changes else "stable"})
    rendered = []
    monkeypatch.setattr(plots, "make_plots", lambda *args: rendered.append(args))
    output = tmp_path/"output"
    report = runner.run(cfg, config_path=config_path,
                        harmonic_root=tmp_path/"source", output=output)
    assert len(rendered) == 1
    return report, output


def test_runner_exports_match_pair_flux_sums_and_integrated_mode_contributions(tmp_path, monkeypatch):
    report, output = _run_fixture(tmp_path, monkeypatch)
    assert report["status"] == "passed_bounded_analysis"
    assert report["summary"]["qualified_points"] == 3
    assert report["summary"]["total_points"] == 3
    assert report["summary"]["source_unchanged"]
    assert report["thermal"]["conductance_W_per_K"] > 0
    for name in ("input.json", "report.json", "modes.json", "modes.csv", "spectrum.csv",
                 "mode_pairs.csv", "ranked_mode_samples.csv", "amplitudes_and_vectors.npz", "SHA256SUMS"):
        assert (output/name).is_file()
    stored = json.loads((output/"report.json").read_text())
    assert stored["status"] == report["status"]
    modes = json.loads((output/"modes.json").read_text())
    pairs = _rows(output/"mode_pairs.csv")
    ranked = _rows(output/"ranked_mode_samples.csv")
    left_incoming = [m for m in modes if m["side"] == "left" and m["role"] == "incoming"]
    assert len(ranked) == len(left_incoming) > 0
    with np.load(output/"amplitudes_and_vectors.npz") as arrays:
        for mode in (m for m in modes if m["role"] == "incoming"):
            prefix = "left" if mode["side"] == "left" else "right"
            transmit = "left_to_right" if prefix == "left" else "right_to_left"
            reflect = prefix+"_reflection"
            related = [p for p in pairs if int(p["point_id"]) == mode["point_id"]
                       and int(p["incoming_mode_id"]) == mode["mode_id"]]
            total_t = sum(float(p["probability"]) for p in related if p["direction"] == transmit)
            total_r = sum(float(p["probability"]) for p in related if p["direction"] == reflect)
            assert total_t == pytest.approx(mode["transmission"], abs=2e-13)
            assert total_r == pytest.approx(mode["reflection"], abs=2e-13)
            assert total_t+total_r == pytest.approx(1., abs=2e-12)
        for pair in (p for p in pairs if p["direction"] == "left_to_right"):
            amplitude = arrays[f"point_{pair['point_id']}_t_lr"][
                int(pair["outgoing_mode_id"]), int(pair["incoming_mode_id"])]
            assert abs(amplitude)**2 == pytest.approx(float(pair["probability"]), abs=2e-14)
    conductance = sum(m["conductance_sample_W_per_K"] for m in left_incoming)
    assert conductance == pytest.approx(report["thermal"]["conductance_W_per_K"], rel=2e-14)
    # Every manifest entry binds the actual exported bytes; the manifest does
    # not recursively include its own yet-to-be-written contents.
    for line in (output/"SHA256SUMS").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        assert digest == hashlib.sha256((output/filename).read_bytes()).hexdigest()


@pytest.mark.parametrize("failure", ["source-audit", "source-changed"])
def test_failed_source_qualification_suppresses_integral_and_accepted_ranking(tmp_path, monkeypatch, failure):
    report, output = _run_fixture(
        tmp_path, monkeypatch, audit_passes=failure != "source-audit",
        source_changes=failure == "source-changed")
    assert report["status"] == "incomplete_or_failed_analysis"
    assert report["summary"]["qualified_points"] == 0
    assert report["summary"]["physical_checks_passed_points"] == 3
    assert report["thermal"]["conductance_W_per_K"] is None
    assert _rows(output/"ranked_mode_samples.csv") == []
    modes = json.loads((output/"modes.json").read_text())
    assert modes  # Computed diagnostics survive, acceptance does not.
    assert all(not mode["qualified"] for mode in modes)
    assert all(mode["conductance_sample_W_per_K"] is None for mode in modes)
    assert all(not point["qualified"] for point in report["points"])
    assert all(row["qualified"] == "False" for row in _rows(output/"spectrum.csv"))
    if failure == "source-changed":
        assert not report["summary"]["source_unchanged"]


def test_late_description_error_discards_partial_point_and_window_ranking(tmp_path, monkeypatch):
    original = runner.describe_mode
    calls = 0

    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("synthetic description failure")
        return original(*args)

    monkeypatch.setattr(runner, "describe_mode", fail_second)
    report, output = _run_fixture(tmp_path, monkeypatch)
    assert report["summary"]["qualified_points"] == 2
    assert report["thermal"]["conductance_W_per_K"] is None
    assert not _rows(output / "ranked_mode_samples.csv")
    assert "synthetic description failure" in report["points"][0]["failure"]
    assert _rows(output / "spectrum.csv")[0]["out_of_plane_weighted"] == ""
    for key in ("modes.csv", "mode_pairs.csv"):
        rows = _rows(output / key)
        assert rows and all(row["point_id"] != "0" for row in rows)
    with np.load(output / "amplitudes_and_vectors.npz", allow_pickle=False) as data:
        assert not any(key.startswith("point_0_") for key in data)
    assert all(m["conductance_sample_W_per_K"] is None
               for m in json.loads((output / "modes.json").read_text()))


@pytest.mark.parametrize("name", ["input.json", "chain.dat"])
def test_changed_input_revokes_qualification_but_keeps_snapshot(tmp_path, monkeypatch, name):
    original = runner.describe_mode

    def modify_input(*args):
        (tmp_path / name).write_text("changed")
        return original(*args)

    monkeypatch.setattr(runner, "describe_mode", modify_input)
    report, output = _run_fixture(tmp_path, monkeypatch)
    assert not report["summary"]["inputs_unchanged"]
    assert report["summary"]["qualified_points"] == 0
    assert report["thermal"]["conductance_W_per_K"] is None
    assert not _rows(output / "ranked_mode_samples.csv")
    assert runner.sha256(output / "input.json") == report["provenance"]["analysis_input_sha256"]


@pytest.mark.parametrize("field,value", [
    ("total_right_to_left", 999.), ("trace_imaginary_right_to_left", .1),
    ("passivity_relative_violation", 1e-3), ("total_left_to_right", float("nan")),
])
def test_independent_caroli_guards_block_acceptance(tmp_path, monkeypatch, field, value):
    from mode_analysis import scattering
    original = scattering._caroli_reference

    def invalid_reference(**kwargs):
        return original(**kwargs) | {field: value}

    monkeypatch.setattr(scattering, "_caroli_reference", invalid_reference)
    report, output = _run_fixture(tmp_path, monkeypatch)
    assert report["summary"]["qualified_points"] == 0
    assert report["thermal"]["conductance_W_per_K"] is None
    assert not _rows(output / "ranked_mode_samples.csv")
