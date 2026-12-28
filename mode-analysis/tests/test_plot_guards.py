"""Saved figures must not upgrade inconsistent or partial exports to transport."""
from __future__ import annotations

import json

import numpy as np
import pytest

from mode_analysis.plots import make_plots
from mode_analysis.publication import _style, _verify_analysis_sources, primitive_operator
from mode_analysis.publication_data import load_saved_run, verify_manifest
from test_publication_data import _manifest, _saved_run


def _edit_json(directory, name, update):
    path = directory / name
    value = json.loads(path.read_text())
    update(value)
    path.write_text(json.dumps(value))
    _manifest(directory)


@pytest.mark.parametrize("kind", ("source_audit", "physical_acceptance", "provenance", "thermal_integral", "duplicate_point"))
def test_passed_report_cannot_hide_contradictory_saved_evidence(tmp_path, kind):
    directory = tmp_path / "run"
    _saved_run(directory)

    def change(report):
        if kind == "source_audit":
            report["source_model_audits"]["mapped_ifc_passed"] = False
        elif kind == "physical_acceptance":
            report["points"][0]["physical_checks_passed"] = False
        elif kind == "provenance":
            report["provenance"]["analysis_input_sha256"] = "wrong"
        elif kind == "thermal_integral":
            report["thermal"]["conductance_W_per_K"] *= 2
        else:
            report["points"][1]["point_id"] = report["points"][0]["point_id"]

    _edit_json(directory, "report.json", change)
    with pytest.raises(ValueError):
        load_saved_run(directory)


@pytest.mark.parametrize("kind", ("missing", "duplicate", "wrong_point", "transmission", "polarization", "sample_weight"))
def test_resealed_modes_must_match_the_saved_arrays_and_quadrature(tmp_path, kind):
    directory = tmp_path / "run"
    _saved_run(directory)

    def change(modes):
        if kind == "missing":
            modes.pop(0)
        elif kind == "duplicate":
            modes.append(modes[0].copy())
        elif kind == "wrong_point":
            modes[0]["point_id"] = 999
        elif kind == "transmission":
            modes[0]["transmission"] = .5
        elif kind == "polarization":
            modes[0]["polarization_y"] = .5
        else:
            modes[0]["conductance_sample_W_per_K"] *= 2

    _edit_json(directory, "modes.json", change)
    with pytest.raises(ValueError):
        load_saved_run(directory)


@pytest.mark.parametrize("kind", ("missing", "shape", "norm", "extra"))
def test_resealed_arrays_require_exact_point_and_channel_coverage(tmp_path, kind):
    directory = tmp_path / "run"
    _saved_run(directory)
    archive = directory / "amplitudes_and_vectors.npz"
    with np.load(archive, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    if kind == "missing":
        arrays.pop("point_7_t_lr")
    elif kind == "shape":
        arrays["point_7_t_lr"] = np.ones((2, 1), complex)
    elif kind == "norm":
        arrays["point_7_left_incoming_vectors"] *= 2
    else:
        arrays["point_99_t_lr"] = np.ones((1, 1), complex)
    np.savez_compressed(archive, **arrays)
    _manifest(directory)
    with pytest.raises(ValueError):
        load_saved_run(directory)


@pytest.mark.parametrize("kind", ("reordered", "partial", "wrong_sum"))
def test_resealed_spectrum_requires_ordered_complete_consistent_samples(tmp_path, kind):
    directory = tmp_path / "run"
    _saved_run(directory)
    path = directory / "spectrum.csv"
    header, first, second = path.read_text().splitlines()
    if kind == "reordered":
        text = "\n".join((header, second, first))
    elif kind == "partial":
        text = "\n".join((header, first))
    else:
        text = "\n".join((header, first.replace("500,1,1,", "500,0,1,"), second))
    path.write_text(text + "\n")
    _manifest(directory)
    with pytest.raises(ValueError):
        load_saved_run(directory)


def test_unqualified_run_never_constructs_a_cumulative_transport_integral(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Incomplete transport was integrated for a figure")

    monkeypatch.setattr("mode_analysis.thermal.cumulative_integral", forbidden)
    rows = [{"frequency_cm1": frequency, "modal_left": np.nan,
             "caroli_diagnostic_eta": np.nan, "caroli_original_eta": np.nan,
             "out_of_plane_weighted": np.nan, "longitudinal_unassigned": np.nan,
             "qualified": False} for frequency in (500., 600.)]
    import matplotlib
    monkeypatch.setitem(matplotlib.rcParams, "figure.constrained_layout.use", False)
    make_plots(tmp_path, {"run": {"name": "rejected-source"},
                         "analysis": {"two_dimensional": True, "temperature_k": 250.}},
               [], rows, [{"point_id": 0, "qualified": False}], {},
               np.array([1., 2.]), np.ones(2))
    assert matplotlib.rcParams["figure.constrained_layout.use"] is False
    assert (tmp_path / "cumulative_conductance.png").is_file()
    assert not (tmp_path / "mode_conversion.png").exists()


@pytest.mark.parametrize("name", ("../outside.py", "mode_analysis/../outside.py", "tests/test_runner.py", "mode_analysis\\runner.py"))
def test_regeneration_does_not_read_unsafe_or_legacy_source_paths(name, monkeypatch):
    def forbidden(path):
        pytest.fail("An unsupported source path was read")

    monkeypatch.setattr("mode_analysis.publication.sha256", forbidden)
    with pytest.raises(ValueError, match="legacy or unsafe"):
        _verify_analysis_sources({name: "0" * 64})


def test_flat_figure_bundle_rejects_unmanifested_directories_and_manifest_symlinks(tmp_path):
    (tmp_path / "figure.svg").write_text("<svg/>")
    _manifest(tmp_path)
    (tmp_path / "unexpected").mkdir()
    with pytest.raises(ValueError, match="subdirectories"):
        verify_manifest(tmp_path, flat=True)
    (tmp_path / "unexpected").rmdir()
    (tmp_path / "saved_manifest").write_bytes((tmp_path / "SHA256SUMS").read_bytes())
    (tmp_path / "SHA256SUMS").unlink()
    (tmp_path / "SHA256SUMS").symlink_to("saved_manifest")
    with pytest.raises(ValueError, match="regular SHA256SUMS"):
        verify_manifest(tmp_path, flat=True)


def test_dispersion_display_rejects_nonfinite_blocks_and_fractional_grouping():
    for blocks, cells in (((np.array([[np.nan]]), np.zeros((1, 1)), np.zeros((1, 1))), 1),
                          ((np.eye(1), np.zeros((1, 1)), np.zeros((1, 1))), 1.5)):
        with pytest.raises(ValueError, match="complete principal-layer"):
            primitive_operator(blocks, .2, cells, 1)


def test_publication_font_falls_back_to_bundled_matplotlib_family(monkeypatch):
    def missing(*args, **kwargs):
        raise ValueError("Arial unavailable")

    monkeypatch.setattr("matplotlib.font_manager.findfont", missing)
    plt = _style()
    assert plt.rcParams["font.family"] == ["DejaVu Sans"]


@pytest.mark.parametrize("section,key,value", [
    ("summary", "inputs_unchanged", False), ("settings", "caroli_tolerance", 0.1),
    ("settings", "flux_tolerance", 0.4),
])
def test_plotting_rejects_changed_inputs_and_weakened_guards(tmp_path, section, key, value):
    directory = tmp_path / "run"
    _saved_run(directory)
    _edit_json(directory, "report.json", lambda report: report[section].update({key: value}))
    with pytest.raises(ValueError):
        load_saved_run(directory)
