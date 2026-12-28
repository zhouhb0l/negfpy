"""Plot every implemented mode-analysis category from authenticated saved data.

No harmonic model is rebuilt and no transport point is calculated. The original
probabilities and eigenvectors remain unchanged. A global phase is fixed only
for an explicitly labelled display of one primitive lead eigenvector.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from . import __version__
from .adapter import sha256 as digest
from .config import read_json
from .publication import _panel, _save, _style, BLUE, ORANGE
from .publication_data import load_saved_run, representative_channels, verify_manifest


def primitive_display_vector(vector, principal_cells: int, phase: float):
    """Unfold a pure unit-norm cell vector; fix only its display phase.

    Both returned vectors use the original unit-cell mass-weighted norm. The
    second differs from the first by one unit-modulus factor. No component is
    projected, clipped or rescaled, and the caller's array is never modified.
    """
    vector = np.asarray(vector, complex)
    if (vector.ndim != 1 or not np.isfinite(vector).all()
            or isinstance(principal_cells, bool) or not isinstance(principal_cells, int)
            or principal_cells < 1 or len(vector) % principal_cells or not np.isfinite(phase)):
        raise ValueError("A finite vector and complete integer principal-layer grouping are required.")
    norm = float(np.vdot(vector, vector).real)
    if not np.isclose(norm, 1., atol=1e-6, rtol=0):
        raise ValueError("Expected the stored unit-norm mass-weighted lead vector.")
    cells = vector.reshape(principal_cells, -1)
    primitive = np.sum(cells * np.exp(-1j * phase * np.arange(principal_cells))[:, None],
                       axis=0) / np.sqrt(principal_cells)
    purity = float(np.vdot(primitive, primitive).real / norm)
    if purity < 1 - 1e-6:
        raise ValueError("Mixed primitive Bloch sectors cannot be displayed as one pure mode.")
    reference = int(np.argmax(np.abs(primitive)))
    fixed = primitive * np.exp(-1j * np.angle(primitive[reference]))
    return primitive, fixed


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure_velocity_vectors(output, report, modes, arrays, point, incoming, ordered, match, primitive_dof, plt):
    from matplotlib.colors import Normalize
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.9))
    fig.subplots_adjust(left=.095, right=.96, bottom=.105, top=.94, wspace=.40, hspace=.52)
    qid = point["q_id"]
    principal_cells = arrays[f"point_{point['point_id']}_left_incoming_vectors"].shape[0] // primitive_dof
    selected = [m for m in modes if m["role"] == "incoming" and m["q_id"] == qid]
    ax = axes[0, 0]
    for side, marker in (("left", "o"), ("right", "s")):
        values = [m for m in selected if m["side"] == side]
        scatter = ax.scatter([m["frequency_cm1"] for m in values],
            [m["velocity_normal_m_per_s"] / 1000 for m in values],
            c=[m["out_of_plane_weight" if report["settings"].get("two_dimensional") else "polarization_z"] for m in values], cmap="viridis", norm=Normalize(0, 1),
            marker=marker, s=14, edgecolors="black", linewidths=.25, label=f"{side.capitalize()} incoming")
    ax.axhline(0, color="0.6", lw=.5)
    ax.set(xlabel=r"Frequency (cm$^{-1}$)", ylabel="Normal group velocity (km/s)", title="Lead propagation direction and speed")
    ax.margins(y=.13)
    ax.legend(frameon=False, loc="lower center", ncol=2, fontsize=5.8, handlelength=1.)
    cb = fig.colorbar(scatter, ax=ax, fraction=.045, pad=.025, ticks=[0, 1])
    cb.set_label("Out-of-plane weight" if report["settings"].get("two_dimensional") else "Cartesian z weight", fontsize=6)

    ax = axes[0, 1]
    left = [m for m in selected if m["side"] == "left"]
    ax.scatter([m["phase_per_cell"] / np.pi for m in left], [m["frequency_cm1"] for m in left],
               s=14, marker="o", facecolors="none", edgecolors=BLUE, linewidths=.7,
               label=f"Principal layer ({principal_cells} cells)")
    ax.scatter([m["unfolded_phase_rad"] / np.pi for m in left], [m["frequency_cm1"] for m in left],
               s=10, marker="s", color=ORANGE, label="Primitive cell")
    ax.set(xlabel=r"Bloch phase / $\pi$ (cell specified above)", ylabel=r"Frequency (cm$^{-1}$)",
           xlim=(-1.06, 1.06), ylim=(0, report["thermal"]["maximum_cm1"] * 1.20),
           title="Unfolding and local band assignment")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.8, handlelength=1.)
    minimum_purity = min(m["unfolding_purity"] for m in left)
    ax.text(.5, .85, f"{len(left)} valid assignments, min purity = {minimum_purity:.6g}",
            ha="center", transform=ax.transAxes, fontsize=6)

    ax = axes[1, 0]
    indices = np.arange(len(ordered))
    bottom = np.zeros(len(ordered))
    for field, color, label in (("polarization_x", "#56B4E9", "x"),
                                 ("polarization_y", ORANGE, "y"),
                                 ("polarization_z", BLUE, "z")):
        values = np.asarray([m[field] for m in ordered])
        ax.bar(indices, values, bottom=bottom, width=.62, color=color, label=label)
        bottom = bottom + values
    ax.plot(indices, [m["longitudinal_weight"] for m in ordered], "D", color="black", ms=3.5,
            label="Longitudinal weight")
    ax.set(xticks=indices, xticklabels=match["labels"], ylim=(0, 1.42),
           xlabel="Physically matched incoming mode", ylabel="Mass-weighted polarization",
           title=f"Polarization at {point['frequency_cm1']:g} cm" + r"$^{-1}$")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=5.8, handlelength=1.)

    original_index = max(range(len(incoming)), key=lambda i: incoming[i]["velocity_normal_m_per_s"])
    mode = incoming[original_index]
    label = match["labels"][match["incoming_order"].index(original_index)]
    vector = arrays[f"point_{point['point_id']}_left_incoming_vectors"][:, original_index]
    if len(vector) % primitive_dof:
        raise ValueError("Saved primitive dispersion and lead-vector dimensions disagree.")
    principal_cells = len(vector) // primitive_dof
    raw, display = primitive_display_vector(vector, principal_cells, mode["unfolded_phase_rad"])
    ax = axes[1, 1]
    indices = np.arange(len(display))
    ax.bar(indices - .18, display.real, width=.35, color=BLUE, label="Real part")
    ax.bar(indices + .18, display.imag, width=.35, color=ORANGE, label="Imaginary part")
    ax.axhline(0, color="black", lw=.5)
    labels = [f"{i//3 + 1}{'xyz'[i%3]}" for i in indices]
    ax.set(xticks=indices, xticklabels=labels, xlabel="Primitive atom and Cartesian component",
           ylabel="Mass-weighted vector component", title=f"Lead eigenvector {label} (fixed display phase)")
    ax.tick_params(axis="x", labelrotation=90, labelsize=5.8)
    ax.legend(frameon=False, fontsize=5.8)
    for ax, letter in zip(axes.ravel(), "abcd"):
        _panel(ax, letter)
    fig.text(.5, .025, rf"Representative slice: $q_\parallel/\pi={point['q_phase_rad'][0]/np.pi:g}$; "
             "vectors are lead modes; local labels do not track global branches", ha="center", fontsize=6)
    _save(fig, output, "figure4_velocity_unfolding_and_eigenvectors")
    plt.close(fig)
    vector_rows = [{"mode_label": label, "atom_one_based": i // 3 + 1, "component": "xyz"[i % 3],
                    "unfolded_real": float(raw[i].real), "unfolded_imag": float(raw[i].imag),
                    "display_real": float(display[i].real), "display_imag": float(display[i].imag)}
                   for i in range(len(raw))]
    write_csv(output / "representative_lead_eigenvector.csv", vector_rows)
    return {"mode_label": label, "primitive_dof": primitive_dof, "principal_cells": principal_cells,
            "primitive_vector_norm_squared": float(np.vdot(raw, raw).real),
            "display_changes": "one arbitrary global phase only; no physical amplitudes changed"}


def figure_ranking_diagnostics(output, report, modes, arrays, point, incoming, ordered, match, plt):
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.85))
    fig.subplots_adjust(left=.14, right=.975, bottom=.10, top=.94, wspace=.48, hspace=.50)
    left = [m for m in modes if m["side"] == "left" and m["role"] == "incoming"]
    ranked = sorted(left, key=lambda m: m["conductance_sample_W_per_K"], reverse=True)
    total = sum(m["conductance_sample_W_per_K"] for m in left)
    if (not np.isfinite(total) or total <= 0
            or not np.isclose(total, report["thermal"]["conductance_W_per_K"], rtol=1e-12, atol=0)):
        raise ValueError("Saved mode-sample weights do not recover the saved conductance.")
    top = ranked[:10]
    ax = axes[0, 0]
    labels = [f"{m['frequency_cm1']:g} | q{m['q_id']} | n{m['mode_id'] + 1}" for m in top]
    ax.barh(np.arange(len(top)), [m["conductance_sample_W_per_K"] * 1e12 for m in top], color=BLUE)
    ax.set(yticks=np.arange(len(top)), yticklabels=labels, xlabel="Sample contribution (pW/K)",
           title="Largest sampled contributions")
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_ylim(len(top) + .70, -.65)
    fraction = sum(m["conductance_sample_W_per_K"] for m in top) / total
    ax.text(.98, .035, f"Top {len(top)} samples carry {100*fraction:.2f}% of G",
            transform=ax.transAxes, ha="right", fontsize=6)

    ax = axes[0, 1]
    theta = np.linspace(-np.pi, np.pi, 201)
    ax.plot(np.cos(theta), np.sin(theta), color="0.7", lw=.6)
    amplitudes = arrays[f"point_{point['point_id']}_t_lr"][match["outgoing_order"], match["incoming_order"]]
    phase_defined = np.abs(amplitudes) ** 2 >= 1e-12
    ax.scatter(amplitudes.real, amplitudes.imag, c=np.arange(len(amplitudes)), cmap="viridis",
               s=19, edgecolors="black", linewidths=.3, zorder=3)
    for i, amplitude in enumerate(amplitudes):
        neighbors = amplitudes[np.abs(amplitudes - amplitude) < .15]
        dy = (8 if amplitude.imag >= np.median(neighbors.imag) else -12) if len(neighbors) > 1 else 3
        ax.annotate(f"M{i+1}", (amplitude.real, amplitude.imag), xytext=(4, dy),
                    textcoords="offset points", fontsize=6)
    ax.axhline(0, color="0.85", lw=.4)
    ax.axvline(0, color="0.85", lw=.4)
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), aspect="equal",
           xlabel=r"Re $t_{nn}$", ylabel=r"Im $t_{nn}$", title="Complex transmission amplitudes")
    ax.text(.5, .025, "Stored gauge and contact planes; phase is not invariant", ha="center",
            transform=ax.transAxes, fontsize=5.2)
    if not np.all(phase_defined):
        ax.text(.5, .09, "Phase undefined for negligible amplitudes", ha="center",
                transform=ax.transAxes, fontsize=5.2)

    ax = axes[1, 0]
    frequencies = sorted({p["frequency_cm1"] for p in report["points"]})
    omitted = 0
    for key, setting, color, label in (
            ("relative_caroli_difference", "caroli_tolerance", BLUE, "Caroli difference / limit"),
            ("flux_balance_error", "flux_tolerance", ORANGE, "Flux imbalance / limit")):
        values = np.asarray([max(p[key] for p in report["points"] if p["frequency_cm1"] == frequency)
                             / report["settings"][setting] for frequency in frequencies])
        positive = values > 0
        ax.semilogy(np.asarray(frequencies)[positive], values[positive], "o", color=color,
                    ms=2.8, label=label)
        omitted += np.count_nonzero(~positive)
    if omitted:
        ax.text(.04, .035, f"{omitted} exact-zero values omitted from log scale",
                transform=ax.transAxes, fontsize=5.2)
    ax.axhline(1, color="black", ls="--", lw=.7, label="Acceptance boundary")
    ax.set(xlabel=r"Frequency (cm$^{-1}$)", ylabel="Worst error over q / its original limit",
           title="Numerical qualification")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(.02, .40), fontsize=5.6)

    ax = axes[1, 1]
    incoming_all = [m for m in modes if m["role"] == "incoming"]
    ax.scatter([m["frequency_cm1"] for m in incoming_all], [m["transmission"] for m in incoming_all],
               s=12, facecolors="none", edgecolors=BLUE, linewidths=.6, label=r"Transmission $\tau_n$")
    ax.scatter([m["frequency_cm1"] for m in incoming_all], [m["reflection"] for m in incoming_all],
               s=12, marker="^", color=ORANGE, label=r"Reflection $\rho_n$")
    ax.set(ylim=(-.08, 1.12), xlabel=r"Frequency (cm$^{-1}$)", ylabel="Fraction of incident flux",
           title="Individual-mode transmission and reflection")
    ax.legend(frameon=False, loc="center right", fontsize=6)
    maximum_reflection = max(m["reflection"] for m in incoming_all)
    ax.text(.03, .40, f"Both incident leads; max reflected fraction = {maximum_reflection:.2e}",
            transform=ax.transAxes, fontsize=5.4)
    for ax, letter in zip(axes.ravel(), "abcd"):
        _panel(ax, letter)
    fig.text(.5, .025, f"{report['thermal']['temperature_k']:g} K; "
             "ranking counts (frequency, q, local mode) samples, with original quadrature weights; ties arbitrary",
             ha="center", fontsize=6)
    _save(fig, output, "figure5_ranking_complex_amplitudes_and_checks")
    plt.close(fig)
    ranking_rows = [{"rank": i + 1, "point_id": m["point_id"], "frequency_cm1": m["frequency_cm1"],
                     "q_id": m["q_id"], "source_mode_id": m["mode_id"],
                     "contribution_W_per_K": m["conductance_sample_W_per_K"],
                     "out_of_plane_weight": m["out_of_plane_weight"],
                     "local_band_zero_based": m["primitive_band_index_at_k"]} for i, m in enumerate(ranked)]
    write_csv(output / "ranked_quadrature_samples.csv", ranking_rows)
    write_csv(output / "representative_complex_amplitudes.csv", [
        {"mode_label": f"M{i+1}", "raw_incoming_mode_id": match["incoming_order"][i],
         "raw_outgoing_mode_id": match["outgoing_order"][i], "real_t": float(a.real),
         "imaginary_t": float(a.imag), "probability": float(abs(a)**2),
         "phase_defined": bool(phase_defined[i]),
         "phase_rad": float(np.angle(a)) if phase_defined[i] else None}
        for i, a in enumerate(amplitudes)])
    return {"left_quadrature_samples": len(left), "top_10_contribution_fraction": fraction,
            "maximum_reflected_fraction": maximum_reflection,
            "sum_sample_contributions_W_per_K": total}


CAPABILITIES = [
    ("lead_modes", "Physical Bloch lead modes and local band assignment", "figure1_mode_resolved_transmission", "b,c,e,f"),
    ("scattering", "Transmission/reflection in both directions and mode-pair probabilities", "figure2_scattering_channels", "a,b,c; also figure5d"),
    ("thermal", "Polarization-weighted spectra and cumulative sampled-window conductance", "figure3_polarization_and_thermal_weight", "a,b,c"),
    ("velocity", "Normal group velocity and propagation direction", "figure4_velocity_unfolding_and_eigenvectors", "a"),
    ("unfolding", "Principal-layer unfolding and assignment validity", "figure4_velocity_unfolding_and_eigenvectors", "b"),
    ("polarization", "Cartesian and longitudinal mass-weighted polarization", "figure4_velocity_unfolding_and_eigenvectors", "c"),
    ("lead_vectors", "Complex lead Bloch eigenvector export", "figure4_velocity_unfolding_and_eigenvectors", "d"),
    ("rankings", "Temperature-weighted quadrature-sample rankings", "figure5_ranking_complex_amplitudes_and_checks", "a"),
    ("amplitudes", "Complex scattering-amplitude export in the saved basis", "figure5_ranking_complex_amplitudes_and_checks", "b"),
    ("qualification", "Source, flux, Caroli and integrity checks", "figure5_ranking_complex_amplitudes_and_checks", "c"),
]


def generate(results: Path, publication: Path, output: Path):
    results, publication, output = map(Path, (results, publication, output))
    report, modes, arrays, spectrum = load_saved_run(results)
    if not modes or report["thermal"]["conductance_W_per_K"] <= 0:
        raise ValueError("The capability gallery requires qualified open modes and positive conductance.")
    if any(not m["unfolding_valid"] or not m["primitive_band_assignment_valid"] for m in modes):
        raise ValueError("This gallery requires validated unfolded primitive-band assignments.")
    source_report_hash, source_manifest_hash = digest(results / "report.json"), digest(results / "SHA256SUMS")
    publication_manifest_hash = verify_manifest(publication, flat=True)
    original = read_json(publication / "FIGURE_PROVENANCE.json")
    if (not isinstance(original, dict)
            or original.get("schema") != "negf.mode-analysis.publication-figures.v1"
            or original.get("status") != "passed" or original.get("new_transport_points") != 0
            or original.get("source_unchanged") is not True
            or original.get("transport_points_reused") != report["summary"]["total_points"]
            or original.get("source_report_sha256") != source_report_hash
            or original.get("source_export_manifest_sha256") != source_manifest_hash):
        raise ValueError("Publication figures do not bind the same authenticated transport run.")
    point, incoming, _, _, match = representative_channels(report, modes, arrays)
    ordered = [incoming[i] for i in match["incoming_order"]]
    if (original.get("physical_mode_association", {}).get("point_id") != point["point_id"]
            or original.get("physical_mode_association", {}).get("ordering_uses_transmission") is not False):
        raise ValueError("Prior scattering figure does not use the same physically associated point.")
    if any(len(p["q_phase_rad"]) != 1 for p in report["points"]):
        raise ValueError("This gallery layout requires one transverse phase component.")
    with np.load(publication / "lead_dispersion_background.npz", allow_pickle=False) as background:
        bands = background[f"q{point['q_id']}_frequency_cm1"]
        if bands.ndim != 2 or bands.shape[1] < 1 or not np.isfinite(bands).all():
            raise ValueError("Malformed saved lead-dispersion background.")
        primitive_dof = bands.shape[1]
    required = [f"{name}.{extension}" for name in (
        "figure1_mode_resolved_transmission", "figure2_scattering_channels", "figure3_polarization_and_thermal_weight")
        for extension in ("png", "pdf", "svg")] + ["figure2_channel_labels.csv"]
    if any(not (publication / name).is_file() for name in required):
        raise ValueError("Publication bundle is missing figures or physical channel labels.")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("figure1_mode_resolved_transmission", "figure2_scattering_channels", "figure3_polarization_and_thermal_weight"):
        for extension in ("png", "pdf", "svg"):
            shutil.copy2(publication / f"{name}.{extension}", output / f"{name}.{extension}")
    shutil.copy2(publication / "figure2_channel_labels.csv", output / "figure2_channel_labels.csv")
    plt = _style()
    vector_check = figure_velocity_vectors(output, report, modes, arrays, point, incoming, ordered,
                                           match, primitive_dof, plt)
    ranking_check = figure_ranking_diagnostics(output, report, modes, arrays, point, incoming, ordered, match, plt)
    # Re-authenticate both source bundles after plotting; no original source/output may change.
    load_saved_run(results)
    if (digest(results / "report.json") != source_report_hash
            or digest(results / "SHA256SUMS") != source_manifest_hash
            or verify_manifest(publication, flat=True) != publication_manifest_hash):
        raise RuntimeError("Source results or prior figures changed during gallery generation.")
    capability_report = {
        "schema": "negf.mode-analysis.capability-gallery.v1", "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(), "version": __version__,
        "release_status": "Experimental mode analysis for NEGFPy Harmonic",
        "capabilities": [{"id": key, "description": desc, "status": "implemented", "figure": figure + ".png", "panels": panels}
                         for key, desc, figure, panels in CAPABILITIES],
        "not_implemented": ["mode-space acceleration", "central/device scattering eigenchannels",
                            "global phonon-branch tracking or branch-integrated conductance",
                            "automatic LA/TA/ZA/acoustic/optical labels", "full 3D group-velocity vector",
                            "arbitrary heterointerface JSON workflow", "anharmonic mode analysis"],
        "source_report_sha256": source_report_hash, "source_manifest_sha256": source_manifest_hash,
        "source_publication_manifest_sha256": publication_manifest_hash,
        "plotting_script_sha256": digest(Path(__file__)), "source_results_unchanged": True,
        "transport_points_reused": report["summary"]["total_points"], "new_transport_points": 0,
        "summary": report["summary"], "thermal": report["thermal"],
        "representative_point": {key: point[key] for key in ("point_id", "frequency_cm1", "q_phase_rad")},
        "lead_eigenvector_check": vector_check, "sample_weight_check": ranking_check,
        "interpretation": ["Saved reference probabilities are reused; this gallery adds no interface-selectivity claim.",
                           f"{report['summary']['positive_frequency_nodes']} positive frequencies and "
                           f"{report['summary']['q_points']} transverse points; integral covers "
                           f"{report['thermal']['minimum_cm1']:g}–{report['thermal']['maximum_cm1']:g} cm^-1 only.",
                           "Local labels and sample ranks do not identify globally tracked phonon branches.",
                           "Complex amplitude phases depend on lead eigenvector gauge and contact planes.",
                           "Displayed eigenvector is a lead Bloch mode, not a device eigenchannel or physical driven amplitude."]}
    (output / "CAPABILITIES.json").write_text(json.dumps(capability_report, indent=2) + "\n")
    captions = f"""{report['name']} capability gallery for negf-mode-analysis {__version__}

Figures 1–3 reuse byte-identical authenticated literature-style figures from the
qualified saved calculation. Figure 1 covers modes, dispersion, local primitive
wavevectors and bidirectional transmission. Figure 2 shows one incident mode's
outcomes and a physically aligned transmission matrix. Figure 3 covers polarization,
thermal conductance density and cumulative sampled-window conductance.

Figure 4. Additional mode properties. (a) Normal group velocities for the two
incident leads at q/pi={point['q_phase_rad'][0]/np.pi:g}, colored by the polarization weight indicated on the color bar. Normal velocity is
the available component; a full 3D group-velocity vector is not implemented.
(b) Principal-layer phase ({vector_check['principal_cells']} cells) and unfolded primitive-cell phase; the two
phases refer to different cell lengths. All local band assignments shown are valid.
(c) Cartesian polarization and available longitudinal character for the {len(ordered)} matched modes
at {point['frequency_cm1']:g} cm^-1; longitudinal weight is a separate character, not an extra Cartesian
component to add to x+y+z. (d) One primitive lead Bloch eigenvector. Only its arbitrary
global display phase is fixed. Atom/component labels follow the original IFC basis.
This is not a central-device eigenchannel or a driven displacement field.

Figure 5. Contributions, complex data and checks. (a) Up to ten largest left-incident
quadrature-sample contributions at {report['thermal']['temperature_k']:g} K. Labels give frequency (cm^-1), q ID and
local mode index (one-based). Many ties differ only by roundoff; their order has no
physical significance. The ranks are not globally tracked branch conductances.
(b) Matched complex transmission amplitudes at the same representative point,
shown in the stored lead eigenvector gauge/contact-plane convention. The gray
circle has unit modulus. These phases are gauge dependent and do not establish a
gauge-invariant delay. (c) Worst Caroli and flux errors over the sampled q values,
divided by their ORIGINAL respective limits. The dashed boundary is one; exact
zeros are omitted from the logarithmic axis without replacing them by a floor.
(d) Individual incoming transmission/reflection fractions from both leads and
all sampled transverse points. Overlap is possible for a homogeneous reference.

All plots reuse {report['summary']['total_points']} qualified transport points and original probabilities. No new
transport solve, IFC rebuild, source repair or probability normalization is applied.
The sampled {report['thermal']['minimum_cm1']:g}–{report['thermal']['maximum_cm1']:g} cm^-1 window omits the zero/low-frequency interval and is
not a grid-converged total conductance. PDF/SVG and native 450-dpi PNG are provided.
"""
    (output / "CAPTIONS.txt").write_text(captions)
    (output / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file()))
    return capability_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--publication-figures", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = generate(args.results.resolve(), args.publication_figures.resolve(), args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": report["status"], "version": report["version"],
                      "capability_categories": len(report["capabilities"]),
                      "new_transport_points": report["new_transport_points"],
                      "source_results_unchanged": report["source_results_unchanged"]}, indent=2))


if __name__ == "__main__":
    main()
