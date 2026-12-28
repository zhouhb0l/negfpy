"""Literature-style figures from authenticated, already evaluated mode data.

Only the thin lead-dispersion background is newly evaluated: small Hermitian
Bloch eigenproblems on the identical IFC. No new transmission points, smoothing,
branch tracking, model repair, or change to saved probabilities is introduced.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .adapter import sha256, source_identity
from .config import parse_json, validate_config
from .reference import verify_reference
from .publication_data import load_saved_run, representative_channels, verify_manifest
from .thermal import conductance_weight, cumulative_integral


BLUE = "#0072B2"
ORANGE = "#D55E00"


def primitive_operator(blocks, phase: float, principal_cells: int, primitive_dof: int):
    """Exact primitive Bloch restriction of the complete principal-layer model."""
    d00, d01, d10 = map(np.asarray, blocks)
    p = principal_cells
    if (isinstance(p, bool) or not isinstance(p, int) or p < 1
            or isinstance(primitive_dof, bool) or not isinstance(primitive_dof, int) or primitive_dof < 1
            or not np.isfinite(phase)
            or any(d.shape != (p*primitive_dof, p*primitive_dof)
                   or not np.isfinite(d).all() for d in (d00, d01, d10))):
        raise ValueError("Finite complete principal-layer blocks and integer grouping are required.")
    expansion = np.kron(np.exp(1j * phase * np.arange(p))[:, None] / np.sqrt(p),
                        np.eye(primitive_dof))
    grouped = d00 + d01 * np.exp(1j * p * phase) + d10 * np.exp(-1j * p * phase)
    primitive = expansion.conj().T @ grouped @ expansion
    scale = max(np.linalg.norm(primitive), np.finfo(float).tiny)
    if np.linalg.norm(primitive - primitive.conj().T) / scale > 1e-10:
        raise ValueError("Lead dispersion operator is non-Hermitian; no repair is permitted.")
    residual = np.linalg.norm(grouped @ expansion - expansion @ primitive)
    if residual / max(np.linalg.norm(grouped), np.finfo(float).tiny) > 1e-8:
        raise ValueError("Principal-layer restriction does not define a pure primitive Bloch sector.")
    return primitive


def dispersion_background(model, q_records, n_phase=161):
    from negfpy.modeling import qe_omega_to_cm1
    if isinstance(n_phase, bool) or not isinstance(n_phase, int) or not 17 <= n_phase <= 201:
        raise ValueError("Dispersion display is bounded to 17–201 phase samples per q.")
    phases = np.linspace(-np.pi, np.pi, n_phase)
    backgrounds = {}
    for qid, q in sorted(q_records.items()):
        blocks = model.left.blocks(tuple(q) or None)
        values = []
        for phase in phases:
            primitive = primitive_operator(blocks, phase, model.principal_cells,
                                           model.primitive_atoms * 3)
            eigenvalues = np.linalg.eigvalsh(primitive)
            if np.any(eigenvalues < 0):
                raise ValueError("Negative lead dispersion eigenvalue; the backdrop is not repaired.")
            values.append(qe_omega_to_cm1(np.sqrt(eigenvalues)))
        backgrounds[qid] = {"phase_rad": phases.copy(), "frequency_cm1": np.asarray(values),
                            "q_phase_rad": list(q)}
    return backgrounds


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        family = "Arial"
    except ValueError:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "figure.constrained_layout.use": False, "figure.autolayout": False,
        "font.family": family, "font.size": 7, "axes.labelsize": 7,
        "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6, "axes.linewidth": .65, "lines.linewidth": .9,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 450,
    })
    return plt


def _panel(ax, letter):
    ax.text(-.17, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=8,
            ha="left", va="bottom", clip_on=False)


def _save(fig, output, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{suffix}", dpi=450, facecolor="white")


def _band_axes(ax, background, maximum):
    for frequency in background["frequency_cm1"].T:
        ax.plot(background["phase_rad"] / np.pi, frequency, color="0.78", lw=.45, zorder=1)
    ax.set(xlim=(-1, 1), ylim=(0, maximum), xticks=(-1, 0, 1),
           xlabel=r"Longitudinal primitive Bloch phase / $\pi$")


def figure_mode_overview(output, report, modes, backgrounds, plt):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    qids = sorted(backgrounds)
    nrows = len(qids)
    maximum = float(report["thermal"]["maximum_cm1"])
    fig = plt.figure(figsize=(7.15, 2.4 * nrows + .35))
    gs = fig.add_gridspec(nrows, 3, left=.075, right=.91, bottom=.10, top=.93,
                          wspace=.22, hspace=.35, width_ratios=(.7, 1.2, 1.2))
    norm = Normalize(0, 1, clip=False)
    for row, qid in enumerate(qids):
        points = sorted((p for p in report["points"] if p["q_id"] == qid),
                        key=lambda p: p["frequency_cm1"])
        spectrum = fig.add_subplot(gs[row, 0])
        spectrum.plot([p["physical_total_left"] for p in points],
                      [p["frequency_cm1"] for p in points], "o-", color="black",
                      ms=2.5, label="Mode sum")
        spectrum.plot([p["caroli_diagnostic_eta"] for p in points],
                      [p["frequency_cm1"] for p in points], "o", color=ORANGE,
                      mfc="none", mew=.65, ms=3.5, label="Caroli")
        spectrum.set(ylim=(0, maximum), xlim=(0, max(p["physical_total_left"] for p in points) + .7),
                     xlabel=r"Transmittance, $\mathcal{T}$", ylabel=r"Frequency (cm$^{-1}$)")
        q = backgrounds[qid]["q_phase_rad"]
        qtext = ", ".join(f"{value / np.pi:g}" for value in q)
        spectrum.set_title(rf"$q_\parallel/\pi = {qtext}$", pad=6)
        if row == 0:
            spectrum.legend(frameon=False, loc="upper right", handlelength=1.5)
        _panel(spectrum, chr(ord("a") + row * 3))
        for col, side in ((1, "left"), (2, "right")):
            ax = fig.add_subplot(gs[row, col], sharey=spectrum)
            _band_axes(ax, backgrounds[qid], maximum)
            selected = [m for m in modes if m["side"] == side and m["role"] == "incoming"
                        and m["q_id"] == qid]
            ax.scatter([m["unfolded_phase_rad"] / np.pi for m in selected],
                       [m["frequency_cm1"] for m in selected],
                       c=[m["transmission"] for m in selected], cmap="viridis", norm=norm,
                       s=13, edgecolors="black", linewidths=.25, zorder=3)
            ax.tick_params(labelleft=False)
            ax.set_title(f"{side.capitalize()}-incident lead modes", pad=6)
            _panel(ax, chr(ord("a") + row * 3 + col))
    color_ax = fig.add_axes([.927, .22, .015, .56])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=color_ax, ticks=[0, .5, 1])
    cb.set_label(r"Mode transmission, $\tau_n$")
    fig.text(.5, .012, "Gray curves: same-IFC lead dispersion   •   Colored points: evaluated transport modes",
             ha="center", fontsize=6)
    _save(fig, output, "figure1_mode_resolved_transmission")
    plt.close(fig)


def figure_scattering(output, report, modes, arrays, backgrounds, plt):
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    chosen, incoming, transmitted, reflected, alignment = representative_channels(report, modes, arrays)
    pid = chosen["point_id"]
    columns, rows = alignment["incoming_order"], alignment["outgoing_order"]
    probability = np.abs(arrays[f"point_{pid}_t_lr"]) ** 2
    ordered = probability[np.ix_(rows, columns)]
    # An explicit physical selection: the fastest normal-velocity incident mode.
    incident = max(range(len(incoming)), key=lambda i: incoming[i]["velocity_normal_m_per_s"])
    incident_label = f"M{list(columns).index(incident) + 1}"
    maximum = report["thermal"]["maximum_cm1"]
    annotation_offset = (.165 if chosen["frequency_cm1"] < .75 * maximum else -.165) * maximum
    norm = Normalize(0, 1, clip=False)
    fig = plt.figure(figsize=(7.15, 3.15))
    gs = fig.add_gridspec(1, 3, left=.075, right=.97, bottom=.18, top=.755,
                          wspace=.42, width_ratios=(1, 1, .95))
    for col, role_records, values, title in (
            (0, reflected, np.abs(arrays[f"point_{pid}_r_ll"][:, incident]) ** 2, "Reflected modes"),
            (1, transmitted, probability[:, incident], "Transmitted modes")):
        ax = fig.add_subplot(gs[0, col])
        _band_axes(ax, backgrounds[chosen["q_id"]], report["thermal"]["maximum_cm1"])
        ax.axhline(chosen["frequency_cm1"], color="0.5", ls="--", lw=.6, zorder=1)
        ax.scatter([m["unfolded_phase_rad"] / np.pi for m in role_records],
                   [m["frequency_cm1"] for m in role_records], c=values,
                   cmap="viridis", norm=norm, s=22, edgecolors="black", linewidths=.3, zorder=3)
        ax.set_title(title, pad=6)
        _panel(ax, chr(ord("a") + col))
        if col == 0:
            ax.set_ylabel(r"Frequency (cm$^{-1}$)")
            origin = (incoming[incident]["unfolded_phase_rad"] / np.pi, chosen["frequency_cm1"])
            ax.plot(*origin, marker="s", color="black", mfc="white", ms=4, zorder=5)
            ax.annotate(f"Incident {incident_label}", xy=origin, xytext=(-.92, origin[1] + annotation_offset),
                        fontsize=6, arrowprops={"arrowstyle": "-", "lw": .6}, zorder=6)
        else:
            ax.tick_params(labelleft=False)
            best = int(np.argmax(values))
            xy = (transmitted[best]["unfolded_phase_rad"] / np.pi, chosen["frequency_cm1"])
            ax.annotate(f"P = {values[best]:.3f}", xy=xy, xytext=(-.85, xy[1] + annotation_offset),
                        fontsize=6, arrowprops={"arrowstyle": "-", "lw": .6})
    matrix_ax = fig.add_subplot(gs[0, 2])
    matrix_ax.imshow(ordered, origin="lower", cmap="viridis", norm=norm, interpolation="nearest")
    ticks = np.arange(len(columns))
    labels = [f"M{i + 1}" for i in ticks]
    matrix_ax.set(xticks=ticks, yticks=ticks, xticklabels=labels, yticklabels=labels,
                  xlabel="Incoming left mode", ylabel="Outgoing right mode")
    matrix_ax.set_title("Physical mode-pair map", pad=6)
    _panel(matrix_ax, "c")
    color_ax = fig.add_axes([.22, .90, .56, .025])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=color_ax,
                      orientation="horizontal", ticks=[0, .5, 1])
    cb.set_label(r"Scattering probability, $P_{mn}$", labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    fig.text(.5, .035, rf"$\tilde\nu={chosen['frequency_cm1']:g}$ cm$^{{-1}}$, "
             rf"$q_\parallel/\pi={chosen['q_phase_rad'][0]/np.pi:g}$; "
             "M labels identify matched Bloch states", ha="center", fontsize=6)
    _save(fig, output, "figure2_scattering_channels")
    plt.close(fig)
    table = []
    for mi, (ci, ri) in enumerate(zip(columns, rows)):
        mode = incoming[ci]
        table.append({"label": f"M{mi+1}", "point_id": pid,
                      "incoming_mode_id": incoming[ci]["mode_id"],
                      "outgoing_mode_id": transmitted[ri]["mode_id"],
                      "phase_over_pi": mode["unfolded_phase_rad"] / np.pi,
                      "local_band_zero_based": mode["primitive_band_index_at_k"],
                      "out_of_plane_weight": mode["out_of_plane_weight"],
                      "longitudinal_weight": mode["longitudinal_weight"],
                      "normal_velocity_m_per_s": mode["velocity_normal_m_per_s"],
                      "matched_probability": probability[ri, ci],
                      "squared_vector_overlap": alignment["overlaps"][mi]})
    with (output / "figure2_channel_labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return {"point_id": pid, "incident_mode_label": incident_label,
            "minimum_squared_overlap": float(min(alignment["overlaps"])),
            "maximum_phase_residual": float(max(alignment["phase_residuals"])),
            "minimum_matched_probability": float(np.diag(ordered).min()),
            "maximum_unmatched_probability": float(np.max(ordered[~np.eye(len(ordered), dtype=bool)], initial=0)),
            "ordering_uses_transmission": False}


def figure_thermal(output, report, spectrum, plt):
    from matplotlib.ticker import MaxNLocator
    frequency = np.asarray([float(row["frequency_cm1"]) for row in spectrum])
    total = np.asarray([float(row["modal_left"]) for row in spectrum])
    outplane = np.asarray([float(row["out_of_plane_weighted"]) for row in spectrum])
    # c in cm/s: omega(rad/s) = 2*pi*c*frequency(cm^-1).
    jacobian = 2 * np.pi * 29979245800.
    omega = frequency * jacobian
    thermal = conductance_weight(omega, report["thermal"]["temperature_k"])
    if report["settings"].get("two_dimensional") is True:
        components = [(total, "All", "black", "o"), (outplane, "Out-of-plane", BLUE, "s"),
                      (total - outplane, "In-plane", ORANGE, "^")]
    else:
        longitudinal = np.asarray([float(row["longitudinal_weighted"]) for row in spectrum])
        unassigned = np.asarray([float(row["longitudinal_unassigned"]) for row in spectrum])
        components = [(total, "All", "black", "o"), (longitudinal, "Longitudinal", BLUE, "s"),
                      (total-longitudinal-unassigned, "Transverse resolved", ORANGE, "^")]
        if np.any(unassigned > 0):
            components.append((unassigned, "Unassigned wavevector", "0.5", "x"))
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55))
    fig.subplots_adjust(left=.08, right=.985, bottom=.22, top=.91, wspace=.53)
    calculated_integral = cumulative_integral(omega, thermal * total)[-1]
    reference_integral = report["thermal"]["conductance_W_per_K"]
    if (not np.isfinite(reference_integral) or reference_integral <= 0
            or not np.isclose(calculated_integral, reference_integral, rtol=1e-12, atol=0)):
        raise ValueError("Saved conductance and plotted interval integral disagree.")
    for values, label, color, marker in components:
        options = dict(color=color, marker=marker, ms=2.5, mew=.5, mfc="white", label=label)
        axes[0].plot(frequency, values, **options)
        axes[1].plot(frequency, thermal * values * jacobian * 1e12, **options)
        axes[2].plot(frequency, cumulative_integral(omega, thermal * values)
                     / reference_integral * 100, **options)
    axes[0].set_ylabel("Polarization-weighted transmittance")
    axes[1].set_ylabel(r"$dG/d\tilde\nu$ (pW K$^{-1}$ / cm$^{-1}$)")
    axes[2].set_ylabel("Cumulative sampled-window G (%)")
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.4)
    for ax, letter in zip(axes, "abc"):
        ax.set(xlim=(frequency[0], frequency[-1]), xlabel=r"Frequency (cm$^{-1}$)")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
        _panel(ax, letter)
    axes[2].set_ylim(0, 105)
    fig.text(.5, .025, f"{report['thermal']['temperature_k']:g} K; "
             f"{frequency[0]:g}–{frequency[-1]:g} cm$^{{-1}}$ sampled window, per transverse cell; "
             f"{report['summary']['q_points']} q points", ha="center", fontsize=6)
    _save(fig, output, "figure3_polarization_and_thermal_weight")
    plt.close(fig)
    return {"plotted_interval_conductance_W_per_K": float(calculated_integral),
            "original_report_conductance_W_per_K": float(reference_integral)}


def _verify_analysis_sources(sources):
    """Regeneration requires the evaluated package, never arbitrary file reads."""
    from .runner import analysis_identity
    if sources != analysis_identity():
        raise ValueError("Changed, legacy or unsafe analysis source list. Regenerate the transport run.")


def make_publication_figures(*, config_path: Path, results: Path, output: Path, harmonic_root: Path,
                             saved_archive_override: Path | None = None):
    report, modes, arrays, spectrum = load_saved_run(results)
    results_hash = verify_manifest(results)
    payload = config_path.read_bytes()
    cfg = parse_json(payload)
    validate_config(cfg)
    if hashlib.sha256(payload).hexdigest() != report["provenance"]["analysis_input_sha256"]:
        raise ValueError("Plot input must be the authenticated original analysis JSON.")
    if "saved_image_ifc2" not in cfg:
        raise ValueError("The literature-style prototype currently requires complete-image IFC2 inputs.")
    source_before = verify_reference(harmonic_root)
    if source_before != report["provenance"]["harmonic_source"]:
        raise ValueError("Harmonic reference no longer matches the evaluated run.")
    _verify_analysis_sources(report["provenance"]["analysis_sources"])
    from .image_adapter import load_image_model
    spec = cfg["saved_image_ifc2"]
    if spec["sha256"] != report["provenance"].get("inputs", {}).get("saved_image_ifc2", {}).get("sha256"):
        raise ValueError("Plot IFC2 does not match the evaluated source provenance.")
    archive = (saved_archive_override or (config_path.parent / spec["path"])).resolve()
    model = load_image_model(harmonic_root, archive, cfg, expected_sha256=spec["sha256"])
    q_records = {p["q_id"]: p["q_phase_rad"] for p in report["points"]}
    if len(q_records) > 4 or len(report["points"]) > 64:
        raise ValueError("Figure generation is limited to the existing bounded material checks.")
    if any(len(q) != 1 for q in q_records.values()):
        raise ValueError("This figure layout requires one periodic transverse phase component.")
    if (not modes or not np.isfinite(report["thermal"]["conductance_W_per_K"])
            or report["thermal"]["conductance_W_per_K"] <= 0):
        raise ValueError("A positive qualified sampled-window conductance is required for these figures.")
    if not all(m["qualified"] and m["unfolding_valid"] and m["primitive_band_assignment_valid"] for m in modes):
        raise ValueError("Unqualified or ambiguous modes cannot be plotted as assigned primitive bands.")
    backgrounds = dispersion_background(model, q_records)
    plt = _style()
    output.mkdir(parents=True, exist_ok=False)
    figure_mode_overview(output, report, modes, backgrounds, plt)
    matching = figure_scattering(output, report, modes, arrays, backgrounds, plt)
    thermal = figure_thermal(output, report, spectrum, plt)
    np.savez_compressed(output / "lead_dispersion_background.npz", **{
        f"q{qid}_{key}": np.asarray(value)
        for qid, background in backgrounds.items() for key, value in background.items()})
    _verify_analysis_sources(report["provenance"]["analysis_sources"])
    unchanged = (sha256(config_path) == report["provenance"]["analysis_input_sha256"]
                 and source_identity(harmonic_root) == source_before and sha256(archive) == spec["sha256"]
                 and verify_manifest(results) == results_hash)
    if not unchanged:
        raise RuntimeError("Source changed during figure generation; figures remain unqualified.")
    receipt = {"schema": "negf.mode-analysis.publication-figures.v1", "status": "passed",
        "source_report_sha256": sha256(results / "report.json"),
        "source_export_manifest_sha256": sha256(results / "SHA256SUMS"),
        "transport_points_reused": len(report["points"]), "new_transport_points": 0,
        "display_dispersion_samples_per_q": 161, "dispersion_q_points": len(q_records),
        "dispersion_method": "exact same-IFC primitive Bloch restriction; no interpolation of transmission",
        "source_unchanged": unchanged, "physical_mode_association": matching, "thermal_check": thermal,
        "figure_style": {"font": plt.rcParams["font.family"][0], "png_dpi": 450, "vector_formats": ["PDF", "SVG"],
                         "probability_color_limits": [0, 1], "transport_smoothing": False},
        "literature_design": [
            {"doi": "10.1063/1.5048234", "figure": "6: transmittance beside mode-colored dispersion"},
            {"doi": "10.1103/PhysRevB.98.195301", "figure": "4: selected incident mode and outgoing probabilities"},
            {"doi": "10.1103/PhysRevB.96.104310", "figure": "3: cumulative thermal conductance"}],
        "scope": f"Homogeneous bulk validation ({report['name']}); "
            f"{report['summary']['positive_frequency_nodes']} positive frequency nodes/"
            f"{report['summary']['q_points']} q; sampled window only.",
        "plot_sources": {p.name: sha256(p) for p in [Path(__file__),
            Path(__file__).with_name("publication_data.py"),
            Path(__file__).with_name("cli.py")]}}
    (output / "FIGURE_PROVENANCE.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n"
        for p in sorted(output.iterdir()) if p.is_file()))
    return receipt
