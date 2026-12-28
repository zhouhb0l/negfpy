"""Static, exportable analysis figures with explicit sampled-window labels."""
from __future__ import annotations
import numpy as np
from matplotlib import rc_context


@rc_context()
def make_plots(output, cfg, modes, spectrum, points, arrays, physical_frequencies, thermal_weights):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180, "figure.constrained_layout.use": True})
    name = cfg["run"]["name"]
    complete = (bool(points) and bool(spectrum)
                and all(p.get("qualified") is True for p in points)
                and all(s.get("qualified") is True for s in spectrum))
    qualification = "bounded qualified run" if complete else "UNQUALIFIED / incomplete run"
    incoming = [m for m in modes if m["side"] == "left" and m["role"] == "incoming" and m["qualified"]]
    unfolded_incoming = [m for m in incoming if m["unfolding_valid"]]
    qids = sorted(set(m["q_id"] for m in unfolded_incoming))
    if qids:
        fig, axes = plt.subplots(1, len(qids), figsize=(max(7, 4.2 * len(qids)), 4), squeeze=False, sharey=True)
        scatter = None
        for ax, qid in zip(axes[0], qids):
            records = [m for m in unfolded_incoming if m["q_id"] == qid]
            scatter = ax.scatter([m["unfolded_phase_rad"] / np.pi for m in records],
                                 [m["frequency_cm1"] for m in records],
                                 c=[m["transmission"] for m in records], cmap="viridis", vmin=0, vmax=1,
                                 s=28, linewidths=.2, edgecolors="black")
            q_label = ", ".join(f"{value / np.pi:.3f}" for value in records[0]["q_phase_rad"])
            ax.set(xlabel=r"Unfolded longitudinal phase / $\pi$",
                   title=rf"q{qid}: transverse phase / $\pi$ = ({q_label})")
        axes[0, 0].set_ylabel(r"Frequency (cm$^{-1}$)")
        fig.colorbar(scatter, ax=axes.ravel().tolist(), label="Incoming mode transmission")
        fig.suptitle(f"{name}: physical lead modes; {qualification}")
        fig.savefig(output / "lead_modes.png")
        plt.close(fig)
    freq = np.array([s["frequency_cm1"] for s in spectrum])
    total = np.array([s["modal_left"] if s["qualified"] else np.nan for s in spectrum])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(freq, total, "o-", label="Physical modes, real axis")
    axes[0].plot(freq, [s["caroli_diagnostic_eta"] for s in spectrum], "--", label="Caroli, diagnostic eta")
    axes[0].plot(freq, [s["caroli_original_eta"] for s in spectrum], ":", label="Caroli, original input eta")
    axes[0].set(xlabel=r"Frequency (cm$^{-1}$)", ylabel="Transmission")
    axes[0].legend(fontsize=8)
    two_d = cfg["analysis"].get("two_dimensional", False)
    field = "out_of_plane_weighted" if two_d else "longitudinal_weighted"
    part = np.array([s[field] if s["qualified"] else np.nan for s in spectrum])
    axes[1].plot(freq, part, "o-", label="Out-of-plane weight" if two_d else "Longitudinal weight")
    unassigned = np.array([s["longitudinal_unassigned"] if s["qualified"] else np.nan for s in spectrum])
    axes[1].plot(freq, total - part - (0 if two_d else unassigned), "s-", label="In-plane weight" if two_d else "Transverse resolved weight")
    if not two_d and np.any(unassigned > 0):
        axes[1].plot(freq, unassigned, ":", label="Unassigned wavevector")
    axes[1].set(xlabel=r"Frequency (cm$^{-1}$)", ylabel="Polarization-weighted transmission")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{name}: mode sum and polarization character; {qualification}")
    fig.savefig(output / "transmission_and_polarization.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    from .thermal import cumulative_integral
    if complete:
        ax.plot(freq, cumulative_integral(physical_frequencies, thermal_weights * total) * 1e9, "o-", label="All modes")
        ax.plot(freq, cumulative_integral(physical_frequencies, thermal_weights * part) * 1e9, "s-", label="Out-of-plane weighted" if two_d else "Longitudinal weighted")
        ax.legend(fontsize=8)
    else:
        ax.text(.5, .5, "Sampled-window conductance unavailable\nUnqualified or missing frequency/q results",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel=r"Upper frequency (cm$^{-1}$)", ylabel="Cumulative sampled-window conductance (nW/K)",
           title=f"{name}: {cfg['analysis']['temperature_k']:g} K; {qualification}")
    ax.text(.5, -.18, "Positive sampled window only; per transverse cell", ha="center", transform=ax.transAxes, fontsize=8)
    fig.savefig(output / "cumulative_conductance.png")
    plt.close(fig)
    eligible = [p for p in points if p["qualified"] and arrays[f"point_{p['point_id']}_t_lr"].size]
    if eligible:
        chosen = max(eligible, key=lambda p: arrays[f"point_{p['point_id']}_t_lr"].shape[1])
        probabilities = abs(arrays[f"point_{chosen['point_id']}_t_lr"]) ** 2
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(probabilities, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set(xlabel="Incoming left mode index", ylabel="Outgoing right mode index",
               title=f"{name}: {chosen['frequency_cm1']:.1f} cm$^{{-1}}$, q{chosen['q_id']}\n{qualification}")
        ax.text(.5, -.18, "Local mode indices; degenerate member labels are basis dependent",
                ha="center", transform=ax.transAxes, fontsize=8)
        fig.colorbar(im, ax=ax, label="Mode-to-mode transmission probability")
        fig.savefig(output / "mode_conversion.png")
        plt.close(fig)
