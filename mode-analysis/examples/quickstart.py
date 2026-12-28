"""Reweight included graphene modes or run a fresh calculation from a saved IFC2."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from matplotlib.figure import Figure

from mode_analysis.thermal import conductance_weight, trapezoid_node_weights

EXAMPLES = Path(__file__).resolve().parent
ROOT = EXAMPLES.parent


def demo(output):
    """Sum one incidence direction, retaining zero-channel frequency nodes."""
    spectrum = np.genfromtxt(
        EXAMPLES / "graphene-spectrum.csv", delimiter=",", names=True
    )
    modes = np.genfromtxt(
        EXAMPLES / "graphene-modes.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    x = spectrum["frequency_cm1"]
    i = modes["frequency_index"]
    np.testing.assert_array_equal(spectrum["frequency_index"], np.arange(len(x)))
    np.testing.assert_allclose(
        modes["transmission"] + modes["reflection"], 1, rtol=0, atol=1e-7
    )
    tau = modes["transmission"] * modes["q_weight"]
    perp = modes["out_of_plane_weight"]
    for weights, field in [(tau, "modal_left"), (tau * perp, "out_of_plane_weighted")]:
        np.testing.assert_allclose(
            np.bincount(i, weights=weights, minlength=len(x)),
            spectrum[field],
            rtol=1e-10,
            atol=1e-13,
        )

    # Convert cm^-1 to rad/s before integrating. Each tau already contains flux.
    omega = x * (2 * np.pi * 29979245800.0)
    g = tau * (conductance_weight(omega, 300.0) * trapezoid_node_weights(omega))[i]
    by_frequency = np.bincount(i, weights=g, minlength=len(x))
    np.testing.assert_allclose(g.sum(), 5.811338795800661e-10, rtol=1e-9, atol=0)
    with (output / "ranked_samples.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frequency_cm1", "q_id", "mode_id", "contribution_W_per_K"])
        for j in np.argsort(-g, kind="stable"):
            writer.writerow([x[i[j]], modes["q_id"][j], modes["mode_id"][j], g[j]])

    fig = Figure(figsize=(7, 3), layout="constrained")
    ax = fig.subplots()
    ax.bar(x, by_frequency * 1e12, width=0.8 * (x[1] - x[0]), color="#087f82")
    ax.set(xlabel="Frequency (cm⁻¹)", ylabel="Contribution (pW/K per cell)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "by_frequency.png", dpi=200)
    print(f"Graphene reference data, {len(g)} left-incident samples at 300 K")
    print(f"{x[0]:g}–{x[-1]:g} cm⁻¹: {g.sum()*1e9:.6f} nW/K per transverse cell")
    print(f"Out-of-plane share: {np.dot(g, perp)/g.sum():.2%}")
    print(
        f"Largest sample at {x[i[g.argmax()]]:g} cm⁻¹, "
        f"largest frequency sum at {x[by_frequency.argmax()]:g} cm⁻¹"
    )


def solve(output, harmonic, archive):
    from mode_analysis import cli, gallery, publication

    config = EXAMPLES / "graphene-input.json"
    results, figures = output / "results", output / "figures"
    status = cli.main(
        [
            str(config),
            "--harmonic-root",
            str(harmonic),
            "--saved-ifc2",
            str(archive),
            "--output-dir",
            str(results),
        ]
    )
    if status:
        raise SystemExit(status)
    subprocess.run([sys.executable, EXAMPLES / "read_graphene.py", results], check=True)
    publication.make_publication_figures(
        config_path=config,
        harmonic_root=harmonic,
        saved_archive_override=archive,
        results=results,
        output=figures,
    )
    gallery.generate(results, figures, output / "gallery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harmonic-root", type=Path, help="Verified NEGFPy Harmonic checkout"
    )
    parser.add_argument(
        "--saved-ifc2", type=Path, help="Recalculate using the original graphene IFC2"
    )
    parser.add_argument("--output-dir", type=Path, help="New directory, created once")
    args = parser.parse_args()
    harmonic = args.harmonic_root
    if harmonic is None and (ROOT.parent / "src/negfpy/core/negf.py").is_file():
        harmonic = ROOT.parent
    if harmonic is not None:
        harmonic = harmonic.resolve()
    if args.saved_ifc2 and harmonic is None:
        parser.error("A fresh calculation requires --harmonic-root.")
    if args.output_dir is None:
        base = ROOT / "generated"
        base.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="graphene-", dir=base))
    else:
        output = args.output_dir.resolve()
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            parser.error("Output already exists. Choose a new directory.")
    print(f"Output: {output}", flush=True)
    if args.saved_ifc2:
        solve(output, harmonic, args.saved_ifc2.resolve())
    else:
        demo(output)
    conversion = [
        sys.executable,
        EXAMPLES / "mode_conversion.py",
        "--output-dir",
        output / "conversion",
    ]
    if harmonic is not None:
        conversion.extend(["--harmonic-root", harmonic])
    subprocess.run(conversion, check=True)


if __name__ == "__main__":
    main()
