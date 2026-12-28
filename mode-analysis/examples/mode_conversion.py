"""Plot exact two-channel probabilities and optionally check the harmonic solver."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ONSITE = np.array([2.3, 3.1])
FORWARD = np.array([-1.0, -0.7])
OMEGA, MIXING = 1.6, 0.25


def analytic_probabilities():
    """Invert the two-channel contact matrix with diagonal iΓ and coupling −M."""
    gamma = np.sqrt(4 * FORWARD**2 - (OMEGA**2 - ONSITE) ** 2)
    product = np.prod(gamma)
    denominator = (product + MIXING**2) ** 2
    converted = product * MIXING**2 / denominator
    transmitted = product**2 / denominator
    reflected = MIXING**4 / denominator
    t = np.array([[transmitted, converted], [converted, transmitted]])
    r = np.array([[reflected, converted], [converted, reflected]])
    return t, r


def coordinate_order(records):
    """In these diagonal leads, each propagating state is purely A or B."""
    weights = np.abs([m["vector"] for m in records]) ** 2
    order = np.argsort(weights.argmax(axis=1))
    np.testing.assert_allclose(weights[order], np.eye(2), atol=1e-12)
    return order


def calculate(harmonic_root=None):
    """Return transmission and reflection in A/B order, using the solver if supplied."""
    expected_t, expected_r = analytic_probabilities()
    if harmonic_root is None:
        return expected_t, expected_r

    sys.path.insert(0, str(ROOT))
    from mode_analysis.reference import verify_reference

    verify_reference(Path(harmonic_root))
    from negfpy.core.types import Device1D, LeadBlocks
    from mode_analysis.scattering import analyze_point

    # A and B propagate independently in both leads. Only the center mixes them.
    onsite = np.diag(ONSITE).astype(complex)
    lead = LeadBlocks(onsite, np.diag(FORWARD).astype(complex))
    device = Device1D([onsite + np.array([[0, MIXING], [MIXING, 0]])], [])
    result = analyze_point(OMEGA, device, lead, lead, eta=1e-10, eta_device=0.0)
    if not result["valid"]:
        raise RuntimeError(result["diagnostics"]["failure_code"])

    incident = coordinate_order(result["left_incoming"])
    transmitted = coordinate_order(result["right_outgoing"])
    reflected = coordinate_order(result["left_outgoing"])
    t = result["probability_lr"][np.ix_(transmitted, incident)]
    r = result["probability_ll"][np.ix_(reflected, incident)]
    np.testing.assert_allclose((t + r).sum(axis=0), 1, atol=1e-7, rtol=0)
    reference = result["diagnostics"]["caroli_reference"]["total_left_to_right"]
    np.testing.assert_allclose(t.sum(), reference, atol=2e-6, rtol=0)
    np.testing.assert_allclose(t, expected_t, atol=1e-10, rtol=0)
    np.testing.assert_allclose(r, expected_r, atol=1e-10, rtol=0)
    return t, r


def plot(t, r, output):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local/matplotlib"))
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.6, 3.3), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, data, title in zip(axes, (t, r), ("Transmission", "Reflection")):
        image = ax.imshow(data, cmap="viridis", vmin=0, vmax=1, interpolation="none")
        ax.set_title(title, weight="bold", pad=10)
        ax.set_xticks([0, 1], ["A", "B"])
        ax.set_yticks([0, 1], ["A", "B"])
        ax.set(xlabel="Incoming mode", ylabel="Outgoing mode")
        for (row, col), value in np.ndenumerate(data):
            ax.text(
                col,
                row,
                f"{value:.3%}",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if value < 0.5 else "#172335",
            )
    fig.colorbar(image, ax=axes, label="Fraction of incident flux", shrink=0.84)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"mode_conversion.{ext}", dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harmonic-root",
        type=Path,
        help="Check the selected solver against the exact solution",
    )
    parser.add_argument("--output-dir", type=Path, help="New directory for the plots")
    args = parser.parse_args()
    t, r = calculate(args.harmonic_root)
    print(
        "Solver matched the analytic matrices."
        if args.harmonic_root
        else "Analytic solution."
    )
    output = args.output_dir
    if output is None:
        (ROOT / "generated").mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="conversion.", dir=ROOT / "generated"))
    else:
        output.mkdir(parents=True, exist_ok=False)
    plot(t, r, output)
    print(
        f"Incident A: A → A {t[0, 0]:.3%}, A → B {t[1, 0]:.3%}, "
        f"total reflection {r[:, 0].sum():.3%}"
    )
    print(output / "mode_conversion.png")


if __name__ == "__main__":
    main()
