"""Read a qualified graphene run and reconstruct Figure 2 from complex amplitudes."""

import argparse
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Completed analysis directory")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mode_analysis.publication_data import load_saved_run, representative_channels

    report, modes, arrays, _ = load_saved_run(args.results)
    point, incoming, _, _, match = representative_channels(report, modes, arrays)
    pid = point["point_id"]
    print(
        f"Point {pid} at {point['frequency_cm1']:.2f} cm^-1, "
        f"q/pi = {point['q_phase_rad'][0] / np.pi:+.2f}"
    )

    # One incoming mode per column. The right lead can use a different order.
    cols, rows = match["incoming_order"], match["outgoing_order"]
    transmission = abs(arrays[f"point_{pid}_t_lr"][np.ix_(rows, cols)]) ** 2
    reflection = abs(arrays[f"point_{pid}_r_ll"][:, cols]) ** 2
    tau = transmission.sum(axis=0)
    rho = reflection.sum(axis=0)
    np.testing.assert_allclose(tau + rho, 1, atol=1e-7, rtol=0)

    print("Mode   in -> out   v (km/s)    P_out     T_same      T_sum       R_sum")
    for i, label in enumerate(match["labels"]):
        m = incoming[cols[i]]
        print(
            f"{label:4}   {cols[i]:2} -> {rows[i]:2}    "
            f"{m['velocity_normal_m_per_s'] / 1000:8.3f}  "
            f"{m['out_of_plane_weight']:7.1%}   {transmission[i, i]:8.6f}   "
            f"{tau[i]:8.6f}    {rho[i]:.2e}"
        )

    # Each stored sample already includes its frequency and transverse weights.
    left = [m for m in modes if m["side"] == "left" and m["role"] == "incoming"]
    weights = np.array([m["conductance_sample_W_per_K"] for m in left])
    thermal = report["thermal"]
    np.testing.assert_allclose(weights.sum(), thermal["conductance_W_per_K"], rtol=1e-9)
    if weights.sum() <= 0:
        raise ValueError("The sampled conductance must be positive to quote a share.")
    share = weights @ [m["out_of_plane_weight"] for m in left] / weights.sum()
    print(
        f"{len(left)} incident samples at {thermal['temperature_k']:g} K, "
        f"{thermal['minimum_cm1']:g} to {thermal['maximum_cm1']:g} cm^-1"
    )
    print(
        f"Sampled G = {weights.sum() * 1e9:.6f} nW/K per transverse cell, "
        f"out-of-plane share = {share:.2%}"
    )


if __name__ == "__main__":
    main()
