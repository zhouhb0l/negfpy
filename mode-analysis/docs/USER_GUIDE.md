# Which phonons carry heat?

In homogeneous graphene, all open channels transmit nearly perfectly. Yet the
largest **individual contributions** occur at **212.5 cm⁻¹**, while the largest
**combined contribution** occurs at **425 cm⁻¹**. The worked examples below
explain the difference and show how to follow an incident mode into each exit.

## Start with the included data

Use a Python 3.11+ virtual environment. Run all commands in this guide from
the `mode-analysis` directory of the harmonic checkout.

```bash
python -m pip install -e .
python examples/quickstart.py
```

This example reads compact tables from a verified graphene calculation, ranks
the incident samples, and plots their contributions. It also checks the two-channel
model against the parent harmonic solver. A detached copy uses its analytic
solution. Neither requires external force constants. The [full calculation](#run-the-full-calculation)
recomputes the scattering matrices from external inputs.

| Question | What to read |
| --- | --- |
| Which modes enter the device? | [Figure 1](#1-open-channels) |
| Where does an incoming mode go? | [Figure 2](#2-follow-one-incident-mode) |
| Which frequencies carry heat? | [Figure 3](#3-thermal-contributions) and [the frequency sum](#group-samples-by-frequency) |
| How do I interpret direction and polarization? | [Figure 4](#4-velocity-and-polarization) |
| How reliable is the ranking? | [Figure 5](#5-ranking-and-numerical-checks) |
| What does partial transmission look like? | [Two-channel example](#mode-conversion-and-reflection) |

**Scope.** The reference run uses identical leads and center, 16 positive
frequencies and two transverse phases. Zero frequency is excluded because
unit-flux normalization is singular there. The results cover only
**106.25–1700 cm⁻¹**. The missing low-frequency interval and coarse grid
limit the interpretation to this sampled window. A converged total conductance
would require a separate grid study.

## 1. Open channels

Find **637.5 cm⁻¹** in the top row, at transverse Bloch phase **q∥/π = −0.5**.
The middle panel shows five colored left-incident points at that frequency.
Each point's color gives its transmission probability τ. All five have τ ≈ 1,
so the left panel shows a total transmittance of about **5**.

![Both transverse phases show nearly unit transmission for each open graphene mode, with the mode sum and Caroli curves overlapping.](figures/figure1_mode_resolved_transmission.png)

Gray curves show the lead dispersion. Only colored points represent evaluated
transport modes. The middle and right panels show incidence from opposite leads.
The two rows correspond to the two transverse phases.

## 2. Follow one incident mode

Find the square labeled M3 in panel a and the yellow transmitted point in
panel b. In panel c, **read down the M3 column**. Each row corresponds to
one possible outgoing right-lead mode. Nearly all the incident flux reaches
the matched M3 state. Reflection is negligible.

![At 637.5 inverse centimeters the transmission map has five bright matched entries, one per incident mode.](figures/figure2_scattering_channels.png)

| Mode | In → out | v (km/s) | P⊥ | τ |
| --- | --- | ---: | ---: | ---: |
| M1 | 1 → 3 | 3.081 | 100% | ≈ 1 |
| M2 | 2 → 2 | 5.091 | 0% | ≈ 1 |
| M3 | 3 → 1 | 14.825 | 0% | ≈ 1 |
| M4 | 4 → 0 | 8.284 | 0% | ≈ 1 |
| M5 | 0 → 4 | 3.695 | 100% | ≈ 1 |

Here v is the normal group velocity, P⊥ the out-of-plane weight and τ the
total transmission of one incident mode. The raw IDs in the table are
zero-based and local to point 10 of this run. In identical leads, the code
matches modes by unfolded phase, local band and vector overlap. That is why
**3 → 1** preserves the same physical M3 state. Solver ordering can vary.
Check `gallery/figure2_channel_labels.csv` for the IDs in your own full run.

**Try it.** In the full run's `results/mode_pairs.csv`, filter on
`point_id = 10`, `direction = left_to_right` and the input ID for M3.
The sum of the five output probabilities gives `T_sum` in the reader.
`T_same` is the matched row alone. `R_sum` adds the reflected probabilities.

## 3. Thermal contributions

Panel a shows transmission. Panel b weights it for heat transport at 300 K.
Panel c integrates that density from the first positive node using trapezoids
between adjacent frequencies. **About 88.1% of the sampled conductance lies
between 106.25 and 850 cm⁻¹.**

![The cumulative curve reaches 88.1 percent at 850 inverse centimeters, with complementary in-plane and out-of-plane contributions.](figures/figure3_polarization_and_thermal_weight.png)

| Quantity at 300 K | Graphene result |
| --- | ---: |
| Sampled conductance per transverse cell | 0.581134 nW/K |
| Out-of-plane share | 40.14% |
| In-plane share | 59.86% |

The thermal factor, quadrature weights and number of available modes all affect
the conductance. The out-of-plane share counts mass-weighted motion normal to
the sheet. It includes any mode with that character, so it cannot isolate a
single branch such as ZA.

### Group samples by frequency

Each bar sums the weighted contributions of **all left-incident modes at both
transverse phases** at one frequency. The two strongest individual samples
each contribute about **20.18 pW/K** at 212.5 cm⁻¹. At **425 cm⁻¹**, four
open modes at each phase contribute together. Their sum makes the tallest bar.

![Conductance contributions summed at each sampled frequency peak at 425 inverse centimeters.](figures/by_frequency.png)

The bars are contributions in pW/K per transverse cell. Their sum is about
581.13 pW/K. Figure 3b shows a density per unit frequency. Use interval
integration of that density to evaluate a cumulative curve at a cutoff.

## 4. Velocity and polarization

The **sign of the normal group velocity** determines propagation direction.
M1 has a negative primitive Bloch phase and a positive velocity of 3.081 km/s.
M3 travels fastest at this point and has 99.81% longitudinal character.
All five modes contribute almost equally at this point because they have
the same thermal weights and τ ≈ 1.

![Signed normal speeds, principal-layer and primitive phases, polarization weights, and the complex lead eigenvector for M3.](figures/figure4_velocity_unfolding_and_eigenvectors.png)

Panel b compares phases for a five-cell principal layer and a primitive cell.
Check `unfolding_valid` and `primitive_band_assignment_valid` in
`results/modes.csv` before using a local band index. In panel c, longitudinal
weight is a separate projection. The Cartesian components already sum to one.
Panel d shows a **lead Bloch eigenvector**. The solver does not compute
central-device transmission eigenchannels.

## 5. Ranking and numerical checks

The top ten of the 64 left-incident samples account for **30.28%** of the
sampled conductance. Each row of `results/ranked_mode_samples.csv` represents
one frequency, transverse phase and local mode. Near ties can swap order.
Figure 5a displays one-based mode numbers, while the CSV uses zero-based IDs.
Tracking a branch across the grid would require a separate analysis.

![The ten largest contributions, matched complex amplitudes, errors relative to each acceptance limit, and incident transmission and reflection.](figures/figure5_ranking_complex_amplitudes_and_checks.png)

The phases in panel b depend on the eigenvector convention and contact planes.
In panel c each error is divided by its own acceptance limit. Values must stay
below the dashed line at one. In this run the largest normalized Caroli
discrepancy was 1.24 × 10⁻⁹ (limit 10⁻⁴), and the largest flux imbalance was
1.07 × 10⁻¹⁴ (limit 10⁻⁷). The input and source audits must also pass.

## Mode conversion and reflection

Run the exact two-channel solution with no material IFC file or external solver.
The script prints the flux fractions and writes a PNG and PDF in a fresh directory.

```bash
python examples/mode_conversion.py
```

To run the wave-matching solver and compare every transmission and reflection
probability with the exact solution, use the harmonic source in the parent directory.

```bash
python examples/mode_conversion.py --harmonic-root ..
```

In this analytic model, the two leads have independent coordinates A and B.
A coupling of 0.25 in the center mixes them at ω = 1.6 in internal units.

![For incident A, 95.293 percent transmits as A, 2.325 percent transmits as B, and 2.382 percent reflects.](figures/mode_conversion.png)

**Read the first column of both panels.** Of the incoming flux, 95.293%
transmits as A and 2.325% transmits as B. Total transmission is **97.618%**.
The two reflected entries add to **2.382%**. The four entries sum to 100%
within numerical precision.

For incident column `n`, sum `abs(t_lr[:, n])**2` for transmission and
`abs(r_ll[:, n])**2` for reflection. The amplitudes are already normalized
to incident flux. An extra velocity factor or a second normalization would
give incorrect probabilities.

## Run the full calculation

The parent directory contains the verified **Harmonic 1.0.1** source.
Supply the external **graphene IFC2 archive** matching the SHA256 in
[the input template](../examples/graphene-input.json). Replace the IFC2
path below. For an independent source checkout, also change the harmonic root.

```bash
python examples/quickstart.py \
  --harmonic-root .. \
  --saved-ifc2 /path/to/ifc2.hdf5
```

Look for `passed_bounded_analysis` with **32 of 32 qualified points** in the
graphene report. The full example produces the five graphene figures,
prints the matched modes and also runs the two-channel example.

### Run each step separately

For more control, use the installed commands below from the `mode-analysis` directory
in one Bash session. Set `ifc` to your archive path.

```bash
harmonic=..
ifc=/path/to/ifc2.hdf5
input=examples/graphene-input.json
mkdir -p generated
out=$(mktemp -d generated/graphene.XXXXXXXX)

negf-mode-analysis "$input" --harmonic-root "$harmonic" \
  --saved-ifc2 "$ifc" --output-dir "$out/results"

python examples/read_graphene.py "$out/results"

negf-mode-plot --input "$input" --harmonic-root "$harmonic" \
  --saved-ifc2 "$ifc" --results "$out/results" --output-dir "$out/figures"

negf-mode-gallery --results "$out/results" \
  --publication-figures "$out/figures" --output-dir "$out/gallery"
echo "$out/gallery"
```

The reader can inspect any complete, qualified run of this graphene example
without solving again. The plot command reuses the scattering data and
evaluates the gray dispersion curves from the same IFC. The gallery reads
both verified outputs. Use PNG for viewing and PDF or SVG for publication.

### Read complex amplitudes and plot the frequency sum

With `out` from the previous block, the following example prints the
source-order transmission and reflection probabilities for point 10 and
recreates the [frequency bars](#group-samples-by-frequency).

```bash
python - "$out/results" <<'PY'
from pathlib import Path
import sys

from matplotlib.figure import Figure
from mode_analysis.publication_data import load_saved_run

results = Path(sys.argv[1])
report, modes, arrays, spectrum = load_saved_run(results)
t = arrays["point_10_t_lr"]
r = arrays["point_10_r_ll"]
print("Per-mode T", (abs(t)**2).sum(axis=0))
print("Per-mode R", (abs(r)**2).sum(axis=0))

left = [m for m in modes if m["side"] == "left" and m["role"] == "incoming"]
g = sum(m["conductance_sample_W_per_K"] for m in left)
print("Sampled nW/K per transverse cell", g * 1e9)

x = [row["frequency_cm1"] for row in spectrum]
y = [sum(m["conductance_sample_W_per_K"] for m in left
         if m["frequency_index"] == row["frequency_index"]) * 1e12
     for row in spectrum]
fig = Figure(figsize=(7, 3), layout="constrained")
ax = fig.subplots()
ax.bar(x, y, width=0.8 * (x[1] - x[0]), color="#087f82")
ax.set(xlabel="Frequency (cm⁻¹)", ylabel="Contribution (pW/K per cell)")
ax.spines[["top", "right"]].set_visible(False)
with (results.parent / "by_frequency.png").open("xb") as image:
    fig.savefig(image, format="png", dpi=200)
PY
```

The script creates `by_frequency.png` beside the results directory. It refuses
to overwrite an existing plot. Sum left-incident rows once. Adding right-incident
rows would double-count the two-terminal conductance. For degenerate modes,
compare sums over the entire group because its basis vectors can rotate.

### Troubleshooting

- **Input path error.** Paths in JSON are relative to the input file.
  Command-line overrides are relative to the working directory.
- **Hash mismatch.** Verify the selected checkout and IFC2 file. Preserve the
  original checksums. After a code change, recalculate before replotting.
- **Output already exists.** Choose a new directory for each stage. Keep the
  verified result and figure directories unchanged.
- **No ranking or incomplete calculation.** Check `results/report.json` and
  the terminal diagnostics. A qualified frequency with no open channels gives
  zero transmission. An unresolved point or failed source audit prevents a
  window integral and ranking.

See [the theory notes](THEORY.md) for the matching equations, flux conventions
and references.
