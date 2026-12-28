# Phonon lead-mode analysis

Identify which phonons transmit, where their flux goes and how much each
incident mode contributes to harmonic thermal conductance. This optional
extension for [NEGFPy Harmonic](../README.md) keeps the solver and its
existing command unchanged.

[Illustrated user guide](docs/USER_GUIDE.md) · [Theory and references](docs/THEORY.md) · [Example data](examples/README.md)

![A graphene incident mode, its outgoing probabilities and the physically matched transmission matrix](docs/figures/figure2_scattering_channels.png)

**Read one column at a time.** At 637.5 cm⁻¹ the five left-incident modes of
this homogeneous graphene example transmit almost perfectly. The bright M3
entry is the outgoing state that matches incident M3. The two-channel example
below shows what happens when a coupling converts part of the flux.

## Try it

In a Python 3.11+ virtual environment, start at the top of the harmonic checkout.

```bash
cd mode-analysis
python -m pip install -e .
python examples/quickstart.py
```

The command prints a new output directory under `generated/`. It computes
300 K thermal weights from the included graphene mode tables, checks the
mode sums and writes `ranked_samples.csv` and `by_frequency.png`. It also
runs a small two-channel scattering calculation with the parent harmonic
source and checks both probability matrices against their analytic solution.
No external graphene input is needed for this walkthrough.

| Check | Expected result |
| --- | --- |
| Graphene sampling | 64 left-incident samples over 16 positive frequencies and two transverse phases |
| Sampled conductance per transverse cell | 0.581134 nW/K for 106.25–1700 cm⁻¹ |
| Out-of-plane contribution | 40.14% |
| Largest single sample / largest frequency sum | 212.5 cm⁻¹ / 425 cm⁻¹ |
| Incoming A in the two-channel model | 95.293% transmitted as A, 2.325% transmitted as B, 2.382% reflected |

The grid omits the lowest frequencies and is too coarse for a converged
total conductance. The model describes physical propagating lead modes.
Its local mode labels cannot track branches between points or identify
eigenchannels inside the device.

## Recalculate graphene from force constants

Use the original, complete-image IFC2 archive matching the SHA256 in
[the input file](examples/graphene-input.json). The archive stays external.
The text Phonopy example in the parent project uses different data.

```bash
python examples/quickstart.py --saved-ifc2 /path/to/ifc2.hdf5
```

This path solves the complete lead matching problem and compares the mode
sum against the independent Caroli result. Only a fully qualified run
proceeds to the five-figure gallery. See the [step-by-step commands](docs/USER_GUIDE.md#run-each-step-separately)
for `negf-mode-analysis`, `negf-mode-plot` and `negf-mode-gallery`. The
[Python example](examples/read_graphene.py) verifies a saved result before
reading amplitudes and reconstructing the matched channels.

The extension can also run outside the parent repository. Without a harmonic
checkout, the quickstart uses the same graphene tables and the exact analytic
conversion solution. Supply `--harmonic-root` for numerical scattering. The
source and provenance must match one of the verified snapshots described in
[the example notes](examples/README.md).

## Test

From this directory, with the parent harmonic checkout present, run

```bash
python -m pip install -e ".[test]"
python -m pytest -q -W error
```

For a detached source distribution pass `--harmonic-root /path/to/harmonic`
to pytest. Tests cover current conservation, material and input guards,
mode conversion, evanescent states, thermal weights, saved-data verification
and plotting. No private force constants are needed.
