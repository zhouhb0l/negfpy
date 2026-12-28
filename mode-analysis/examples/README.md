# Example inputs and provenance

The example is an identical-lead graphene calculation with three central
principal layers, five primitive cells per principal layer and equal
transverse weights at q∥/π = ±0.5. Of 17 linearly spaced input nodes,
the 16 positive nodes are evaluated. Zero is excluded because unit-flux
normalization is singular. All 32 evaluated points and the source audits
passed in the reference calculation.

- [graphene-modes.csv](graphene-modes.csv) contains the 64 left-incident
  records. The frequency index joins to the spectrum. The transverse ID,
  frequency index and mode ID together identify a sample. The probabilities
  are already normalized to incident flux.
- [graphene-spectrum.csv](graphene-spectrum.csv) contains the q-averaged
  transmission and out-of-plane weighted sums, including closed frequencies.
  The quickstart checks the sums before integrating. Both CSVs retain the
  numerical precision of the validated output.
- [graphene-input.json](graphene-input.json) specifies the original archive
  SHA256 and numerical settings. Supply the archive path with `--saved-ifc2`.
  Do not substitute a different IFC file or change its hash to pass the check.
  In particular, the parent text graphene data fail the strict Hermiticity
  check for this analysis and yield no accepted mode conductance.
- [mode_conversion.py](mode_conversion.py) implements the analytic
  two-coordinate example in the [physics tests](../tests/test_scattering_physics.py).
  With `--harmonic-root ..` it also runs the numerical solver and compares
  each matrix entry in the physical A/B basis.

The original reference tables and figures came from NEGFPy Harmonic 1.0.0.
The complete-image calculation was checked again with the harmonic source
in this repository at tag `negfpy-harmonic-v1.0.1`. This input uses explicit
image coefficients, independent of the Phonopy shortest-image change in
1.0.1. The [source check](../mode_analysis/reference.py) pairs the SHA256
of the sorted Python source manifest with the SHA256 of the matching
`SOURCE_PROVENANCE.json`. An incompatible pair fails before solver import.

To regenerate the compact tables, read a qualified result with
`load_saved_run` as in [the reader](read_graphene.py). Select `side=left`
and `role=incoming` from the mode records and keep the columns listed in the
mode CSV header. For the spectrum, retain all rows and the columns in the
spectrum header. No smoothing or rescaling is applied. The five main figures
come from the gallery, the conversion matrices from the two-coordinate
example and the frequency bars from the sum of quadrature contributions.
