# Changelog

## 1.0.1

This patch fixes an error in the construction of harmonic transport models
from Phonopy force constants. Recompute affected spectra and any conductance
or heat-current results derived from them. There is no universal scale factor.

- Preserve shortest-image weights through principal-layer grouping and
  transverse Fourier summation. Skip redundant Nyquist splitting and inference.
- For these inputs, `enforce_hermitian_fc00: true` now pairs opposite translations
  across the full dynamical matrix. Set it to `false` to preserve raw coefficients.
  The run report records the correction and the original IFC audit separately.
- At 178.42973127 cm⁻¹, the TaN x-direction regression with a shifted 12 × 12
  mesh gives T ≈ 1.72222220, consistent with 248 forward modes across 144
  wave vectors. Version 1.0.0 gave 1.23610569 at this frequency.
- The Green-function solver, broadening defaults, conductance integral and
  strict preflight thresholds are unchanged.

Install the wheel in a separate Python 3.11+ environment with
`python -m pip install negfpy_harmonic-1.0.1-py3-none-any.whl`.
The source archive includes TaN and graphene examples and tests.
Run `negf-harmonic examples/tan/check_178.json` from the unpacked source
directory to reproduce the single-frequency check.

## 1.0.0

- Standalone harmonic phonon NEGF distribution using the established NEGFPy
  harmonic solver, IFC mapping and model construction.
- Direct `negf-harmonic input.json` and `python -m negfpy input.json` commands.
- One JSON configuration for model, sampling, solver, output and Phonopy
  force-constant/unit-cell/supercell paths; Quantum ESPRESSO IFC reading retained.
- Documented numerical tables, plots, diagnostics and run reports.
- TaN and graphene examples with explicit input provenance and coarse settings.
