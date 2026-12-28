# NEGFPy Harmonic

NEGFPy Harmonic 1.0.1 calculates coherent harmonic phonon transport through a
device connected to two semi-infinite periodic leads. A run needs one JSON
configuration and the force-constant and crystal-geometry files named in it.

The command reads the inputs, builds the transport model and writes numerical
results, plots and a JSON report. No material-specific Python driver is needed.

**Upgrading from 1.0.0** — Recompute Phonopy spectra and derived conductance
if your calculation used the affected image processing. See the
[model conventions](docs/user-guide.md#model) and [changelog](CHANGELOG.md).
The harmonic distribution uses the `negfpy` import name. Install it in a
separate environment from other distributions that provide this name.

## Phonon lead modes

The optional [mode-analysis extension](mode-analysis/README.md) calculates
transmission, reflection and thermal contributions for individual phonon
modes. Its [illustrated guide](mode-analysis/docs/USER_GUIDE.md) walks through
a graphene example and a two-channel scattering calculation. The quickstart
uses included numerical tables and the harmonic source in this checkout.

## Install

Use Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate with `.venv\Scripts\activate` instead. NumPy, SciPy and
Matplotlib are the runtime dependencies.

The supplied examples were checked with Python 3.12.8. Exact runtime versions
are recorded in [requirements-tested.txt](requirements-tested.txt); use
`python -m pip install -c requirements-tested.txt .` to select those versions.

## Run

```bash
negf-harmonic input.json
```

The equivalent module command is `python -m negfpy input.json`.
`negf-harmonic --input input.json` is also accepted. All relative input and
output paths are resolved from the JSON file's directory.

Two supplied examples exercise the same command with TaN and graphene inputs:

```bash
negf-harmonic examples/tan/input.json
negf-harmonic examples/graphene/input.json
```

These small meshes and frequency grids demonstrate ordinary use. They do not
establish material or transport convergence. See
[the example input provenance](examples/input-provenance.json).

## Inputs

For Phonopy inputs, place a full text `FORCE_CONSTANTS`, the unit-cell `POSCAR`
and the supercell `SPOSCAR` alongside the JSON, or give their paths in it:

```json
{
  "run": {
    "name": "material",
    "calculation": "transmission",
    "output_dir": "generated",
    "write_plot": true
  },
  "ifc": {
    "reader": "phonopy",
    "path": "FORCE_CONSTANTS",
    "unitcell_poscar": "POSCAR",
    "supercell_poscar": "SPOSCAR",
    "enforce_asr": false
  },
  "model": {
    "transport_direction": 1,
    "n_layers": 3,
    "principal_layer_size": null,
    "auto_principal_layer_enlargement": true
  },
  "kmesh": {"dimension": 2, "mode": "shifted", "nk": 2},
  "omega": {
    "min": 0.0,
    "fmax_cm1": 650.0,
    "n_points": 17,
    "auto_max": false
  },
  "solver": {
    "surface_gf_method": "generalized_eigen_svd",
    "eta_scheme": "fixed",
    "eta_fixed": 0.00001,
    "min_success_fraction": 1.0
  }
}
```

Choose the frequency range, sampling and device length for the material.
The Phonopy reader uses the existing force-constant mapping and does not
require the Phonopy Python package. Quantum ESPRESSO `q2r` `.fc` files are also
supported with `"reader": "qe"` and `"path": "material.fc"`.

## Results and capabilities

| Calculation | Main results |
| --- | --- |
| `transmission` | Frequency-resolved dimensionless transmission; optional transmission per area |
| `dos` | Lead surface density of states |
| `dispersion` | Lead phonon bands along the transport direction at a selected transverse wave vector |
| `thermal_conductance` | Landauer conductance versus temperature from an existing transmission table |
| `fcs` | Harmonic heat-current moments and their uncertainty, or conductance inferred from a temperature bias |

For a transmission run named `material`, the standard files are:

- `material_transmission.tsv`: frequency columns in internal units, THz and
  cm⁻¹, transmission and numerical diagnostics.
- `material_transmission.png`: the spectrum; an additional per-area plot is
  written when the geometry defines the normalization.
- `material_transmission_eta_diag.json`: broadening and wave-vector diagnostics.
- `material_transmission_report.json`: resolved inputs, model size, checks,
  timing, source/input provenance and output locations.
- `input.json`: the configuration used for the run.

See the [user guide](docs/user-guide.md) for settings, units, geometry limits
and the output reference.

## Scope

The JSON runner uses the same periodic material for both leads and the device.
It supports diagonal supercells with consistent unit-cell/supercell geometry.
Transport is harmonic, coherent and elastic. Phonon–phonon scattering and
anharmonic self-energies are outside this package.

Force constants are preserved as supplied. Optional acoustic-sum-rule
correction must be requested explicitly and is recorded in the report.
Numerical completion checks do not establish IFC quality or physical
convergence; refine the model and sampling for quantitative applications.
