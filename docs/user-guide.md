# Harmonic NEGF user guide

## Command and files

Install the package with `python -m pip install .`, then run:

```bash
negf-harmonic input.json
```

`python -m negfpy input.json` uses the same entry point. The command returns a
nonzero exit status when an input or calculation fails. A completed run prints
its calculation type, runtime and output paths.

Use `negf-harmonic --write-template input.json` to create a configuration.
Edit the material paths, transport geometry and sampling before calculation.
One JSON file contains all run settings. IFC and geometry files are numerical
inputs referenced by that file; a second configuration or Python driver is not
required. Relative paths use the directory containing the JSON file.

## Force constants and geometry

For Phonopy, use:

```json
"ifc": {
  "reader": "phonopy",
  "path": "FORCE_CONSTANTS",
  "unitcell_poscar": "POSCAR",
  "supercell_poscar": "SPOSCAR",
  "supercell": [4, 4, 4],
  "enforce_asr": false
}
```

`FORCE_CONSTANTS` must be the full square text format, in eV/Å². The POSCAR
files supply lattice vectors in Å and atomic positions/species. Atomic masses
come from the reader's species table. The two cells must share a lattice basis
and origin, and their atoms must map consistently. Only diagonal supercell
repeats are supported. `supercell` is optional when the repeats can be inferred
from the two lattices; if provided, it must agree with them. Compact or HDF5
force-constant files and general non-diagonal supercells are not accepted.

For Quantum ESPRESSO `q2r` output, set `reader` to `qe` and `path` to the `.fc`
file. Its geometry and mass information are read from the file. The reader
retains its original unit conventions and reports the parsed metadata.

The command constructs an identical-material lead/device/lead system.
Different left, center and right IFC files are not supported by the JSON
runner. The library's model-building APIs remain available for explicit models.

`enforce_asr` defaults to `false`. If enabled, it applies the existing
translational acoustic-sum-rule correction to the self term. The report keeps
both raw and final IFC audit results and the correction magnitude. No source
file is overwritten.

## Configuration

| Section | Main settings |
| --- | --- |
| `run` | `name`, `calculation`, `output_dir`, data/plot/report switches |
| `ifc` | Reader, force constants and geometry; optional explicit correction |
| `model` | Transport axis, device length and principal-layer construction |
| `kmesh` | Transverse periodic dimensions and sampling |
| `omega` | Frequency range and grid size |
| `solver` | Surface Green function and broadening policy |
| `dos` | Surface-DOS normalization and negative-value tolerance |
| `dispersion` | Selected transverse wave vector and longitudinal band path |
| `thermal` | Transmission-table input and temperature grid |
| `fcs` | Temperature/bias sweep and uncertainty controls |

### Model

`model.transport_direction` is 1, 2 or 3 for lattice vectors a₁, a₂ or a₃.
The other axes are transverse. `n_layers` counts device principal layers.
`principal_layer_size` counts unit cells grouped along transport; set it to
`null` with `auto_principal_layer_enlargement: true` to infer a grouping from
the IFC range. The grouping must represent all relevant interactions.

`mass_mode: "ifc"` uses the physical masses. Preserve the default zero
`onsite_pinning` and avoid range-cut or symmetry controls unless an explicitly
defined model requires them. Such changes alter the model, not just runtime.

For Phonopy shortest images, the reader already divides each atom-pair
interaction among its shortest periodic images. The builder therefore skips
`infer_fc01_from_negative_dx`, `nyquist_split_half` and automatic transverse
pair completion, even when a legacy configuration enables them. Setting
`drop_nyquist_transverse` to true would remove resolved images and raises an error.

Starting with 1.0.1, `model.enforce_hermitian_fc00` selects the following
convention for these images. The library's `BuildConfig` uses the same rule.

- **True** (the non-strict default) takes the Hermitian part of the complete
  dynamical matrix. Before grouping, each coefficient becomes
  `[Phi(R) + Phi(-R)†] / 2`, including terms across layer boundaries.
  This preserves the phase of a reciprocal pair. Individual blocks at nonzero
  translations need not be Hermitian. A warning reports any adjustment.
- **False** leaves the shortest-image coefficients unchanged. The strict
  preflight defaults to this setting and rejects a request for averaging.

The report retains `ifc.audit.raw` for the original source, records the
relative Frobenius norm and largest absolute adjustment in
`ifc.phonopy_hermitian_correction` when enabled, and checks the assembled
operator against the final IFCs. Averaging cannot certify the input.
The source files remain unchanged.

For normalized two-dimensional results, set the physical
`thickness_angstrom` and `thickness_direction` explicitly. Vacuum spacing is not
automatically a material thickness. Raw transmission remains dimensionless.

### Wave-vector mesh

`kmesh.dimension` selects zero, one or two transverse periodic directions.
`nk` is the mesh size per sampled direction; `nky` and `nkz` can specify unequal
sizes. `mode: "shifted"` uses midpoint
sampling and requires even sizes; `centered` uses a periodic centered mesh.
`auto` selects the suitable convention. Do not use the endpoint-inclusive
`legacy_endpoint` mesh for new calculations because periodic endpoints repeat.

Optional `nk_low` and `low_cm1` select denser low-frequency sampling. Keep both
the mesh convention and these controls fixed when comparing runs.

### Frequency and broadening

Use `omega.fmax_cm1` or `omega.fmax_thz` to give an upper frequency in physical
units and `n_points` to select grid size. `omega.min` is in the solver's
internal frequency units. `auto_max` estimates an upper limit from sampled
IFC bands; it does not replace a frequency-range convergence check.

`surface_gf_method: "generalized_eigen_svd"` uses the established generalized
eigenvalue solver. `sancho_rubio` and the existing alternative solvers remain
available through the library.

For uniform broadening, use `eta_scheme: "fixed"` and a positive `eta_fixed`.
For a shared adaptive value at each frequency, use `adaptive_global` and a
positive `eta_values` ladder. Broadening values are in the same internal
frequency units as `omega.min`. A separate nonnegative `eta_device` can be
specified explicitly. A null or omitted value gives zero device broadening.
`min_success_fraction: 1.0` requires all transverse points to succeed.

### Conductance and current

To integrate a completed transmission table, use a separate JSON run with
`run.calculation: "thermal_conductance"` and a `thermal` block:

```json
{
  "run": {
    "name": "conductance",
    "calculation": "thermal_conductance",
    "output_dir": "generated/conductance",
    "release_preflight": false
  },
  "thermal": {
    "transmission_path": "generated/material_transmission.tsv",
    "temperature_min_k": 0.0,
    "temperature_max_k": 400.0,
    "n_temperature_points": 41
  }
}
```

The table must contain the complete transmission spectrum over the relevant
temperature range. IFC/geometry inputs are unnecessary for this integration.
`transmission_report_path` can select the originating run report instead of a
table path.

`run.calculation: "fcs"` computes transmission moments and heat-current
statistics using the same IFC/model/frequency settings. In `fcs`, select
`x: "temperature"` or `"temperature_bias"`; `y` selects `"heat_current"`,
`"heat_current_per_area"`, `"conductance"` or `"conductance_per_area"`.
The temperature grid uses `temperature_min_k`, `temperature_max_k` and
`n_points`. `temperature_mode: "fixed_delta"` with `delta_t_k` fixes the bias;
`"fixed_right"` with `temperature_right_k` fixes the right reservoir.
Uncertainty uses the explicitly selected `measurement_time_s`.

### Numerical completion checks

`run.release_preflight: true` enables the existing stricter checks for
`transmission`, `dos` and `fcs`. They require complete grids, shared broadening,
valid IFC/model audits and the established solver conditions. A failed check
raises an error; missing points are not silently presented as complete data.

The flag is not supported for `dispersion` or `thermal_conductance`; leave it
`false` for those calculations. The supplied examples leave it `false` because
their purpose is a small execution check. The report's numerical check status
does not certify material accuracy, wave-vector convergence or IFC quality.

### Output controls

The default `output_mode: "flat"` writes beneath `run.output_dir`.
`write_data`, `write_plot`, `write_report` and `write_input_snapshot` control
tables, PNGs, the report and the input snapshot. Use separate output directories
for runs you want to keep: deterministic names can replace earlier generated
files in the same directory.

`output_mode: "study"` instead writes beneath
`<studies_root>/<study>/<material>/runs/<timestamp>_<run_name>/` and appends
a `manifest.jsonl` index. All of these are generated results, separate from
source inputs.

Serial execution is the default. Optional `solver.parallel` enables independent
frequency tasks with `enabled`, `workers`, `backend` and `blas_threads`.
Thread execution is portable; process execution requires POSIX/fork.

## Output reference and units

| Output | Contents |
| --- | --- |
| `*_transmission.tsv` | `omega_qe`, `freq_thz`, `freq_cm^-1`, dimensionless `transmission` and diagnostics |
| `*_dos.tsv` | The same frequency axes and lead `surface_dos`; normalization is recorded in the report |
| `*_dispersion.tsv` | Longitudinal phase `kx` in radians, `kx_over_pi`, and each mode in internal frequency units and cm⁻¹ |
| `*_thermal_conductance.tsv` | Temperature in K, conductance in W/K and, when defined, conductance per area in W/(m² K) |
| `*_fcs.tsv` | Selected temperature/bias observable and uncertainty columns, with units in the header |
| `*_fcs_moments.npz` | Frequency-resolved transmission moments and broadening/mesh diagnostics |
| `*_eta_diag.json` / `*_fcs_diag.json` | Point-by-point numerical and completeness diagnostics |
| `*_report.json` | Inputs, hashes, geometry, IFC/operator audits, solver summary, timing and output paths |
| `*.png` | Plots of the requested observable |

The internal `omega_qe` frequency is √(Ry / (QE mass unit · bohr²)), using
the reader's mass normalization. Use the THz or cm⁻¹ columns for physical
frequency axes. Surface DOS is expressed per internal angular-frequency unit;
its optional per-mode normalization is controlled by `dos.normalize_per_mode`.
FCS heat current is in W; conductance is in W/K, with explicit per-area variants
when the geometry supplies an area.

The report records config, IFC and geometry SHA256 hashes, parsed source
metadata, requested corrections, final operator checks and the installed
package version. A source checkout also records its Git revision; an installed
wheel leaves checkout fields null. Geometry/input provenance should accompany
any shared results. Reports
can contain local paths and hostnames; review them before public distribution.

## Example calculations

From the package source directory:

```bash
negf-harmonic examples/tan/input.json
negf-harmonic examples/graphene/input.json
```

Each folder contains its own `FORCE_CONSTANTS`, `POSCAR`, `SPOSCAR` and
`input.json`. Input origins and any deterministic preparation are recorded in
`examples/input-provenance.json`. The coarse meshes, short devices and 17-point
frequency grids exercise reading, transport execution and output generation.
Graphene uses automatic principal-layer sizing because its skew-cell IFC
translations extend to six unit cells along the transport direction.
Refine them separately for scientific use.

## Limits

This package computes coherent elastic harmonic transport. It does not compute
anharmonic self-energies, phonon–phonon scattering, intrinsic bulk conductivity,
general material interfaces or non-diagonal-supercell mapping through the
JSON runner. Quantitative conclusions require appropriate IFCs, geometry,
frequency range, broadening and sampling convergence.
