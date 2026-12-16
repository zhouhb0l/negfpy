# Harmonic examples

Run these commands from the repository root after installation:

```sh
negf-harmonic examples/tan/input.json
negf-harmonic examples/graphene/input.json
```

Each folder contains one JSON configuration, the supplied harmonic
`FORCE_CONSTANTS`, a unit-cell `POSCAR`, and the corresponding supercell
`SPOSCAR`. The original TaN study supplied only its supercell structure;
its unit cell was derived from that structure using the declared 4x4x4 repeats.
File hashes and this derivation are recorded in `input-provenance.json`.

The commands write transmission data, a plot, a JSON report, and a snapshot
of the JSON input below `generated/tan` and `generated/graphene` in the repository. Output paths
are resolved relative to each input JSON; `../../generated/tan` and
`../../generated/graphene` therefore select these folders. The inputs
use 17 frequencies and complete coarse transverse meshes (2x2 for TaN,
2x1 for graphene), with three principal layers in the device. They exercise
installation and output behavior without a convergence study.

`release_preflight` is false in these examples because the supplied IFCs and
coarse grids are demonstration inputs. The solver still requires every
requested wavevector to succeed, uses one fixed lead regulator, and retains
all force-constant terms. The reports expose the input and operator audit
results. See the user guide for the audit and convergence requirements for
scientific results.

## TaN regression at one frequency

Run `negf-harmonic examples/tan/check_178.json` to check the 1.0.1 fix with
the original x-direction model, shifted 12 × 12 transverse mesh and 30 device
layers. In `generated/tan_x_178/tan_x_178_transmission.tsv`, the dimensionless
transmission at 178.42973127 cm⁻¹ should be about 1.72222220. The input has
one positive frequency and a zero endpoint. Use it only for this test.
It cannot locate the maximum of the spectrum or give a thermal conductance.
