# Harmonic calculation conventions

NEGFPy Harmonic uses mass-normalized force constants, retarded Green functions
and semi-infinite periodic leads. The selected surface Green-function method,
frequency broadening, wave-vector mesh and transport geometry are part of the
calculation and are recorded in each run report.

The command and configuration contract are documented in
[the user guide](docs/user-guide.md). The distribution version is 1.0.1; the
Python import namespace is `negfpy`.

The harmonic solver, IFC mapping, geometry audits and numerical guards originate
from the existing NEGFPy code identified in `SOURCE_PROVENANCE.json`. That file
records the selected source revision and file hashes. Keep input data provenance
with the calculation; the supplied examples have their own provenance record.

Do not silently alter force constants, masses, model operators, broadening
policies, solver guards or acceptance thresholds to make a calculation pass.
Use explicit input controls and retain their values and diagnostics. Preserved
scientific sources, earlier releases and independent research calculations
remain separate from this harmonic distribution.

The TaN and graphene examples use coarse, bounded settings to check input,
execution and output behavior. They are not converged material benchmarks or a
new scientific certification. General interfaces, anharmonic transport and
phonon–phonon interaction are outside this distribution's scope.
