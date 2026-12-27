# Aegis adaptive SCBA optimizer

Aegis solves the finite-device phonon SCBA equations at one fixed coupling.
It works with the same complete cubic vertex, signed frequency grid and
thermal contacts as the existing solvers. It chooses steps from measured
response and residuals. There are no material names, fitted frequencies,
atomic indices or imported donor solutions in its decision rules.

## Use it with a new material

Start with a valid finite-device JSON input for your device. Edit these two
entries in its existing `scba` object, retaining all other required keys.

```json
{
  "method": "aegis",
  "g": 1.0
}
```

For a cold start, omit the optional top-level `initial_self_energy` and
`reference` sections. Choose a new `run.output_dir`. Keep your original grid,
lead broadening, zero device broadening, force constants and tolerances.
Aegis never schedules changes to `g`, eta, frequency nodes or q points.
The separate fixed-retarded local-FD workflow has no SCBA iteration.

Use a build containing Aegis. To run the included Si24 example from a source
checkout in a dedicated Python environment, use

```sh
python -m pip install .
negfpp --check-input examples/silicon24/aegis.json
negfpp examples/silicon24/aegis.json
```

Replace the example path with your own file in both commands. The first
command after installation checks the schema and material hashes. The actual
solve checks the physics. The example uses 601 signed frequencies, one q
point, 10 workers and a 16 GiB numerical allocation limit. Its CPU and time
settings are examples. Allow sufficient time for contact preparation and
the full-map admission estimate on your machine.

Python users with a prebuilt grid, packed vertex, device dynamical matrices,
compact contacts, scale and `ChannelSCBAConfig` can call the same controller.

```python
from negfpp.solver import solve_from_zero

out = solve_from_zero(
    grid, vertex, dynamical, left, right,
    scale=scale, g=1.0, method="aegis", config=config,
)
if not out.result.converged:
    raise RuntimeError(out.result.failure_reason or out.result.stop_reason)
sigma = out.result.state.sigma_input
```

An explicitly requested authenticated restart remains supported. It resets
all solver history and evaluates the supplied input afresh.

## How a step is chosen

1. The first full evaluation uses zero scattering unless a guess was supplied.
   A single-q problem normally starts with two steps of
   `min(0.1, scba.mixing)`. If the first image would leave less than 80% of
   the harmonic stiffness, a short Dyson scan ranks smaller initial steps.
   For multiple q points the scan considers steps from 0.25 to 0.95 in
   increments of 0.05. It ranks stable insertions using vertex-weighted
   statistical and spectral Green functions at sampled high-response nodes.
   Sampling only affects step selection. All full maps retain every node.
2. A regularized affine DIIS fit uses up to seven accepted samples. For the
   residual F = B(Σ) − Σ, the fit uses the squared Frobenius norms of its
   retarded, statistical and half-spectral channels. One real coefficient
   vector applies to the whole field. The coefficient 1-norm is at most six.
   The initial DIIS damping is 0.8. The warm-up fraction and damping never
   change the Born coupling.
3. Multi-q solves start with a joint fit. Single-q solves add a scaled
   Green-function residual after rejection or three steps without sufficient
   improvement in the best norm. This feature uses a support Dyson update.
   If the full insertion would violate the stiffness guard, Aegis measures a
   shorter stable insertion and rescales its increment for the fit.
4. After persistent stagnation, a reduced Newton solve can use the native
   analytic derivative along the full residual and the largest statistical
   frequency pair, together with up to two recent secants. The derivative
   couples the chosen directions across the whole grid. A trust bound limits
   the correction. A poor predicted reduction falls back to DIIS. This is a
   small subspace approximation to Newton's equation.
5. At every q the Hermitian part of the full zero-frequency device stiffness
   includes both retarded contacts and the embedded input self-energy.
   The contact-dressed harmonic matrix must be positive definite. The input
   must exceed 2% of this matrix in the generalized eigenvalue sense.
   This conservative guard may exclude a physical solution near instability.
   A proposal that risks crossing the bound is shortened. The optimizer also
   shortens extrapolations toward a convex step until both contour positivity
   tests pass. The full native checks still apply. No eigenvalue clipping,
   projection of a completed map, or adjustment of the leads is performed.
6. After warm-up, growth above 1.5 times the previous selected residual norm
   rejects a trial, including a rollback. Warm-up permits up to twice the
   preceding norm. A rejected step clears history and reduces damping.
   Repeated rollback rejections halve the step from the same evaluated input.
   Every completed trial still consumes a map. A full-map physical error
   stops the calculation.

## Read the result

Require `converged: true` in `report.json`. Each of the three unmixed
self-energy ratios (retarded, lesser, greater) and three power ratios
(contact balance, collision power, full balance) must be at most one at
the **same evaluated input**. Use `sigma_input_evaluated` in `fields.h5`.
The raw Born image is a different field. A saved field or a small mixed
update alone gives no evidence of convergence. A rejected latest checkpoint
can differ from the selected anchor. Treat a bounded stop as unresolved.

- `iterations.jsonl` contains per-trial measurements, decisions and physical checks.
- `convergence.csv` lists the six ratios for every completed map.
- `aegis.json` records scan scores when a scan runs, the support Dyson count,
  tangent attempts, damping, stiffness, and selection history. A generalized
  stiffness of one denotes the harmonic reference. A negative image margin
  describes an unevaluated candidate and can trigger shortening.
- `max_evaluations` includes rejected full trials. Analytic tangent work is
  separate and capped at the smaller of 12 and one third of that budget,
  rounded down. Fitting depth is reduced to fit `max_bytes`. At least two
  history slots are required. Insufficient extra space or work for tangents
  disables Newton. The plan excludes external caller data and library scratch.
  The time limit admits work prospectively and does not interrupt an active
  kernel.

A fixed point on a supplied grid does not establish convergence with respect
to quadrature, momentum, device size or lead broadening. Check those
separately before interpreting a transport prediction.
