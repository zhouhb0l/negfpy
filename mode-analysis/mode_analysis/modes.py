"""Real-frequency physical Bloch modes of a mass-weighted periodic lead.

The selected harmonic dynamical blocks are used unchanged.  A homogeneous
generalized quadratic pencil avoids inversion of a possibly singular hopping
block.  Strictly decaying solutions are represented by a Schur invariant
subspace, including nilpotent/zero-root solutions, rather than a pseudoinverse
of individual eigenvectors.  Propagating channels use the Hermitian bond-current
form and are resolved within degenerate Bloch-factor subspaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import eig, eigh, ordqz, svd


class ModeAnalysisError(RuntimeError):
    """An explicitly unresolved physical-mode calculation."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(detail)


@dataclass(frozen=True)
class LeadMode:
    """A cell-normalized mass-weighted physical mode, in increasing layers."""

    vector: np.ndarray
    bloch_factor: complex
    phase: float
    velocity_per_cell: float
    flux: float
    direction: int
    degeneracy_group: int
    mode_index: int
    residual: float
    unit_circle_deviation: float

    @property
    def phase_per_cell(self) -> float:
        return self.phase

    def record(self, *, orientation: int = 1) -> dict[str, Any]:
        """Return metadata, optionally reversing the outward lead coordinate."""
        if orientation not in (-1, 1):
            raise ValueError("Lead orientation must be +1 or -1.")
        phase = float(np.angle(self.bloch_factor) * orientation)
        return {
            "mode_index": self.mode_index,
            "bloch_factor": complex(np.exp(1j * phase)),
            "phase_per_cell": phase,
            "phase": phase,
            "velocity_per_cell": orientation * self.velocity_per_cell,
            "direction": orientation * self.direction,
            "degeneracy_group": self.degeneracy_group,
            "vector": self.vector.copy(),
            "flux_magnitude": abs(self.flux),
            "qep_residual": self.residual,
            "unit_circle_deviation": self.unit_circle_deviation,
        }


@dataclass
class LeadModes:
    omega: float
    propagating: list[LeadMode]
    diagnostics: dict[str, Any]
    valid: bool
    evanescent_surface: np.ndarray = field(repr=False)
    evanescent_next: np.ndarray = field(repr=False)
    dimension: int = 0

    @property
    def incoming(self) -> list[LeadMode]:
        return [m for m in self.propagating if m.direction < 0]

    @property
    def outgoing(self) -> list[LeadMode]:
        return [m for m in self.propagating if m.direction > 0]

    def tail_basis(self, flux_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, int]:
        """Surface/next-layer matrices for all modes outgoing towards +layers.

        First columns span strictly decaying solutions.  Remaining columns are
        physical propagating modes normalized to the same positive bond flux.
        ``flux_scale`` is a common scalar rescaling of all dynamical blocks,
        used only as numerical conditioning when solving a full junction.
        """
        if not self.valid:
            raise ModeAnalysisError("invalid_lead_modes", str(self.diagnostics))
        if not np.isfinite(flux_scale) or flux_scale <= 0:
            raise ValueError("flux_scale must be finite and positive.")
        modes = self.outgoing
        if modes:
            p0 = np.column_stack([m.vector / np.sqrt(abs(m.flux) / flux_scale) for m in modes])
            p1 = p0 * np.asarray([m.bloch_factor for m in modes])[None, :]
        else:
            p0 = np.empty((self.dimension, 0), dtype=complex)
            p1 = p0.copy()
        u0 = np.column_stack((self.evanescent_surface, p0))
        u1 = np.column_stack((self.evanescent_next, p1))
        if u0.shape[1] != self.dimension:
            raise ModeAnalysisError(
                "incomplete_outgoing_subspace",
                f"Expected {self.dimension} outgoing tail coordinates, found {u0.shape[1]}.",
            )
        return u0, u1, self.evanescent_surface.shape[1]


def _norm(a: np.ndarray) -> float:
    return float(np.linalg.norm(a, ord=2))


def _groups(values: np.ndarray, tolerance: float) -> list[list[int]]:
    """Connected components on nearly equal Bloch factors, independent of order."""
    remaining = set(range(len(values)))
    groups: list[list[int]] = []
    while remaining:
        first = min(remaining, key=lambda i: (float(np.angle(values[i])), i))
        remaining.remove(first)
        group, frontier = [first], [first]
        while frontier:
            i = frontier.pop()
            close = [j for j in remaining if abs(values[j] - values[i]) <= tolerance]
            for j in close:
                remaining.remove(j)
                group.append(j)
                frontier.append(j)
        groups.append(group)
    return groups


def lead_modes(
    omega: float,
    d00: np.ndarray,
    d01: np.ndarray,
    d10: np.ndarray | None = None,
    *,
    unit_circle_tol: float = 1e-7,
    degeneracy_tol: float = 1e-7,
    flux_rtol: float = 1e-9,
    residual_tol: float = 1e-7,
) -> LeadModes:
    """Resolve physical lead modes and the complete outgoing tail subspace.

    Recurrence: ``d10*u[j-1] + d00*u[j] + d01*u[j+1] = omega**2*u[j]``.
    ``velocity_per_cell`` is d(omega)/d(theta), theta=k*principal_cell_length.
    Multiply it by the physical principal-cell length for a physical velocity.
    The zero-frequency/band-edge limit is intentionally unresolved rather than
    divided by a vanishing velocity.  Numerical failure returns ``valid=False``
    with a reason; malformed inputs raise ``ValueError``.
    """
    omega = float(omega)
    d00 = np.asarray(d00, dtype=np.complex128)
    d01 = np.asarray(d01, dtype=np.complex128)
    d10 = d01.conj().T.copy() if d10 is None else np.asarray(d10, dtype=np.complex128)
    if d00.ndim != 2 or d00.shape[0] == 0 or d00.shape[0] != d00.shape[1] or d01.shape != d00.shape or d10.shape != d00.shape:
        raise ValueError("Lead d00, d01, d10 must be equally sized square matrices.")
    if not np.isfinite(omega) or omega < 0 or not all(np.all(np.isfinite(x)) for x in (d00, d01, d10)):
        raise ValueError("Finite lead matrices and a finite nonnegative frequency are required.")
    tolerances = np.asarray([unit_circle_tol, degeneracy_tol, flux_rtol, residual_tol], dtype=float)
    if not np.all(np.isfinite(tolerances)) or np.any(tolerances <= 0):
        raise ValueError("Mode tolerances must be finite and positive.")
    n = len(d00)
    empty = np.empty((n, 0), dtype=complex)
    omega_squared = omega * omega
    operator_scale = max(_norm(d00), _norm(d01), _norm(d10), np.finfo(float).tiny)
    if not np.isfinite(omega_squared) or not np.isfinite(operator_scale):
        raise ValueError("Lead frequency squared and operator scale must be representable and finite.")
    scale = max(operator_scale, omega_squared)
    diagnostics: dict[str, Any] = {
        "method": "homogeneous-qep-and-ordered-qz",
        "dimension": n,
        "dynamical_scale": scale,
        "lead_operator_scale": operator_scale,
        "hopping_rank": int(np.linalg.matrix_rank(d01 / scale)),
        # A frequency far outside the bands must not hide an invalid operator.
        # Keep QEP conditioning separate from model Hermiticity qualification.
        "onsite_hermiticity_residual": _norm(d00 - d00.conj().T) / operator_scale,
        "hopping_adjoint_residual": _norm(d10 - d01.conj().T) / operator_scale,
        "unit_circle_tolerance": unit_circle_tol,
        "degeneracy_tolerance": degeneracy_tol,
        "flux_relative_tolerance": flux_rtol,
        "qep_residual_tolerance": residual_tol,
    }

    def fail(code: str, detail: str, modes: list[LeadMode] | None = None) -> LeadModes:
        diagnostics.update(failure_code=code, failure_detail=detail)
        return LeadModes(omega, modes or [], diagnostics, False, empty.copy(), empty.copy(), n)

    if diagnostics["onsite_hermiticity_residual"] > residual_tol or diagnostics["hopping_adjoint_residual"] > residual_tol:
        return fail("nonhermitian_lead", "Physical flux modes require Hermitian onsite and adjoint reverse hopping.")
    if omega == 0:
        return fail("zero_frequency_threshold", "Unit-flux channels at exactly zero frequency require a limiting calculation.")

    # Algebraic scalar conditioning only: no matrix entries or force constants
    # are fitted, projected, made positive, or otherwise repaired.
    onsite = d00 / scale - (omega_squared / scale) * np.eye(n)
    forward, reverse = d01 / scale, d10 / scale
    ident, zero = np.eye(n, dtype=complex), np.zeros((n, n), dtype=complex)
    pa = np.block([[-onsite, -reverse], [ident, zero]])
    pb = np.block([[forward, zero], [zero, ident]])
    try:
        homogeneous, eigenvectors = eig(pa, pb, homogeneous_eigvals=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        return fail("qep_failure", str(exc))
    alpha, beta = homogeneous
    if not np.all(np.isfinite(homogeneous)) or not np.all(np.isfinite(eigenvectors)):
        return fail("nonfinite_qep", "The generalized lead eigensolve produced nonfinite data.")
    pair_norm = np.abs(alpha) + np.abs(beta)
    pencil_epsilon = 128 * np.finfo(float).eps * max(n, 1)
    indeterminate = pair_norm < pencil_epsilon
    beta_zero = np.abs(beta) <= pencil_epsilon * np.maximum(pair_norm, np.finfo(float).tiny)
    finite = ~beta_zero & ~indeterminate
    lambdas = np.full(2 * n, np.inf + 0j)
    lambdas[finite] = alpha[finite] / beta[finite]
    diagnostics.update(
        infinite_root_count=int(np.count_nonzero(beta_zero & ~indeterminate)),
        zero_root_count=int(np.count_nonzero(finite & (np.abs(lambdas) < pencil_epsilon))),
        indeterminate_root_count=int(np.count_nonzero(indeterminate)),
    )
    if np.any(indeterminate):
        return fail("singular_pencil", "The lead pencil is singular, for example an uncoupled flat mode at this frequency.")
    on_circle = finite & (np.abs(np.abs(lambdas) - 1.0) <= unit_circle_tol)
    indices = np.flatnonzero(on_circle)
    circle_values = lambdas[indices]
    diagnostics["unit_circle_root_count"] = int(len(indices))
    propagating: list[LeadMode] = []
    threshold_count = 0
    group_diagnostics = []
    for group_number, group in enumerate(_groups(circle_values, degeneracy_tol)):
        original_indices = indices[group]
        vectors = eigenvectors[n:, original_indices]
        q, singular, _ = svd(vectors, full_matrices=False, check_finite=False)
        rank = int(np.count_nonzero(singular > max(singular[0] * 1e-9, np.finfo(float).tiny)))
        if rank != len(group):
            return fail("defective_unit_circle_root", "A unit-circle root has an incomplete eigenvector basis (typically a band edge).")
        q = q[:, :rank]
        # Unit-circle phase is the physical real wave vector.  Its original
        # deviation and the residual after degeneracy resolution are retained.
        factor = complex(np.exp(1j * np.angle(np.mean(circle_values[group]))))
        bond = d01 * factor
        current = 1j * (bond - bond.conj().T)
        if not np.all(np.isfinite(current)):
            return fail("nonfinite_flux", "The lead bond-current form is not numerically representable.")
        fluxes, rotation = eigh(q.conj().T @ current @ q, check_finite=False)
        resolved = q @ rotation
        group_diagnostics.append({"group": group_number, "multiplicity": rank})
        for j, flux in enumerate(fluxes):
            vector = resolved[:, j]
            # Deterministic phase for reproducible metadata, not a physical
            # normalization change: Euclidean norm stays one.
            pivot = int(np.argmax(np.abs(vector)))
            vector = vector * np.exp(-1j * np.angle(vector[pivot]))
            numerator = (onsite + forward * factor + reverse / factor) @ vector
            residual = float(np.linalg.norm(numerator) / 4)
            if not np.isfinite(residual) or residual > residual_tol:
                return fail("propagating_mode_residual", f"Resolved physical-mode residual {residual:g} exceeds {residual_tol:g}.")
            if abs(float(flux)) <= flux_rtol * scale:
                threshold_count += 1
                continue
            velocity = float(flux) / (2 * omega)
            if not np.isfinite(flux) or not np.isfinite(velocity):
                return fail("nonfinite_flux", "Physical lead flux or velocity is nonfinite.")
            propagating.append(LeadMode(
                vector=vector,
                bloch_factor=factor,
                phase=float(np.angle(factor)),
                velocity_per_cell=velocity,
                flux=float(flux),
                direction=1 if flux > 0 else -1,
                degeneracy_group=group_number,
                mode_index=len(propagating),
                residual=residual,
                unit_circle_deviation=float(np.max(np.abs(np.abs(circle_values[group]) - 1))),
            ))
    diagnostics["degenerate_groups"] = group_diagnostics
    diagnostics["threshold_root_count"] = threshold_count
    if threshold_count:
        return fail("zero_velocity_threshold", "A unit-circle mode has unresolved zero flux at a band edge or flat branch.", propagating)

    # QZ gives the whole decaying invariant subspace even when zero roots are
    # defective.  No hopping inverse, omitted zero mode, or eigenvector pinv.
    def strictly_inside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.abs(a) < (1.0 - unit_circle_tol) * np.abs(b)

    try:
        _, _, qa, qb, _, right = ordqz(pa, pb, sort=strictly_inside, output="complex", check_finite=False)
    except np.linalg.LinAlgError as exc:
        return fail("qz_failure", str(exc), propagating)
    stable_count = int(np.count_nonzero(strictly_inside(qa, qb)))
    tail_next = right[:n, :stable_count].copy()
    tail_surface = right[n:, :stable_count].copy()
    nout = sum(m.direction > 0 for m in propagating)
    nin = len(propagating) - nout
    diagnostics.update(
        strictly_decaying_subspace_dimension=stable_count,
        outgoing_propagating_count=nout,
        incoming_propagating_count=nin,
        maximum_propagating_qep_residual=max((m.residual for m in propagating), default=0.0),
    )
    if stable_count + nout != n:
        return fail("incomplete_outgoing_subspace", f"Decaying dimension {stable_count} + outgoing propagating count {nout} != {n}.", propagating)
    if nin != nout:
        return fail("unequal_direction_counts", "Incoming and outgoing physical channel counts do not agree.", propagating)
    diagnostics["failure_code"] = None
    return LeadModes(omega, propagating, diagnostics, True, tail_surface, tail_next, n)
