"""Real subspace algebra and physical proposal screens for Aegis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvalsh

from negfpy.anharmonic.transverse_channel_feasibility import proposal_field_checks
from negfpy.anharmonic.transverse_channel_feedback import (
    ChannelSpectrum,
    mix_channel_spectra,
)

KEYS = ("retarded", "statistical", "spectral")


def dot(x, y):
    """Real R/C/D product, using half the sum of the two contour norms."""
    return float(
        sum(
            w * np.vdot(getattr(x, k), getattr(y, k)).real
            for k, w in zip(KEYS, (1.0, 1.0, 0.25))
        )
    )


def combine(terms):
    """One real coefficient per field, shared across channels, q and frequency."""
    terms = [(c, x) for c, x in terms if x is not None and c != 0]
    fields = []
    for name in KEYS:
        a = np.zeros_like(getattr(terms[0][1], name))
        for c, x in terms:
            a += c * getattr(x, name)
        a.setflags(write=False)
        fields.append(a)
    return ChannelSpectrum(*fields)


def affine_weights(gram):
    """Minimum-norm affine fit with a relative ridge and bounded leverage."""
    norms = np.sqrt(np.maximum(np.diag(gram), np.finfo(float).tiny))
    u = norms.min() / norms
    corr = gram / norms[:, None] / norms[None, :]
    for ridge in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0):
        t = np.linalg.solve(corr + ridge * np.eye(len(u)), u) * u
        if t.sum() > 0:
            c = t / t.sum()
            if np.linalg.norm(c, 1) <= 6:
                return c, ridge
    raise ArithmeticError("Unbounded Aegis extrapolation.")


@dataclass
class Sample:
    x: ChannelSpectrum | None
    residual: ChannelSpectrum
    green: np.ndarray | None = None


class History:
    """Ring of accepted fields with an incrementally updated Gram matrix."""

    def __init__(self, depth):
        self.depth = depth
        self.samples = []
        self.gram = np.empty((0, 0))
        self.green_scale = None

    def add(self, x, residual, green):
        if self.samples and (green is None) != (self.samples[-1].green is None):
            self.__init__(self.depth)
        if green is not None and self.green_scale is None:
            self.green_scale = dot(residual, residual) / max(
                float(np.vdot(green, green).real), 1e-60
            )
        self.samples.append(Sample(x, residual, green))
        row = np.array([dot(p.residual, residual) for p in self.samples])
        if green is not None:
            row += self.green_scale * np.array(
                [np.vdot(p.green, green).real for p in self.samples]
            )
        gram = np.empty((len(row), len(row)))
        gram[:-1, :-1] = self.gram
        gram[-1, :] = gram[:, -1] = row
        self.gram = gram[-self.depth :, -self.depth :]
        self.samples = self.samples[-self.depth :]

    def propose(self, beta):
        c, ridge = affine_weights(self.gram)
        trial = combine(
            term
            for b, p in zip(c, self.samples)
            for term in ((b, p.x), (beta * b, p.residual))
        )
        return trial, dict(
            kind="joint_diis" if self.green_scale is not None else "diis",
            beta=beta,
            weights=c.tolist(),
            ridge=ridge,
        )


class Stability:
    """Guard Hermitian contact-dressed stiffness on the full device at each q."""

    floor = 0.02

    def __init__(self, grid, vertex, dynamical, left, right):
        self.zero = grid.zero_index
        self.active = np.ix_(vertex.active_dofs, vertex.active_dofs)
        self.bare = np.array(dynamical, dtype=complex, copy=True)
        for contact in (left, right):
            support = np.ix_(contact.device_indices, contact.device_indices)
            for q, k in enumerate(self.bare):
                k[support] += contact.spectrum.retarded[q, self.zero]
        self.bare = 0.5 * (self.bare + self.bare.conj().swapaxes(-1, -2))
        if np.min(np.linalg.eigvalsh(self.bare)) <= 0:
            raise ValueError(
                "Aegis requires positive contact-dressed harmonic stiffness at zero."
            )

    def matrix(self, q, field):
        k = self.bare[q].copy()
        if field is not None:
            r = field.retarded[q, self.zero]
            k[self.active] += 0.5 * (r + r.conj().T)
        return k

    def margin(self, field):
        return min(
            float(eigvalsh(self.matrix(q, field), k, subset_by_index=[0, 0])[0])
            for q, k in enumerate(self.bare)
        )

    def bound(self, old, end):
        # Leave 10% of the old slack if the segment would cross the floor.
        t = 1.0
        for q, k in enumerate(self.bare):
            slack = self.matrix(q, old) - self.floor * k
            dest = self.matrix(q, end) - self.floor * k
            lam = float(eigvalsh(dest, slack, subset_by_index=[0, 0])[0])
            if lam <= 0:
                t = min(t, 0.9 / (1.0 - lam))
        return t


def screened(grid, mesh, guard, anchor, image, trial, config, mix):
    """Shorten an extrapolation toward a stable, convex Picard proposal."""
    step = min(mix, guard.bound(anchor, image))
    safe = mix_channel_spectra(anchor, image, step)
    bound = guard.bound(anchor, trial)
    if bound < 1:
        trial = mix_channel_spectra(anchor, trial, bound)
    for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
        candidate = (
            trial
            if factor == 1
            else mix_channel_spectra(safe, trial, factor)
            if factor
            else safe
        )
        checks, _ = proposal_field_checks(
            mesh, grid, candidate, config.identity_rtol, config.identity_atol
        )
        if not all(np.isfinite(v["ratio"]) for v in checks.values()):
            raise ValueError("Nonfinite Aegis proposal.")
        bad = {name for name, check in checks.items() if check["ratio"] > 1}
        if not bad and guard.margin(candidate) > guard.floor:
            return candidate, dict(
                stiffness_factor=bound, psd_factor=factor, fallback_mix=step
            )
        if bad - {"lesser_psd", "greater_psd"}:
            raise ValueError(f"Aegis proposal failed field identities: {sorted(bad)}")
    raise ValueError("No admissible Aegis proposal.")
