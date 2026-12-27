"""Small Newton least-squares correction with exact and secant columns."""

import numpy as np

from negfpy.anharmonic.transverse_channel_feedback import ChannelSpectrum

from .aegis_subspace import combine, dot


def peak_direction(residual):
    """Split out the largest statistical defect and its reflection partner.

    A C-only direction respects the linear retarded/spectral constraints.
    The full analytic derivative couples it back to all q and frequencies.
    """
    c = residual.statistical
    mass = np.sum(abs(c) ** 2, axis=(0, 2, 3))
    w = int(np.argmax(mass + mass[::-1]))
    other = len(mass) - 1 - w
    part = np.zeros_like(c)
    part[:, [w, other]] = c[:, [w, other]]
    zero = np.zeros_like(part)
    return ChannelSpectrum(zero, part, zero), w


def reduced_step(samples, tangent):
    """Minimize ||F + (B' - I) d|| on a small subspace with a trust bound.

    F is the full residual B(X)-X. Recent secants are inexpensive surrogate
    columns. A null tangent means no time/resource admission for another Jv.
    """
    base = samples[-1]
    r = base.residual
    rr = dot(r, r)
    if rr <= 0:
        return None
    peak, w = peak_direction(r)
    dirs, cols = [], []
    for d in (r, peak):
        if dot(d, d) < 1.0e-8 * rr:
            continue
        j = tangent(d)
        if j is None:
            break
        dirs.append(d)
        cols.append(combine([(1.0, j), (-1.0, d)]))
    exact = len(cols)
    if not exact:
        return None
    for old in samples[-3:-1]:
        if old.x is not None:
            dirs.append(combine([(1.0, old.x), (-1.0, base.x)]))
            cols.append(combine([(1.0, old.residual), (-1.0, r)]))
    norms = np.sqrt(np.maximum([dot(c, c) for c in cols], rr * 1.0e-16))
    gram = np.array([[dot(c, d) for d in cols] for c in cols]) / np.outer(norms, norms)
    rhs = -np.array([dot(c, r) for c in cols]) / norms
    step = np.linalg.solve(gram + 1.0e-6 * np.eye(len(cols)), rhs) / norms
    if not np.any(step):
        return None
    delta = combine(zip(step, dirs))
    trust = min(1.0, 1.5 * np.sqrt(rr / max(dot(delta, delta), 1.0e-300)))
    predicted = combine([(1.0, r), *zip(trust * step, cols)])
    ratio = float(np.sqrt(dot(predicted, predicted) / rr))
    if ratio >= 0.995:
        return None
    return combine([(1.0, base.x), (trust, delta)]), dict(
        kind="reduced_newton",
        exact_columns=exact,
        secant_columns=len(cols) - exact,
        frequency_index=w if exact > 1 else None,
        trust=float(trust),
        predicted_ratio=ratio,
    )
