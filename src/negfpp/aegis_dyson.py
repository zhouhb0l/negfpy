"""Small active-support Dyson solves for the Aegis proposal controller.

These calculations only rank directions. They never replace a Born map,
a full-device Green function, a current or any convergence screen.
"""

from __future__ import annotations

from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

_TILE = 16


def _adj(x):
    return x.conj().swapaxes(-1, -2)


def _check_time(deadline):
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("Aegis Dyson screening deadline reached.")


def _channels(green, change, ix, alpha, counter, *, increment):
    """Exact active-block Dyson/Keldysh update for a supported insertion.

    R'=(I-R dSigmaR)^(-1)R, P=R' dSigmaR. Each Y=C,D independently
    transforms to (I+P)Y(I+P)^H + R' dSigmaY R'^H. Form differences
    directly for the residual to avoid subtracting two large fields.
    """
    r = green.retarded[ix]
    dr = change.retarded[ix] * alpha
    identity = np.eye(r.shape[-1])
    lhs = identity - r @ dr
    counter["solves"] = counter.get("solves", 0) + len(r)
    updated = np.linalg.solve(lhs, r)
    p = updated @ dr
    for key in ("statistical", "spectral"):
        y = getattr(green, key)[ix]
        dy = getattr(change, key)[ix] * alpha
        injection = updated @ dy @ _adj(updated)
        if increment:
            py = p @ y
            result = py + y @ _adj(p) + py @ _adj(p) + injection
        else:
            u = identity + p
            result = u @ y @ _adj(u) + injection
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite Aegis Green feature.")
        yield result


def green_residual(green, residual, *, counter=None, deadline=None):
    """Return [delta C, delta D/2] for the unmixed map residual Y-X.

    Both arguments are ChannelSpectrum objects. The optional mutable counter
    records the number of active systems submitted, including failed tiles.
    """
    if counter is None:
        counter = {}
    counter.setdefault("solves", 0)
    nq, nw, n, _ = green.retarded.shape
    feature = np.empty((2, nq, nw, n, n), dtype=np.complex128)
    if not n:
        return feature
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(
        over="raise", invalid="raise", divide="raise"
    ):
        for q in range(nq):
            for w in range(0, nw, _TILE):
                _check_time(deadline)
                iw = slice(w, w + _TILE)
                c, d = _channels(green, residual, (q, iw), 1.0, counter, increment=True)
                feature[0, q, iw] = c
                feature[1, q, iw] = 0.5 * d
    return feature


def _weight(coefficients, q, deadline):
    """Thin QR on the incoming cubic leg, streamed over output blocks.

    B^H B equals the Gram matrix of the unfolded leg. This gives the same
    Frobenius score as an SVD factor without forming a tall dense copy of
    the cubic tensor, assuming no special phases or self-inverse momenta.
    """
    n = coefficients.shape[-1]
    b = np.empty((0, n), dtype=np.complex128)
    for block in coefficients[:, q]:
        for i in range(0, n, _TILE):
            _check_time(deadline)
            rows = block[i : i + _TILE].swapaxes(-1, -2).reshape(-1, n)
            b = np.linalg.qr(np.vstack((b, rows)), mode="r")
    return b


def _norm2(x):
    return np.sum(np.abs(x) ** 2, axis=(-2, -1))


def _sample(grid, vertex, green, image, top, deadline):
    # Rank the harmonic covariance and the retarded insertion separately.
    # The full solver retains every signed frequency and every momentum.
    for q in range(vertex.mesh.n_qpoints):
        b = _weight(vertex.coefficients, q, deadline)
        start = grid.zero_index
        scores = np.empty((2, grid.n_points - start))
        for w in range(start, grid.n_points, _TILE):
            _check_time(deadline)
            ix = q, slice(w, w + _TILE)
            dest = slice(w - start, w - start + _TILE)
            scores[0, dest] = _norm2(b @ green.statistical[ix] @ _adj(b))
            scores[1, dest] = _norm2(green.retarded[ix] @ image.retarded[ix])
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite Aegis scan weights.")
        indices = np.unique(np.argsort(scores, axis=1, kind="stable")[:, -top:])
        yield b, indices + start


def scan_first_step(
    grid,
    vertex,
    green,
    image,
    *,
    alphas=tuple(i / 20 for i in range(5, 20)),
    max_points=None,
    deadline=None,
):
    """Rank damped steps from a zero-input map, with a total solve budget.

    Each score is the norm of the vertex-weighted pair (C,D/2) on one
    common sample. A singular trial is discarded. If the sample cannot
    cover every q or time runs out, return no recommended step.
    """
    result = dict(alpha=None, scan=[], points=0, solves=0)
    alphas = tuple(float(a) for a in alphas)
    if any(not 0 < a <= 1 for a in alphas):
        raise ValueError("Aegis scan steps must lie in (0, 1].")
    if not vertex.ndof or not alphas:
        return result
    top = min(_TILE, grid.n_points - grid.zero_index)
    if max_points is not None:
        top = min(top, max_points // (2 * len(alphas) * vertex.mesh.n_qpoints))
    if top < 1:
        return result
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(
        over="raise", invalid="raise", divide="raise"
    ):
        try:
            sample = list(_sample(grid, vertex, green, image, top, deadline))
            result["points"] = sum(len(indices) for _, indices in sample)
            for alpha in alphas:
                try:
                    total = 0.0
                    for q, (b, indices) in enumerate(sample):
                        for i in range(0, len(indices), _TILE):
                            _check_time(deadline)
                            ix = q, indices[i : i + _TILE]
                            c, d = _channels(
                                green, image, ix, alpha, result, increment=False
                            )
                            total += _norm2(b @ c @ _adj(b)).sum()
                            total += 0.25 * _norm2(b @ d @ _adj(b)).sum()
                    if np.isfinite(total):
                        result["scan"].append(
                            dict(alpha=alpha, score=float(np.sqrt(total)))
                        )
                except (np.linalg.LinAlgError, FloatingPointError):
                    continue
        except (TimeoutError, np.linalg.LinAlgError, FloatingPointError):
            return result
    if result["scan"]:
        best = min(result["scan"], key=lambda row: row["score"])
        if best["score"] > 0:
            result["alpha"] = best["alpha"]
    return result
