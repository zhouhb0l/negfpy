"""Landauer weights and explicit sampled-window contributions (SI)."""
from __future__ import annotations
import numpy as np

KB = 1.380649e-23
HBAR = 1.054571817e-34


def conductance_weight(omega_rad_s, temperature_k):
    """Return hbar*omega*dn/dT /(2*pi), including the continuous zero limit."""
    if not np.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Temperature must be finite and positive.")
    omega = np.asarray(omega_rad_s, dtype=float)
    if np.any(~np.isfinite(omega)) or np.any(omega < 0):
        raise ValueError("Angular frequencies must be finite and nonnegative.")
    # Form the ratio before multiplying the constants.  kB*T can underflow
    # for a finite positive T, incorrectly turning the exact omega=0 limit
    # into 0/0.  Overflow of omega/T only occurs deep in the quantum tail,
    # whose continuous conductance weight is zero.
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        x = (omega / temperature_k) * (HBAR / KB)
    result = np.empty_like(x)
    small = x < 1e-5
    result[small] = KB * (1 - x[small] ** 2 / 12) / (2 * np.pi)
    medium = (~small) & (x < 700)
    result[medium] = KB / (2 * np.pi) * x[medium] ** 2 * np.exp(-x[medium]) / (-np.expm1(-x[medium])) ** 2
    result[(~small) & (~medium)] = 0.
    return result


def _increasing_coordinates(coordinates):
    x = np.asarray(coordinates, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError("At least two finite strictly increasing coordinate nodes are required.")
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.diff(x)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Coordinate spacings must be finite and strictly positive.")
    return x, spacing


def trapezoid_node_weights(omega_rad_s):
    omega, spacing = _increasing_coordinates(omega_rad_s)
    weights = np.empty_like(omega)
    weights[0] = spacing[0] / 2
    weights[-1] = spacing[-1] / 2
    weights[1:-1] = spacing[:-1] / 2 + spacing[1:] / 2
    return weights


def cumulative_integral(coordinates, values):
    """Trapezoidal integral up to each node, starting at zero width.

    Coordinates must be finite. NaN values deliberately propagate gaps in
    diagnostic plots of failed points; they never become zero contributions.
    Infinite values and nonrepresentable integrals are rejected.
    """
    x, spacing = _increasing_coordinates(coordinates)
    y = np.asarray(values, float)
    if y.shape != x.shape or np.any(np.isinf(y)):
        raise ValueError("Values must match the 1D coordinates and contain no infinities.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            increments = (y[:-1] / 2 + y[1:] / 2) * spacing
            return np.concatenate(([0.], np.cumsum(increments)))
    except FloatingPointError as exc:
        raise ValueError("Cumulative integral is not numerically representable.") from exc
