"""Independent Landauer-weight and frequency-window quadrature checks."""

import numpy as np
import pytest
from scipy.integrate import quad

from mode_analysis.thermal import (
    HBAR, KB, conductance_weight, cumulative_integral, trapezoid_node_weights,
)


def test_bose_conductance_weight_has_continuous_classical_zero_limit():
    temperature = 300.0
    x = np.array([0.0, 1e-9, 1e-6])
    omega = x * KB * temperature / HBAR
    weight = conductance_weight(omega, temperature)
    expected = KB / (2 * np.pi) * (1 - x*x / 12)
    np.testing.assert_allclose(weight, expected, rtol=2e-15)
    assert weight[0] == KB / (2 * np.pi)


def test_bose_conductance_weight_decays_in_quantum_high_frequency_limit():
    temperature = 27.0
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    weight = conductance_weight(x * KB * temperature / HBAR, temperature)
    assert np.all(np.isfinite(weight))
    assert np.all(np.diff(weight) < 0)
    assert weight[-1] == 0.0
    assert weight[0] < KB / (2 * np.pi)


def test_one_perfect_channel_integrates_to_thermal_conductance_quantum():
    temperature = 173.0
    # Integrate the actual implementation after a dimensionless change of
    # variable.  The closed result is pi*kB**2*T/(6*hbar), per branch.
    integral, error = quad(
        lambda x: float(conductance_weight(x * KB * temperature / HBAR, temperature))
        / (KB / (2 * np.pi)),
        0.0, 60.0, epsabs=1e-12, epsrel=1e-12,
    )
    calculated = integral * KB**2 * temperature / (2 * np.pi * HBAR)
    expected = np.pi * KB**2 * temperature / (6 * HBAR)
    assert error < 1e-10
    assert calculated == pytest.approx(expected, rel=2e-12)


@pytest.mark.parametrize("temperature", [0.0, -1.0, np.inf, np.nan])
def test_nonphysical_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        conductance_weight([0.0, 1.0], temperature)


@pytest.mark.parametrize("omega", [[-1.0], [np.nan], [np.inf]])
def test_nonphysical_frequency_rejected(omega):
    with pytest.raises(ValueError):
        conductance_weight(omega, 300.0)


def test_cumulative_sampled_window_starts_zero_and_integrates_constant_exactly():
    x = np.array([1.0, 1.4, 3.2, 7.0])
    actual = cumulative_integral(x, np.full(len(x), 2.5))
    np.testing.assert_allclose(actual, 2.5 * (x-x[0]), atol=1e-14)
    assert actual[0] == 0.0


def test_cumulative_trapezoid_integrates_linear_function_at_every_upper_cut():
    x = np.array([0.3, 0.8, 1.1, 2.3, 4.0])
    y = 3*x - 2
    expected = 1.5*(x*x-x[0]*x[0]) - 2*(x-x[0])
    np.testing.assert_allclose(cumulative_integral(x, y), expected, atol=1e-14)
    assert np.dot(trapezoid_node_weights(x), y) == pytest.approx(expected[-1])


def test_cumulative_endpoint_agrees_with_full_window_node_weights():
    x = np.array([0.2, 0.5, 1.7, 2.6])
    y = np.exp(-x)
    cumulative = cumulative_integral(x, y)
    assert cumulative[-1] == pytest.approx(np.dot(trapezoid_node_weights(x), y))
