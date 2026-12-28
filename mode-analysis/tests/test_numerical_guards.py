"""Regression checks for numerical guards, without any material calculation."""

import numpy as np
import pytest

from negfpy.core.types import Device1D, LeadBlocks
from mode_analysis.modes import lead_modes
from mode_analysis.scattering import analyze_point
from mode_analysis.thermal import (
    KB, conductance_weight, cumulative_integral, trapezoid_node_weights,
)


@pytest.mark.parametrize("omega", [1.0, 3.0])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_device_is_rejected_even_when_both_leads_are_closed(omega, value):
    lead = LeadBlocks(np.array([[2.]]), np.array([[-1.]]))
    device = Device1D([np.array([[value]])], [])
    with pytest.raises(ValueError, match="Device dynamical blocks must be finite"):
        analyze_point(omega, device, lead, lead)


@pytest.mark.parametrize("omega", [1.0, 1e4])
@pytest.mark.parametrize("damaged_block", ["onsite", "reverse"])
def test_lead_hermiticity_guard_cannot_be_hidden_by_off_band_frequency(omega, damaged_block):
    onsite, forward, reverse = 2*np.eye(2), -np.eye(2), -np.eye(2)
    if damaged_block == "onsite":
        onsite[0, 1] = 1e-5
    else:
        reverse[0, 1] = 1e-5
    modes = lead_modes(omega, onsite, forward, reverse)
    assert not modes.valid
    assert modes.diagnostics["failure_code"] == "nonhermitian_lead"


@pytest.mark.parametrize("omega", [1.0, 1e4])
def test_device_hermiticity_guard_is_independent_of_transport_frequency(omega):
    onsite = 2*np.eye(2)
    damaged = onsite.copy()
    damaged[0, 1] = 1e-5
    lead = LeadBlocks(onsite, -np.eye(2))
    point = analyze_point(omega, Device1D([damaged], []), lead, lead)
    assert not point["valid"]
    assert point["diagnostics"]["failure_code"] == "nonhermitian_device"
    assert point["total_lr"] is None


def test_valid_closed_channels_remain_a_true_zero_not_a_numerical_failure():
    lead = LeadBlocks(np.array([[2.]]), np.array([[-1.]]))
    point = analyze_point(3., Device1D([np.array([[2.]])], []), lead, lead)
    assert point["valid"], point["diagnostics"]
    assert point["total_lr"] == 0.
    assert point["total_rl"] == 0.
    assert point["probability_lr"].shape == (0, 0)
    assert point["diagnostics"]["wave_matching_relative_residual"] == 0.


@pytest.mark.parametrize("indices", [[.9], ["0"], [False]])
def test_contact_support_cannot_be_silently_truncated_or_reinterpreted(indices):
    lead = LeadBlocks(np.array([[2.]]), np.array([[-1.]]))
    device = Device1D([np.array([[2.]])], [])
    with pytest.raises(ValueError, match="Contact indices must contain integers"):
        analyze_point(1., device, lead, lead, contact_left_indices=indices)


def test_integer_contact_indices_remain_equivalent_to_defaults():
    lead = LeadBlocks(np.array([[2.]]), np.array([[-1.]]))
    device = Device1D([np.array([[2.]])], [])
    point = analyze_point(1., device, lead, lead,
                          contact_left_indices=np.array([0], dtype=np.uint64),
                          contact_right_indices=slice(None))
    assert point["valid"], point["diagnostics"]
    assert point["total_lr"] == pytest.approx(1., abs=1e-12)


def test_unrepresentable_frequency_squared_is_rejected_before_eigensolve():
    onsite, forward = np.array([[2.]]), np.array([[-1.]])
    with pytest.raises(ValueError, match="frequency squared"):
        lead_modes(1e200, onsite, forward)
    lead = LeadBlocks(onsite, forward)
    with pytest.raises(ValueError, match="Frequency squared"):
        analyze_point(1e200, Device1D([onsite], []), lead, lead)


@pytest.mark.parametrize("scale", [0., -1., np.nan, np.inf])
def test_invalid_tail_flux_scale_is_rejected(scale):
    modes = lead_modes(1., np.array([[2.]]), np.array([[-1.]]))
    assert modes.valid
    with pytest.raises(ValueError, match="flux_scale"):
        modes.tail_basis(scale)


def test_lead_orientation_cannot_silently_create_nonphysical_wavevectors():
    modes = lead_modes(1., np.array([[2.]]), np.array([[-1.]]))
    for orientation in (0, .5, np.nan):
        with pytest.raises(ValueError, match="orientation"):
            modes.propagating[0].record(orientation=orientation)


@pytest.mark.parametrize("coordinates", [[0., np.nan, 2.], [0., 1., np.inf], [-1e308, 1e308]])
def test_nonfinite_or_unrepresentable_quadrature_coordinates_are_rejected(coordinates):
    with pytest.raises(ValueError, match="finite"):
        trapezoid_node_weights(coordinates)
    with pytest.raises(ValueError, match="finite"):
        cumulative_integral(coordinates, np.ones(len(coordinates)))


def test_missing_diagnostic_values_remain_nan_not_zero_contributions():
    actual = cumulative_integral([1., 2., 3., 4.], [1., 1., np.nan, 1.])
    np.testing.assert_array_equal(actual[:2], [0., 1.])
    assert np.isnan(actual[2:]).all()


def test_quadrature_avoids_intermediate_overflow_when_result_is_representable():
    weights = trapezoid_node_weights([-1e308, 0., 1e308])
    np.testing.assert_allclose(weights, [5e307, 1e308, 5e307])
    cumulative = cumulative_integral([0., 1e-308, 2e-308], [1e308]*3)
    np.testing.assert_allclose(cumulative, [0., 1., 2.], rtol=1e-14)


def test_nonrepresentable_integral_is_rejected_instead_of_returning_infinity():
    with pytest.raises(ValueError, match="not numerically representable"):
        cumulative_integral([0., 2.], [1e308, 1e308])
    with pytest.raises(ValueError, match="infinities"):
        cumulative_integral([0., 1.], [1., np.inf])


@pytest.mark.parametrize("temperature", [1e-320, np.nextafter(0., 1.)])
def test_bose_zero_limit_survives_finite_positive_temperature_underflow(temperature):
    with np.errstate(all="raise"):
        weights = conductance_weight([0., 1.], temperature)
    assert weights[0] == KB/(2*np.pi)
    assert weights[1] == 0.
