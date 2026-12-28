"""Independent physical checks for elastic lead-mode scattering.

These toy cases use small matrices and analytic lattice scattering results;
they do not run material campaigns or alter source force constants.
"""
from __future__ import annotations

import numpy as np
import pytest

from negfpy.core.types import Device1D, LeadBlocks
from negfpy.core.negf import transmission
from negfpy.models.chain import (
    ChainParams,
    device_mass_defect,
    device_perfect_chain,
    lead_blocks,
)

from mode_analysis.modes import lead_modes
from mode_analysis.scattering import analyze_point


def _mass_defect_transmission(omega: float, mass_ratio: float) -> float:
    # From direct displacement/force continuity on a monatomic unit-spring
    # chain with a single mass defect: T=4 sin(k)^2 /
    # [4 sin(k)^2 + (mass_ratio-1)^2 omega^4].
    return (4.0 - omega**2) / (
        4.0 - omega**2 + (mass_ratio - 1.0) ** 2 * omega**2
    )


def _polarization_mixing_case():
    onsite = np.diag([2.3, 3.1]).astype(complex)
    forward = np.diag([-1.0, -0.7]).astype(complex)
    mixing = 0.25
    perturbation = np.array([[0.0, mixing], [mixing, 0.0]])
    lead = LeadBlocks(onsite, forward)
    device = Device1D([onsite + perturbation], [])
    omega = 1.6
    gamma = np.sqrt(
        4.0 * np.diag(forward).real**2
        - (omega**2 - np.diag(onsite).real) ** 2
    )
    product = float(np.prod(gamma))
    diagonal = product**2 / (product + mixing**2) ** 2
    conversion = product * mixing**2 / (product + mixing**2) ** 2
    # Analytic result from the 2x2 inverse with diagonal i Gamma and
    # off-diagonal -mixing. Each lead mode is an independent coordinate.
    expected = np.array([[diagonal, conversion], [conversion, diagonal]])
    return omega, device, lead, expected


def _complex_q_case(q: float):
    # Real real-space couplings give D(-q)=D(q)*. The nonsymmetric complex
    # interlayer block exercises orientation beyond a diagonal scalar chain.
    onsite = np.array(
        [[4.0, -0.5 * (1.0 + np.exp(1j * q))],
         [-0.5 * (1.0 + np.exp(-1j * q)), 4.3]],
        dtype=complex,
    )
    forward = np.array(
        [[-1.0, -0.2 * np.exp(1j * q)], [-0.1, -0.7]], dtype=complex
    )
    lead = LeadBlocks(onsite, forward, forward.conj().T)
    defect = np.diag([0.2, -0.1])
    device = Device1D([onsite.copy(), onsite + defect, onsite.copy()],
                      [forward.copy(), forward.copy()])
    return device, lead


def _assert_qualified(result, *, atol=2.0e-6):
    assert result["valid"], result["diagnostics"]
    # Include coherent off-diagonal orthogonality, which a column-sum-only
    # check cannot detect. Ports are [left, right], with transmitted amplitudes
    # named by the incident port followed by the exit port.
    scattering = np.block([[result["r_ll"], result["t_rl"]],
                           [result["t_lr"], result["r_rr"]]])
    np.testing.assert_allclose(scattering.conj().T @ scattering,
                               np.eye(scattering.shape[1]), atol=atol, rtol=atol)
    for side in ("left", "right"):
        tau = np.asarray(result[f"tau_{side}"])
        assert np.all(tau >= -atol)
        assert np.all(tau <= 1.0 + atol)
    np.testing.assert_allclose(result["total_lr"], result["total_rl"],
                               atol=atol, rtol=atol)


@pytest.mark.parametrize("omega", (0.3, 0.8, 1.3, 1.8))
def test_scalar_modes_have_analytic_bloch_phase_and_group_velocity(omega):
    modes = lead_modes(omega, np.array([[2.0]]), np.array([[-1.0]]))
    assert modes.valid, modes.diagnostics
    assert len(modes.propagating) == 2
    k = np.arccos(1.0 - omega**2 / 2.0)
    speed = np.sqrt(1.0 - omega**2 / 4.0)
    for mode in modes.propagating:
        np.testing.assert_allclose(abs(mode.bloch_factor), 1.0, atol=1e-10)
        np.testing.assert_allclose(abs(mode.phase), k, atol=1e-10)
        np.testing.assert_allclose(abs(mode.velocity_per_cell), speed,
                                   atol=1e-10)
        assert np.sign(mode.velocity_per_cell) == mode.direction
        np.testing.assert_allclose(np.linalg.norm(mode.vector), 1.0,
                                   atol=1e-12)


@pytest.mark.parametrize("n_layers", (1, 4, 13))
def test_matched_chain_has_unit_transmission_independent_of_length(n_layers):
    params = ChainParams(mass=1.0, spring=1.0)
    lead = lead_blocks(params)
    device = device_perfect_chain(n_layers, params)
    result = analyze_point(0.83, device, lead, lead, eta=1e-10)
    _assert_qualified(result)
    np.testing.assert_allclose(result["probability_lr"], [[1.0]], atol=2e-7)
    np.testing.assert_allclose(result["probability_ll"], [[0.0]], atol=2e-7)


@pytest.mark.parametrize("omega", (0.3, 0.8, 1.3, 1.8))
def test_single_mass_defect_matches_independent_lattice_formula(omega):
    params = ChainParams(mass=1.0, spring=1.0)
    lead = lead_blocks(params)
    device = device_mass_defect(5, params, 2, 2.5)
    result = analyze_point(omega, device, lead, lead, eta=1e-10)
    _assert_qualified(result)
    expected = _mass_defect_transmission(omega, 2.5)
    np.testing.assert_allclose(result["total_lr"], expected, atol=2e-7)
    np.testing.assert_allclose(result["probability_ll"], [[1.0 - expected]],
                               atol=2e-7)


def test_non_degenerate_polarization_conversion_matches_analytic_matrix():
    omega, device, lead, expected = _polarization_mixing_case()
    result = analyze_point(omega, device, lead, lead, eta=1e-10)
    _assert_qualified(result)
    # Channel order can differ on the two sides. The diagonal and conversion
    # values are nevertheless identified independently by the two magnitudes.
    actual = np.sort(np.asarray(result["probability_lr"]).ravel())
    np.testing.assert_allclose(actual, np.sort(expected.ravel()), atol=3e-7)
    np.testing.assert_allclose(result["total_lr"], expected.sum(), atol=3e-7)
    assert np.min(actual) > 0.02  # Conversion is finite, not roundoff.


def test_complex_q_leads_preserve_time_reversal_total_and_caroli_sum():
    results = []
    for q in (0.61, -0.61):
        device, lead = _complex_q_case(q)
        result = analyze_point(1.85, device, lead, lead, eta=1e-10)
        _assert_qualified(result)
        expected = transmission(1.85, device, lead, lead, eta=1e-10,
                                eta_device=0.0,
                                surface_gf_method="generalized_eigen_svd")
        np.testing.assert_allclose(result["total_lr"], expected,
                                   atol=2e-6, rtol=2e-6)
        results.append(result)
    np.testing.assert_allclose(results[0]["total_lr"], results[1]["total_rl"],
                               atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(np.linalg.svd(results[0]["t_lr"], compute_uv=False)**2,
                               np.linalg.svd(results[1]["t_rl"], compute_uv=False)**2,
                               atol=2e-6)


def test_exact_degeneracy_is_invariant_under_common_unitary_rotation():
    onsite = 2.0 * np.eye(2, dtype=complex)
    forward = -np.eye(2, dtype=complex)
    perturbation = np.array([[0.2, 0.17], [0.17, -0.13]])
    angle = 0.37
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]], dtype=complex)
    rotation[:, 1] *= np.exp(0.41j)
    results = []
    for transform in (np.eye(2), rotation):
        d0 = transform.conj().T @ onsite @ transform
        d1 = transform.conj().T @ forward @ transform
        defect = transform.conj().T @ perturbation @ transform
        lead = LeadBlocks(d0, d1)
        device = Device1D([d0 + defect], [])
        result = analyze_point(1.1, device, lead, lead, eta=1e-10)
        _assert_qualified(result)
        results.append(result)
    np.testing.assert_allclose(results[0]["total_lr"], results[1]["total_lr"],
                               atol=2e-6)
    # Singular values, total transmission and the full degenerate group sum
    # are gauge invariant. Individual incoming-mode column totals are not.
    np.testing.assert_allclose(np.linalg.svd(results[0]["t_lr"], compute_uv=False)**2,
                               np.linalg.svd(results[1]["t_lr"], compute_uv=False)**2,
                               atol=2e-6)


def test_evanescent_channel_is_not_counted_but_changes_open_channel_flux():
    onsite = np.diag([2.0, 6.0]).astype(complex)
    forward = np.diag([-1.0, -0.5]).astype(complex)
    lead = LeadBlocks(onsite, forward)
    results = []
    for mixing in (0.0, 0.4):
        device = Device1D([onsite + np.array([[0.0, mixing],
                                               [mixing, 0.0]])], [])
        result = analyze_point(1.0, device, lead, lead, eta=1e-10)
        _assert_qualified(result)
        assert np.asarray(result["probability_lr"]).shape == (1, 1)
        expected = transmission(1.0, device, lead, lead, eta=1e-10,
                                surface_gf_method="generalized_eigen_svd")
        np.testing.assert_allclose(result["total_lr"], expected, atol=2e-6)
        results.append(result)
    assert results[0]["total_lr"] - results[1]["total_lr"] > 1e-4


def test_singular_interlayer_coupling_retains_one_open_channel():
    onsite = np.diag([2.0, 5.0]).astype(complex)
    forward = np.diag([-1.0, 0.0]).astype(complex)
    modes = lead_modes(1.0, onsite, forward)
    assert modes.valid, modes.diagnostics
    assert len(modes.propagating) == 2
    lead = LeadBlocks(onsite, forward)
    device = Device1D([onsite], [])
    result = analyze_point(1.0, device, lead, lead, eta=1e-10)
    _assert_qualified(result)
    assert np.asarray(result["probability_lr"]).shape == (1, 1)
    np.testing.assert_allclose(result["total_lr"], 1.0, atol=2e-6)


def test_grouped_chain_singular_hopping_retains_folded_counterpropagating_pair():
    # Three atomic cells grouped into a principal layer have rank-one hopping.
    # At omega=1, the two counterpropagating atomic k=+/-pi/3 fold onto the
    # same principal-layer Bloch factor -1. They have finite opposite flux;
    # this is not an acoustic threshold or a band-edge zero-velocity pair.
    onsite = 2.0 * np.eye(3, dtype=complex)
    onsite += np.diag([-1.0, -1.0], 1) + np.diag([-1.0, -1.0], -1)
    forward = np.zeros((3, 3), dtype=complex)
    forward[-1, 0] = -1.0
    modes = lead_modes(1.0, onsite, forward)
    assert modes.valid, modes.diagnostics
    assert len(modes.propagating) == 2
    for mode in modes.propagating:
        np.testing.assert_allclose(mode.bloch_factor, -1.0, atol=2e-7)
        np.testing.assert_allclose(abs(mode.velocity_per_cell), np.sqrt(3) / 6,
                                   atol=2e-7)
    lead = LeadBlocks(onsite, forward)
    device = Device1D([onsite.copy(), onsite.copy()], [forward.copy()])
    result = analyze_point(1.0, device, lead, lead, eta=1e-10)
    _assert_qualified(result)
    np.testing.assert_allclose(result["total_lr"], 1.0, atol=2e-6)


@pytest.mark.parametrize("dynamical_scale", (1e-12, 1e12))
def test_common_frequency_unit_change_preserves_flux_probabilities(dynamical_scale):
    omega, device, lead, expected = _polarization_mixing_case()
    scaled_device = Device1D(
        [block * dynamical_scale for block in device.onsite_blocks],
        [block * dynamical_scale for block in device.coupling_blocks],
    )
    scaled_lead = LeadBlocks(lead.d00 * dynamical_scale,
                             lead.d01 * dynamical_scale)
    root_scale = np.sqrt(dynamical_scale)
    result = analyze_point(omega * root_scale, scaled_device, scaled_lead,
                           scaled_lead, eta=1e-10 * root_scale)
    _assert_qualified(result)
    np.testing.assert_allclose(np.sort(result["probability_lr"].ravel()),
                               np.sort(expected.ravel()), atol=2e-6)
    np.testing.assert_allclose(result["total_lr"], expected.sum(), atol=2e-6)


def test_zero_and_band_edge_frequencies_are_not_fabricated_unit_flux_modes():
    for omega in (0.0, 2.0):
        try:
            modes = lead_modes(omega, np.array([[2.0]]), np.array([[-1.0]]))
        except (ValueError, RuntimeError):
            continue
        assert not modes.valid or not modes.propagating


def test_explicit_device_absorption_is_retained_as_flux_loss():
    params = ChainParams(mass=1.0, spring=1.0)
    lead = lead_blocks(params)
    device = device_perfect_chain(4, params)
    result = analyze_point(0.83, device, lead, lead, eta=1e-10, eta_device=0.02)
    assert result["valid"], result["diagnostics"]
    assert not result["diagnostics"]["real_axis_device_eta_zero"]
    for side in ("left", "right"):
        absorption = np.asarray(result["diagnostics"][f"absorption_{side}"])
        assert np.all(absorption > 0.05)
        flux = np.asarray(result["diagnostics"][f"flux_sum_{side}"])
        np.testing.assert_allclose(flux + absorption, 1.0, atol=1e-12)
    scattering = np.block([[result["r_ll"], result["t_rl"]],
                           [result["t_lr"], result["r_rr"]]])
    assert np.linalg.eigvalsh(np.eye(2)-scattering.conj().T@scattering).min() > 0.05
