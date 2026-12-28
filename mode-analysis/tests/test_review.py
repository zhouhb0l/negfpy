"""Independent grouped-cell unfolding and polarization metadata checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from mode_analysis.adapter import describe_mode
from mode_analysis.scattering import analyze_point
from negfpy.core.types import Device1D, LeadBlocks


def grouped_chain(stiffness):
    h = np.diag(stiffness)
    onsite = np.block([[2*h, -h], [-h, 2*h]]).astype(complex)
    forward = np.zeros((6, 6), complex)
    forward[3:, :3] = -h
    return onsite, forward, forward.conj().T


def model():
    return SimpleNamespace(principal_cells=2, primitive_atoms=1,
                           lattice_angstrom=np.diag([2., 3., 10.]))


def record(vector, primitive_phase):
    phase = float(np.angle(np.exp(2j*primitive_phase)))
    return {"vector": np.asarray(vector, complex), "phase_per_cell": phase,
            "bloch_factor": np.exp(1j*phase), "velocity_per_cell": .25,
            "mode_index": 0, "degeneracy_group": 0, "direction": 1}


def test_pure_folded_mode_recovers_primitive_wavevector_band_and_polarization():
    k = .63
    springs = np.array([1.3, .8, .5])
    polarization = np.array([0., 0., 1.])
    vector = np.concatenate([polarization, np.exp(1j*k)*polarization]) / np.sqrt(2)
    omega = np.sqrt(2*springs[2]*(1-np.cos(k)))
    description = describe_mode(record(vector, k), model(), (), grouped_chain(springs), omega)
    assert description["unfolding_valid"]
    assert description["unfolding_purity"] == pytest.approx(1.0)
    assert sum(description["unfolding_weights"]) == pytest.approx(1.0)
    assert description["unfolded_phase_rad"] == pytest.approx(k)
    assert description["primitive_band_assignment_valid"]
    assert description["primitive_band_index_at_k"] == 0
    assert description["polarization_z"] == pytest.approx(1.0)
    assert description["out_of_plane_weight"] == pytest.approx(1.0)
    assert description["longitudinal_weight"] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(description["wavevector_cartesian_rad_per_angstrom"], [k/2, 0, 0])
    phased = describe_mode(record(vector*np.exp(1.27j), k), model(), (), grouped_chain(springs), omega)
    for name in ("unfolding_purity", "longitudinal_weight", "out_of_plane_weight", "polarization_z"):
        assert phased[name] == pytest.approx(description[name])


def test_mixed_unfolding_does_not_receive_a_definite_physical_branch_or_wavevector():
    k = .63
    springs = np.array([1.3, .8, .5])
    vector = np.array([0., 0., 1., 0., 0., 0.], complex)
    omega = np.sqrt(2*springs[2]*(1-np.cos(k)))
    description = describe_mode(record(vector, k), model(), (), grouped_chain(springs), omega)
    assert not description["unfolding_valid"]
    assert description["unfolding_purity"] == pytest.approx(.5)
    assert not description["primitive_band_assignment_valid"]
    assert description["primitive_band_index_at_k"] is None
    assert description["wavevector_cartesian_rad_per_angstrom"] is None
    assert description["longitudinal_weight"] is None
    assert description["out_of_plane_weight"] == pytest.approx(1.)


def test_degenerate_polarizations_receive_subspace_assignment_not_arbitrary_band():
    k = .63
    springs = np.array([1., 1., .5])
    polarization = np.array([1., 1j, 0.]) / np.sqrt(2)
    vector = np.concatenate([polarization, np.exp(1j*k)*polarization]) / np.sqrt(2)
    omega = np.sqrt(2*springs[0]*(1-np.cos(k)))
    description = describe_mode(record(vector, k), model(), (), grouped_chain(springs), omega)
    assert description["primitive_band_assignment_valid"]
    assert description["primitive_band_index_at_k"] is None
    assert description["primitive_band_subspace_indices_at_k"] == [1, 2]
    assert description["primitive_band_overlap"] == pytest.approx(.5)
    assert description["primitive_band_subspace_overlap"] == pytest.approx(1.)
    assert description["longitudinal_weight"] == pytest.approx(.5)


def test_rectangular_contacts_with_unequal_lead_channel_counts_preserve_flux():
    # A scalar device/right lead couples to the normalized bright combination
    # of two degenerate left lead chains.  One orthogonal left combination is
    # perfectly reflected; total transmission is one in both directions.
    left = LeadBlocks(2*np.eye(2), -np.eye(2))
    right = LeadBlocks(np.array([[2.]]), np.array([[-1.]]))
    device = Device1D([np.array([[2.]])], [])
    point = analyze_point(
        1.0, device, left, right, eta=1e-10,
        device_to_lead_left=-np.ones((1, 2))/np.sqrt(2),
        device_to_lead_right=np.array([[-1.]]),
        surface_gf_method="sancho_rubio",
    )
    assert point["valid"], point["diagnostics"]
    assert point["t_lr"].shape == (1, 2)
    assert point["t_rl"].shape == (2, 1)
    assert point["total_lr"] == pytest.approx(1.0, abs=2e-12)
    assert point["total_rl"] == pytest.approx(1.0, abs=2e-12)
    scattering = np.block([[point["r_ll"], point["t_rl"]],
                           [point["t_lr"], point["r_rr"]]])
    np.testing.assert_allclose(scattering.conj().T@scattering, np.eye(3), atol=3e-12)
    assert point["diagnostics"]["caroli_reference"]["total_left_to_right"] == pytest.approx(1.0, abs=1e-8)
