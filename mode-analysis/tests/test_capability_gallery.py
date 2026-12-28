"""Display-only unfolding tests; no model or transport calculations."""
from __future__ import annotations

import numpy as np
import pytest

from mode_analysis.gallery import primitive_display_vector


def _pure_bloch_vector(phase=0.37, principal_cells=5):
    # A deliberately complex primitive polarization with a unique largest
    # component makes an independent gauge convention easy to evaluate.
    primitive = np.array([1 + 2j, 3 - 4j, -2 + 1j]) / np.sqrt(35.0)
    full = np.kron(np.exp(1j*phase*np.arange(principal_cells))/np.sqrt(principal_cells),
                   primitive)
    return full, primitive


def test_five_cell_bloch_vector_recovers_exact_primitive_polarization():
    full, expected = _pure_bloch_vector()
    primitive, displayed = primitive_display_vector(full, 5, 0.37)
    np.testing.assert_allclose(primitive, expected, atol=2e-14, rtol=2e-14)
    expected_display = expected * np.exp(-1j*np.angle(expected[1]))
    np.testing.assert_allclose(displayed, expected_display, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(np.linalg.norm(primitive), 1.0, atol=2e-14)
    assert displayed[1].real > 0
    assert abs(displayed[1].imag) < 2e-14


def test_display_gauge_is_invariant_under_arbitrary_global_phase():
    full, _ = _pure_bloch_vector()
    original, displayed = primitive_display_vector(full, 5, 0.37)
    for phase in (-2.2, 1.17):
        shifted, shifted_display = primitive_display_vector(full*np.exp(1j*phase), 5, 0.37)
        np.testing.assert_allclose(shifted, original*np.exp(1j*phase), atol=2e-14)
        np.testing.assert_allclose(shifted_display, displayed, atol=2e-14)


def test_normalized_mixture_of_unfolding_sectors_is_rejected():
    main, _ = _pure_bloch_vector()
    other, _ = _pure_bloch_vector(phase=0.37+2*np.pi/5)
    mixed = np.sqrt(0.8)*main + np.sqrt(0.2)*other
    np.testing.assert_allclose(np.linalg.norm(mixed), 1.0, atol=2e-14)
    with pytest.raises(ValueError):
        primitive_display_vector(mixed, 5, 0.37)


def test_unfolding_preserves_input_and_rejects_nonunit_original_norm():
    full, _ = _pure_bloch_vector()
    original = full.copy()
    full.setflags(write=False)
    primitive_display_vector(full, 5, 0.37)
    np.testing.assert_array_equal(full, original)
    scaled = full*2.0
    before_rejection = scaled.copy()
    with pytest.raises(ValueError):
        primitive_display_vector(scaled, 5, 0.37)
    np.testing.assert_array_equal(scaled, before_rejection)
