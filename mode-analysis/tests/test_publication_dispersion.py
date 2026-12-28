"""Independent range-two Bloch restriction checks for the display background."""
import numpy as np
import pytest

from mode_analysis.publication import primitive_operator


@pytest.mark.parametrize("phase", [-np.pi, -1.13, 0., .48, 1.7, np.pi])
def test_range_two_primitive_restriction_matches_direct_image_sum(phase):
    first, second = 1.3, .27
    onsite = np.array([[2 * (first + second), -first], [-first, 2 * (first + second)]])
    forward = np.array([[-second, 0.], [-first, -second]])
    actual = primitive_operator((onsite, forward, forward.T), phase, 2, 1)
    expected = 2 * (first + second) - 2 * first * np.cos(phase) - 2 * second * np.cos(2 * phase)
    np.testing.assert_allclose(actual, [[expected]], atol=2e-15, rtol=2e-15)


def test_nonhermitian_background_is_rejected_without_repair():
    with pytest.raises(ValueError, match="non-Hermitian"):
        primitive_operator((np.array([[1 + .1j]]), np.array([[-.2]]), np.array([[-.2]])), .3, 1, 1)


def test_nonprimitive_sector_is_rejected_without_silent_restriction():
    with pytest.raises(ValueError, match="pure primitive Bloch sector"):
        primitive_operator((np.diag([2., 3.]), np.zeros((2, 2)), np.zeros((2, 2))), .3, 2, 1)
