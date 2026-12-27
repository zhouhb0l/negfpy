"""Synthetic reference checks for Aegis proposal features."""

import unittest
from types import SimpleNamespace

import numpy as np

from negfpp.aegis_dyson import green_residual, scan_first_step
from negfpy.anharmonic.transverse_channel_feedback import ChannelSpectrum


def adj(x):
    return x.conj().swapaxes(-1, -2)


class AegisDysonTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(319)

    def matrix(self, *shape):
        return self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)

    def test_supported_residual_matches_full_dyson_including_inactive_paths(self):
        # Complex non-diagonal operators and an unordered proper subset.
        k = 3 * np.eye(5) + 0.1 * self.matrix(2, 19, 5, 5)
        sources = self.matrix(2, 2, 19, 5, 5)
        insertions = 0.03 * self.matrix(3, 2, 19, 3, 3)
        row, col = np.ix_([3, 0, 4], [3, 0, 4])
        r = np.linalg.inv(k)
        cd = r @ sources @ adj(r)
        green = ChannelSpectrum(r[..., row, col], *cd[..., row, col])
        k[..., row, col] -= insertions[0]
        sources[..., row, col] += insertions[1:]
        new = np.linalg.inv(k)
        expected = (new @ sources @ adj(new) - cd)[..., row, col]
        expected[1] *= 0.5
        count = {}
        features = green_residual(green, ChannelSpectrum(*insertions), counter=count)
        np.testing.assert_allclose(features, expected, rtol=1e-12, atol=1e-14)
        self.assertEqual(count["solves"], 38)

    def test_scan_matches_dense_complex_unfolding(self):
        grid = SimpleNamespace(n_points=9, zero_index=4)
        v = self.matrix(3, 3, 2, 2, 2)
        vertex = SimpleNamespace(
            mesh=SimpleNamespace(n_qpoints=3), ndof=2, coefficients=v
        )
        g = self.matrix(3, 3, 9, 2, 2)
        y = 0.1 * self.matrix(3, 3, 9, 2, 2)
        result = scan_first_step(
            grid,
            vertex,
            ChannelSpectrum(*g),
            ChannelSpectrum(*y),
            alphas=(0.25, 0.5, 0.75),
        )
        self.assertEqual(result["solves"], 45)
        for row in result["scan"]:
            a = row["alpha"]
            expected = 0.0
            for q in range(3):
                b = v[:, q].swapaxes(-1, -2).reshape(-1, 2)
                r, c, d = g[:, q, 4:]
                dr, dc, dd = a * y[:, q, 4:]
                u = np.linalg.inv(np.eye(2) - r @ dr)
                new = u @ r
                for weight, old, change in ((1.0, c, dc), (0.25, d, dd)):
                    updated = u @ old @ adj(u) + new @ change @ adj(new)
                    expected += weight * np.linalg.norm(b @ updated @ adj(b)) ** 2
            np.testing.assert_allclose(row["score"], np.sqrt(expected), rtol=1e-13)
        self.assertEqual(
            result["alpha"], min(result["scan"], key=lambda x: x["score"])["alpha"]
        )

    def test_singular_candidate_empty_support_and_resource_limits(self):
        grid = SimpleNamespace(n_points=3, zero_index=1)
        vertex = SimpleNamespace(
            mesh=SimpleNamespace(n_qpoints=1),
            ndof=1,
            coefficients=np.ones((1, 1, 1, 1, 1), complex),
        )
        s = ChannelSpectrum(*np.ones((3, 1, 3, 1, 1), complex))
        scan = scan_first_step(grid, vertex, s, s, alphas=(1, 0.5))
        self.assertEqual(scan["solves"], 4)
        self.assertEqual(scan["alpha"], 0.5)
        for limit in (dict(deadline=0), dict(max_points=1)):
            scan = scan_first_step(grid, vertex, s, s, **limit)
            self.assertEqual(scan["solves"], 0)
            self.assertIsNone(scan["alpha"])
        with self.assertRaises(TimeoutError):
            green_residual(s, s, deadline=0)
        empty = ChannelSpectrum(*np.empty((3, 1, 3, 0, 0), complex))
        count = {}
        self.assertEqual(green_residual(empty, empty, counter=count).size, 0)
        self.assertEqual(count["solves"], 0)
