"""Checks for the NumPy statistical helpers using synthetic data."""

import unittest

import numpy as np

from src.analysis.stats import (
    bootstrap_difference,
    holm_correction,
    observed_difference,
    permutation_test_difference,
)


class StatsTests(unittest.TestCase):
    def test_bootstrap_no_difference(self):
        rng = np.random.default_rng(1)
        group = rng.binomial(1, 0.5, size=20_000)
        rest = rng.binomial(1, 0.5, size=20_000)
        low, high = bootstrap_difference(group, rest, n_boot=10_000, rng=rng)
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertLess(high - low, 0.03)

    def test_bootstrap_large_difference(self):
        rng = np.random.default_rng(2)
        group = rng.binomial(1, 0.7, size=5_000)
        rest = rng.binomial(1, 0.3, size=5_000)
        low, high = bootstrap_difference(group, rest, n_boot=10_000, rng=rng)
        observed = observed_difference(group, rest)
        self.assertAlmostEqual(observed, 0.4, delta=0.03)
        self.assertGreater(low, 0.35)
        self.assertLess(high, 0.45)

    def test_permutation_no_difference_not_significant(self):
        rng = np.random.default_rng(3)
        group = rng.binomial(1, 0.4, size=10_000)
        rest = rng.binomial(1, 0.4, size=10_000)
        p = permutation_test_difference(group, rest, n_perm=10_000, rng=rng)
        self.assertGreater(p, 0.05)

    def test_permutation_large_difference_significant(self):
        rng = np.random.default_rng(4)
        group = rng.binomial(1, 0.7, size=2_000)
        rest = rng.binomial(1, 0.3, size=2_000)
        p = permutation_test_difference(group, rest, n_perm=10_000, rng=rng)
        self.assertLess(p, 0.001)

    def test_permutation_handles_both_directions(self):
        rng = np.random.default_rng(5)
        higher = rng.binomial(1, 0.6, size=2_000)
        lower = rng.binomial(1, 0.4, size=2_000)
        baseline = rng.binomial(1, 0.5, size=2_000)
        p_high = permutation_test_difference(higher, baseline, n_perm=4_000, rng=rng)
        p_low = permutation_test_difference(lower, baseline, n_perm=4_000, rng=rng)
        self.assertLess(p_high, 0.001)
        self.assertLess(p_low, 0.001)

    def test_holm_correction(self):
        raw = np.array([0.01, 0.04, 0.03, 0.2])
        adjusted = holm_correction(raw)
        expected = np.array([0.04, 0.09, 0.09, 0.2])
        np.testing.assert_allclose(adjusted, expected, atol=1e-12)
        self.assertTrue(np.all(adjusted >= raw))
        self.assertTrue(np.all(adjusted <= 1.0))

    def test_holm_order_independent(self):
        raw = np.array([0.001, 0.02, 0.5])
        perm = np.array([2, 0, 1])
        a = holm_correction(raw)
        b = holm_correction(raw[perm])
        np.testing.assert_allclose(a[perm], b, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
