import sys
import unittest
from pathlib import Path

import numpy as np

try:
    from scipy.linalg import sqrtm
except ImportError:
    sqrtm = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import GaussianReference, fid_from_features, frechet, gaussian


def product_eigen_reference(mean1, cov1, mean2, cov2):

    eigenvalues = np.linalg.eigvals(cov1 @ cov2)
    if np.max(np.abs(eigenvalues.imag)) > 1e-7:
        raise AssertionError("test reference is unexpectedly complex")
    cross = np.sqrt(np.maximum(eigenvalues.real, 0.0)).sum()
    return float(np.sum((mean1 - mean2) ** 2) + np.trace(cov1) + np.trace(cov2) - 2 * cross)


class FIDTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(180)

    def test_unbiased_covariance_and_single_feature(self):
        data = np.array([[1.0], [3.0], [5.0]])
        mean, covariance = gaussian(data)
        np.testing.assert_array_equal(mean, [3.0])
        np.testing.assert_array_equal(covariance, [[4.0]])
        np.testing.assert_allclose(covariance, np.atleast_2d(np.cov(data.T)))

    def test_diagonal_analytic_distance(self):
        mean1 = np.array([1.0, -2.0, 3.0])
        mean2 = np.array([-1.0, 0.0, 3.0])
        variances1 = np.array([0.0, 1.0, 9.0])
        variances2 = np.array([4.0, 4.0, 1.0])
        expected = np.sum((mean1 - mean2) ** 2) + np.sum(
            (np.sqrt(variances1) - np.sqrt(variances2)) ** 2)
        self.assertAlmostEqual(frechet(mean1, np.diag(variances1), mean2,
                                      np.diag(variances2)), expected, places=12)

    def test_random_spd_matches_independent_product(self):
        for dimension in (1, 3, 12):
            a = self.rng.normal(size=(dimension, dimension))
            b = self.rng.normal(size=(dimension, dimension))
            ca = a @ a.T + np.eye(dimension)
            cb = b @ b.T + np.eye(dimension)
            ma, mb = self.rng.normal(size=(2, dimension))
            expected = product_eigen_reference(ma, ca, mb, cb)
            self.assertAlmostEqual(frechet(ma, ca, mb, cb), expected, places=9)
            self.assertAlmostEqual(frechet(mb, cb, ma, ca), expected, places=9)

    @unittest.skipIf(sqrtm is None, "SciPy is optional for this independent reference check")
    def test_matches_scipy_matrix_square_root(self):
        for n, dimension in ((8, 32), (80, 32)):
            real = self.rng.normal(size=(100, dimension))
            generated = self.rng.normal(size=(n, dimension)) + 0.1
            ma, ca = gaussian(generated)
            mb, cb = gaussian(real)
            cross = np.trace(sqrtm(ca @ cb))
            self.assertLess(abs(cross.imag), 1e-5)
            expected = float(np.sum((ma - mb) ** 2) + np.trace(ca)
                             + np.trace(cb) - 2 * cross.real)
            self.assertAlmostEqual(fid_from_features(generated, mb, cb), expected, places=5)

    def test_roundoff_indefiniteness_and_asymmetry_are_tolerated(self):
        mean = np.zeros(3)
        covariance = np.diag([-1e-14, 1.0, 4.0])
        covariance[0, 1] = 1e-14
        reference = GaussianReference(mean, covariance)
        self.assertEqual(reference.rank, 2)
        expected = frechet(mean, np.diag([0.0, 1.0, 4.0]), mean, np.eye(3))
        self.assertAlmostEqual(reference.distance_to_stats(mean, np.eye(3)), expected, places=10)

    def test_low_rank_features_match_full_covariance(self):
        for n, dimension in ((2, 8), (7, 30), (19, 48)):
            real = self.rng.normal(size=(dimension * 4, dimension))
            generated = self.rng.normal(size=(n, dimension)) + 0.3
            reference = GaussianReference.from_features(real)
            expected = frechet(*gaussian(generated), *gaussian(real))
            self.assertAlmostEqual(reference.fid(generated), expected, places=7)

    def test_full_rank_features_match_full_covariance(self):
        real = self.rng.normal(size=(100, 8))
        generated = self.rng.normal(size=(70, 8))
        expected = frechet(*gaussian(generated), *gaussian(real))
        self.assertAlmostEqual(fid_from_features(generated, *gaussian(real)), expected, places=10)

    def test_singular_identical_statistics_and_translation(self):
        data = self.rng.normal(size=(5, 20))
        mu, cov = gaussian(data)
        self.assertEqual(frechet(mu, cov, mu, cov), 0.0)
        shift = np.full(20, 0.5)
        self.assertAlmostEqual(frechet(mu + shift, cov, mu, cov), 5.0, places=12)
        self.assertAlmostEqual(fid_from_features(data + shift, mu, cov), 5.0, places=7)
        self.assertAlmostEqual(fid_from_features(data, mu, cov), 0.0, places=7)

    def test_constant_generated_features(self):
        real = self.rng.normal(size=(50, 12))
        generated = np.full((5, 12), 2.0)
        mean, covariance = gaussian(real)
        expected = float(np.sum((2 - mean) ** 2) + np.trace(covariance))
        self.assertAlmostEqual(fid_from_features(generated, mean, covariance), expected, places=10)

    def test_orthogonal_covariance_supports(self):
        zeros = np.zeros(4)
        c1 = np.diag([1.0, 2.0, 0.0, 0.0])
        c2 = np.diag([0.0, 0.0, 3.0, 4.0])
        self.assertAlmostEqual(frechet(zeros, c1, zeros, c2), 10.0, places=12)

    def test_duplicate_rows_and_rank_deficient_reference(self):
        real = np.tile(np.arange(8, dtype=float), (4, 1))
        generated = np.vstack([np.ones(8), np.ones(8), np.zeros(8)])
        expected = frechet(*gaussian(generated), *gaussian(real))
        self.assertAlmostEqual(fid_from_features(generated, *gaussian(real)), expected, places=10)

    def test_invalid_inputs_fail(self):
        for bad in (np.zeros((1, 4)), np.zeros((3, 0)), np.array([[0.0], [np.nan]])):
            with self.assertRaises(ValueError):
                gaussian(bad)
        with self.assertRaises(ValueError):
            GaussianReference(np.zeros(2), [[1, 2], [2, 1]])
        with self.assertRaises(ValueError):
            GaussianReference(np.zeros(2), [[1, 0.1], [0, 1]])
        with self.assertRaises(ValueError):
            GaussianReference(np.zeros(2), np.eye(3))
        with self.assertRaises(ValueError):
            GaussianReference(np.zeros(2), np.eye(2)).fid(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            frechet(np.zeros(2), [[1, 2], [2, 1]], np.zeros(2), np.zeros((2, 2)))

    def test_reference_owns_statistics(self):
        mean, covariance = gaussian(self.rng.normal(size=(50, 5)))
        reference = GaussianReference(mean, covariance)
        expected = reference.fid(np.zeros((4, 5)))
        mean[:] = 99
        covariance[:] = 0
        self.assertEqual(reference.fid(np.zeros((4, 5))), expected)


if __name__ == "__main__":
    unittest.main()
