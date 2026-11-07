from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _array(value: object, name: str, ndim: int) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions; got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return result


def _features(value: object, dimension: int | None = None) -> np.ndarray:
    result = _array(value, "features", 2)
    if result.shape[0] < 2 or result.shape[1] < 1:
        raise ValueError("features require at least two rows and one column")
    if dimension is not None and result.shape[1] != dimension:
        raise ValueError(
            f"feature dimension {result.shape[1]} does not match reference {dimension}"
        )
    return result


def _roundoff_tolerance(dimension: int, scale: float) -> float:


    return 64.0 * np.finfo(np.float64).eps * max(1, dimension) * max(1.0, scale)


def _stats(mean: object, covariance: object) -> Tuple[np.ndarray, np.ndarray]:
    mu = _array(mean, "mean", 1)
    cov = _array(covariance, "covariance", 2)
    dimension = len(mu)
    if dimension < 1 or cov.shape != (dimension, dimension):
        raise ValueError("covariance must be square and match the nonempty mean")
    tolerance = _roundoff_tolerance(dimension, float(np.max(np.abs(cov))))
    if float(np.max(np.abs(cov - cov.T))) > tolerance:
        raise ValueError("covariance is not symmetric within floating-point tolerance")
    return mu, (cov + cov.T) * 0.5


def _checked_psd_eigenvalues(values: np.ndarray, dimension: int) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ArithmeticError("covariance eigendecomposition returned nonfinite values")
    scale = float(np.max(np.abs(values))) if len(values) else 0.0
    tolerance = _roundoff_tolerance(dimension, scale)
    if len(values) and float(np.min(values)) < -tolerance:
        raise ValueError(
            "covariance or covariance product is not positive semidefinite "
            f"(minimum eigenvalue {float(np.min(values)):.6g}, tolerance {tolerance:.6g})"
        )


    return np.where(values > tolerance, values, 0.0)


def _root_trace(matrix: np.ndarray, maximum_rank: int | None = None) -> float:
    if not np.isfinite(matrix).all():
        raise ArithmeticError("covariance product overflowed")
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) * 0.5)
    eigenvalues = _checked_psd_eigenvalues(eigenvalues, len(eigenvalues))
    if maximum_rank is not None and maximum_rank < len(eigenvalues):


        eigenvalues = eigenvalues[-maximum_rank:] if maximum_rank else eigenvalues[:0]
    return float(np.sqrt(eigenvalues).sum())


def _finish(mean_term: float, trace_generated: float, trace_real: float, cross: float) -> float:
    terms = (mean_term, trace_generated, trace_real, cross)
    if not all(math.isfinite(value) for value in terms):
        raise ArithmeticError("Fréchet distance overflowed")
    distance = mean_term + trace_generated + trace_real - 2.0 * cross


    tolerance = 1e-7 * max(1.0, abs(mean_term) + abs(trace_generated) + abs(trace_real))
    if distance < -tolerance:
        raise ArithmeticError(
            f"Fréchet distance is materially negative ({distance:.6g}); check statistics"
        )
    return float(max(0.0, distance))


def gaussian(features: object) -> Tuple[np.ndarray, np.ndarray]:

    values = _features(features)
    mean = values.mean(axis=0)
    centered = values - mean
    covariance = centered.T @ centered / (len(values) - 1)
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ArithmeticError("feature statistics overflowed")
    return mean, (covariance + covariance.T) * 0.5


class GaussianReference:


    def __init__(self, mean: object, covariance: object):
        mu, cov = _stats(mean, covariance)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        eigenvalues = _checked_psd_eigenvalues(eigenvalues, len(mu))
        keep = eigenvalues > 0
        self.mean = mu.copy()
        self.covariance = cov.copy()
        self.dimension = len(mu)
        self.trace = float(np.trace(cov))
        self._basis = eigenvectors[:, keep]
        self._scales = np.sqrt(eigenvalues[keep])
        self.rank = int(keep.sum())
        self.mean.setflags(write=False)
        self.covariance.setflags(write=False)

    @classmethod
    def from_features(cls, features: object) -> "GaussianReference":

        return cls(*gaussian(features))

    def _covariance_cross_trace(self, covariance: np.ndarray) -> float:
        if not self.rank:
            return 0.0
        projected = self._basis.T @ covariance @ self._basis
        product = projected * self._scales[:, None] * self._scales[None, :]
        return _root_trace(product)

    def distance_to_stats(self, mean: object, covariance: object) -> float:

        mu, cov = _stats(mean, covariance)
        if len(mu) != self.dimension:
            raise ValueError("the two Gaussian dimensions do not match")
        _checked_psd_eigenvalues(np.linalg.eigvalsh(cov), self.dimension)
        delta = mu - self.mean
        mean_term = float(delta @ delta)

        if np.array_equal(cov, self.covariance):
            return mean_term
        return _finish(mean_term, float(np.trace(cov)), self.trace,
                       self._covariance_cross_trace(cov))

    def fid(self, features: object) -> float:

        values = _features(features, self.dimension)
        mean = values.mean(axis=0)
        centered = values - mean
        delta = mean - self.mean
        mean_term = float(delta @ delta)
        trace_generated = float(np.sum(centered * centered) / (len(values) - 1))

        if len(values) < self.dimension:

            normalized = centered / math.sqrt(len(values) - 1)
            gram = normalized @ self.covariance @ normalized.T
            cross = _root_trace(gram, maximum_rank=min(len(values) - 1, self.rank))
        else:
            covariance = centered.T @ centered / (len(values) - 1)
            cross = self._covariance_cross_trace(covariance)
        return _finish(mean_term, trace_generated, self.trace, cross)


def frechet(mean1: object, cov1: object, mean2: object, cov2: object) -> float:


    return GaussianReference(mean2, cov2).distance_to_stats(mean1, cov1)


def fid_from_features(features: object, real_mean: object, real_cov: object) -> float:

    return GaussianReference(real_mean, real_cov).fid(features)

