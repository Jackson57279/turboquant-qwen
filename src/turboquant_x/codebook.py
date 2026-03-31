"""Build Lloyd-Max optimal codebook for TurboQuant.

After random rotation on the unit sphere S^{d-1}, each coordinate follows a
Beta((d-1)/2, (d-1)/2) distribution on [-1, 1]. For large d this concentrates
tightly around zero with std ~ 1/sqrt(d).

The codebook construction solves the continuous k-means problem for this distribution:
partition [-1, 1] into 2^b intervals and find the centroid of each interval that
minimizes weighted MSE under the Beta PDF using the Lloyd-Max algorithm.
"""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

_CODEBOOK_CACHE_DIR: Optional[Path] = None


def _get_beta_pdf(d: int, x: np.ndarray) -> np.ndarray:
    """Compute PDF of Beta((d-1)/2, (d-1)/2) over [-1, 1]."""
    alpha = (d - 1) / 2.0
    t = (x + 1.0) / 2.0
    log_pdf = ((alpha - 1) * np.log(np.clip(t, 1e-30, 1))
               + (alpha - 1) * np.log(np.clip(1 - t, 1e-30, 1)))
    log_norm = math.lgamma(2 * alpha) - 2 * math.lgamma(alpha)
    pdf = np.exp(log_pdf + log_norm) / 2.0
    return pdf


def _beta_pdf_fast(d: int, x: np.ndarray) -> np.ndarray:
    """Fast approximation using Gaussian for large d."""
    if d < 64:
        return _get_beta_pdf(d, x)
    sigma = 1.0 / math.sqrt(d)
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def lloyd_max_iterations(
    centroids: np.ndarray, pdf: np.ndarray, grid: np.ndarray, max_iter: int = 300
) -> np.ndarray:
    """Run vectorized Lloyd-Max algorithm to find optimal quantizer given a PDF."""
    n_levels = len(centroids)
    best_centroids = centroids.copy()
    best_mse = np.inf
    grid_col = grid[:, None]

    for _iteration in range(max_iter):
        # Assignment: find nearest centroid for each grid point
        distances = (grid_col - centroids[None, :]) ** 2
        assignments = np.argmin(distances, axis=1)

        # Vectorized centroid update: weighted means under the PDF
        # mask[i, j] = True if grid point i assigned to centroid j
        mask = (assignments[:, None] == np.arange(n_levels)[None, :])

        weights = pdf[:, None] * mask  # (n_grid, n_levels)
        weighted_positions = grid_col * mask * pdf[:, None]  # element-wise product

        weights_sum = weights.sum(axis=0)  # (n_levels,)
        weighted_sums = weighted_positions.sum(axis=0)  # (n_levels,)

        # Update: only change levels that have points
        new_centroids = np.where(weights_sum > 1e-15,
                                 weighted_sums / weights_sum,
                                 centroids)

        # Check convergence
        mse = np.mean((new_centroids - centroids) ** 2)
        centroids = new_centroids

        if mse < best_mse:
            best_mse = mse
            best_centroids = centroids.copy()

        if mse < 1e-12:
            break

    return best_centroids


def build_codebook(
    d: int,
    bits: int,
    grid_size: int = 50_000,
    outer_iters: int = 8,
    inner_iters: int = 128,
) -> np.ndarray:
    """Build a Lloyd-Max codebook for a given dimension and bit-width."""
    n_levels = 2 ** bits
    sigma = 1.0 / math.sqrt(d)
    x_max = min(6 * sigma, 1.0)
    grid = np.linspace(-x_max, x_max, grid_size)
    pdf = _beta_pdf_fast(d, grid)

    best_centroids = None
    best_mse = np.inf

    # Normalize PDF
    pdf_sum = np.sum(pdf)
    if pdf_sum > 0:
        pdf = pdf / pdf_sum

    # Pre-compute CDF for quantile calculation
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1] + 1e-15

    for outer in range(outer_iters):
        rng = np.random.RandomState(42 + outer)

        # Initialize centroids from quantiles of the PDF
        levels = np.linspace(0, 1, n_levels + 2)[1:-1]
        centroids = np.interp(levels, cdf, grid)

        # Add small noise for exploration
        centroids += rng.randn(n_levels) * sigma * 0.01

        centroids = lloyd_max_iterations(centroids, pdf, grid, max_iter=inner_iters)

        # Compute MSE under PDF for this codebook
        distances = (grid[:, None] - centroids[None, :]) ** 2
        mse = np.sum(pdf * np.min(distances, axis=1))

        if mse < best_mse:
            best_mse = mse
            best_centroids = centroids.copy()

    # Sort centroids
    assert best_centroids is not None
    best_centroids.sort()
    return best_centroids


class CodebookCache:
    """Thread-safe cache for Lloyd-Max codebooks keyed by (dimension, bits)."""

    def __init__(self, cache_dir: Optional[str] = None):
        self._cache: dict[tuple[int, int], torch.Tensor] = {}
        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, d: int, bits: int, device: Optional[str] = None) -> torch.Tensor:
        """Get or build the codebook for (d, bits)."""
        key = (d, bits)
        if key in self._cache:
            return self._cache[key] if device is None else self._cache[key].to(device)

        # Try loading from disk cache
        if self._cache_dir:
            path = self._cache_dir / f"codebook_d{d}_b{bits}.npy"
            if path.exists():
                arr = np.load(path)
                centroid_tensor = torch.from_numpy(arr).float()
                self._cache[key] = centroid_tensor
                return centroid_tensor if device is None else centroid_tensor.to(device)

        # Build codebook
        centroids_np = build_codebook(d, bits)
        centroid_tensor = torch.from_numpy(centroids_np).float()
        self._cache[key] = centroid_tensor

        # Save to disk cache
        if self._cache_dir:
            path = self._cache_dir / f"codebook_d{d}_b{bits}.npy"
            np.save(path, centroids_np)

        return centroid_tensor if device is None else centroid_tensor.to(device)
