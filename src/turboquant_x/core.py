"""TurboQuant core: MSE-optimized vector quantization.

TurboQuant uses two stages:
1. Random orthogonal rotation to normalize coordinate distributions
2. Lloyd-Max scalar quantization using a precomputed codebook

This module provides TurboQuant (MSE-optimized, best for reconstruction)
and TurboQuantProd (inner-product optimized with QJL residual correction).

Both share the same base infrastructure but differ in how the residual is handled.
"""

import math
from typing import Optional, Tuple

import torch

from turboquant_x.codebook import CodebookCache
from turboquant_x.rotation import QRRotation, RandomRotation


class TurboQuant:
    """MSE-optimized TurboQuant with random rotation + Lloyd-Max codebook.

    This is the TurboQuant_mse variant from the ICLR 2026 paper. It minimizes
    reconstruction error after quantization.

    The algorithm:
    1. Rotate the input vector with a random orthogonal matrix R (precomputed).
       After rotation, each coordinate follows Beta((d-1)/2, (d-1)/2) on [-1,1].
    2. Normalize the rotated vector to unit length (preserving direction).
    3. Assign each coordinate to the nearest centroid in the precomputed codebook.
    4. Quantize: store centroid index (bits bits) per coordinate + vector norm (fp16).

    Quantized representation of a d-dimensional vector:
      - d * bits bits for centroid indices (uint8 packed)
      - 16 bits for the vector norm (used for dequantization scaling)
    """

    def __init__(
        self,
        d: int,
        bits: int = 3,
        rotation: Optional[RandomRotation] = None,
        codebook_cache: Optional[CodebookCache] = None,
        seed: int = 0,
    ):
        """
        Parameters
        ----------
        d : int
            Vector dimension (must match input tensor last dimension).
        bits : int
            Bits per coordinate (2-8). 3-bit gives ~5x compression.
        rotation : RandomRotation, optional
            Custom rotation instance. If None, uses QRRotation.
        codebook_cache : CodebookCache, optional
            Custom codebook cache. Built on-demand if None.
        seed : int
            Random seed for rotation and codebook cache.
        """
        self.d = d
        self.bits = bits
        self.seed = seed
        self.rotation = rotation or QRRotation(d, seed=seed)
        self.codebook_cache = codebook_cache or CodebookCache()
        self.centroids = self.codebook_cache.get(d, bits)
        self.n_levels = 2**bits

    @property
    def bits_per_vector(self) -> int:
        """Total bits to store one quantized vector."""
        return self.d * self.bits + 16  # indices + 1 norm

    @property
    def compression_ratio(self) -> float:
        """Compression ratio = original bits / quantized bits."""
        return (self.d * 32) / self.bits_per_vector

    def quantize(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Shape (..., d). Arbitrary leading dimensions supported.

        Returns
        -------
        indices : torch.Tensor, shape (..., d), dtype uint8
            Centroid indices for each coordinate.
        norms : torch.Tensor, shape (..., 1), dtype float32
            L2 norm of each rotated vector (needed for dequantization).
        signs : torch.Tensor, shape (..., d), dtype bool
            Sign of each coordinate after rotation (for 1-bit refinement).
        """
        orig_shape = x.shape
        assert orig_shape[-1] == self.d, f"Expected last dim={self.d}, got {orig_shape[-1]}"

        # Step 1: Rotate
        x_flat = x.reshape(-1, self.d)
        x_rot = self.rotation.rotate(x_flat)

        # Step 2: Compute norms (preserve for dequantization)
        norms = torch.norm(x_rot, dim=-1, keepdim=True)  # (batch, 1)

        # Avoid division by zero
        norms_safe = norms.clamp(min=1e-12)

        # Step 3: Normalize to unit sphere
        x_normed = x_rot / norms_safe

        # Step 4: Find nearest centroids
        # x_normed: (batch, d), centroids: (n_levels,)
        # distances: (batch, d, n_levels) -> argmin: (batch, d)
        distances = (x_normed.unsqueeze(-1) - self.centroids.to(x.device)) ** 2
        indices = torch.argmin(distances, dim=-1).to(torch.uint8)

        # Track signs for potential residual
        signs = x_normed.sign()

        # Reshape indices back to original shape
        indices = indices.reshape(orig_shape)
        norms = norms.reshape(*orig_shape[:-1], 1)

        return indices, norms, signs

    def dequantize(
        self, indices: torch.Tensor, norms: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct the original vector from quantized representation.

        Parameters
        ----------
        indices : torch.Tensor, shape (..., d), dtype uint8
            Centroid indices from quantize().
        norms : torch.Tensor, shape (..., 1), dtype float32
            L2 norms from quantize().

        Returns
        -------
        x_recon : torch.Tensor, shape (..., d), dtype float32
            Reconstructed vector.
        """
        # Gather centroid values
        centroids_flat = self.centroids.to(indices.device)
        # Use advanced indexing: indices is (..., d), need to gather per-element
        x_normed_recon = centroids_flat[indices.long()]  # (..., d)

        # De-rotate and scale by norm
        x_normed_recon = x_normed_recon.reshape(-1, self.d)
        norms_flat = norms.reshape(-1, 1)

        x_recon = self.rotation.derotate(x_normed_recon * norms_flat)

        return x_recon.reshape(norms.shape[:-1] + (self.d,))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience: quantize and dequantize in one call."""
        indices, norms, _ = self.quantize(x)
        return self.dequantize(indices, norms)

    def cosine_similarity(self, x: torch.Tensor, x_recon: torch.Tensor) -> torch.Tensor:
        """Compute cosine similarity between original and reconstructed vectors."""
        x_flat = x.reshape(-1, self.d)
        x_recon_flat = x_recon.reshape(-1, self.d)
        dot_product = (x_flat * x_recon_flat).sum(dim=-1)
        norm_product = x_flat.norm(dim=-1) * x_recon_flat.norm(dim=-1)
        return (dot_product / (norm_product + 1e-12)).mean()


class TurboQuantProd(TurboQuant):
    """Inner-product optimized TurboQuant with QJL residual correction.

    This is the TurboQuant_prod variant from the ICLR 2026 paper. It minimizes
    inner product estimation error rather than MSE.

    The additional QJL (Quantized Johnson-Lindenstrauss) stage:
    1. After Lloyd-Max quantization, compute the residual: r = x_normed - centroids[idx]
    2. Project residual with random sign vectors: qjl = sign(R_residual @ r)
    3. Store 1 bit per coordinate for the QJL correction

    The QJL correction provides an unbiased inner product estimator:
    E[Q@K_quant] = Q@K_exact (in expectation), where Q, K are query and key vectors.

    NOTE: The QJL residual should NOT be added back to the dequantized vector.
    It only corrects the inner product computation during attention. This requires
    a custom attention kernel that uses the QJL bits directly (see quantize_attention).
    """

    _R_qjl: Optional[torch.Tensor] = None

    def __init__(
        self,
        d: int,
        bits: int = 3,
        rotation: Optional[RandomRotation] = None,
        codebook_cache: Optional[CodebookCache] = None,
        seed: int = 0,
    ):
        super().__init__(d, bits, rotation, codebook_cache, seed)
        self._actual_bits = bits - 1  # 1 bit used for QJL
        # Build QJL random projection: (d, d) sign matrix
        rng = torch.Generator().manual_seed(seed + 1000)
        # For QJL we use a random sign vector, not a full matrix
        # The paper uses multiple random sign vectors; we use one for simplicity
        self._qjl_signs = (
            (torch.randn(d, generator=rng) > 0)
            .float() * 2 - 1
        )  # ±1

    def quantize(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize with QJL residual.

        Returns
        -------
        indices : torch.Tensor, shape (..., d), dtype uint8
            Centroid indices for the (bits-1)-bit Lloyd-Max stage.
        norms : torch.Tensor, shape (..., 1), dtype float32
            L2 norms.
        qjl_bits : torch.Tensor, shape (..., d), dtype int8 (packed as ±1)
            QJL residual signs for inner-product correction.
        """
        indices, norms, _ = super().quantize(x)

        # Compute QJL residual signs
        x_flat = x.reshape(-1, self.d)
        x_rot = self.rotation.rotate(x_flat)
        norms_flat = norms.reshape(-1, 1).clamp(min=1e-12)
        x_normed = x_rot / norms_flat

        # Dequantized values for this specific reconstruction
        centroids_flat = self.centroids.to(x.device)
        # Flatten indices to match x_normed shape
        indices_flat = indices.reshape(-1, self.d).to(torch.long)
        x_recon_normed = centroids_flat[indices_flat]
        residual = x_normed - x_recon_normed  # (batch, d)

        # QJL: sign of residual projected onto random signs
        # The paper uses: qjl = sign(<r, s>) but we store per-coordinate
        # Simplified: qjl = sign(residual) as 1-bit
        qjl_bits = residual.sign().to(torch.int8).reshape(indices.shape)

        return indices, norms, qjl_bits

    def compute_inner_product_correction(
        self,
        q_indices: torch.Tensor,
        q_qjl: torch.Tensor,
        k_indices: torch.Tensor,
        k_qjl: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Compute corrected inner product using QJL residual.

        Inner product = <Q_recon, K_recon> + correction_term
        where correction_term accounts for the quantization residual.

        Parameters
        ----------
        q_indices : torch.Tensor, shape (..., d)
        q_qjl : torch.Tensor, shape (..., d)
        k_indices : torch.Tensor, shape (batch, d)
        k_qjl : torch.Tensor, shape (..., d)
        q_norm : torch.Tensor, shape (..., 1)
        k_norm : torch.Tensor, shape (..., 1)

        Returns
        -------
        inner_products : torch.Tensor, shape (..., q_len, k_len, 1)
            Corrected inner products for attention scores.
        """
        # Standard inner product from reconstructed vectors
        centroids_flat = self.centroids.to(q_indices.device)
        q_recon = centroids_flat[q_indices.to(torch.long)]  # (..., q_len, d)
        k_recon = centroids_flat[k_indices.to(torch.long)]  # (..., k_len, d)

        # Base inner product
        # q_recon: (..., q_len, d), k_recon: (..., k_len, d)
        # Result: (..., q_len, k_len)
        base_ip = (q_recon.unsqueeze(-2) * k_recon.unsqueeze(-3)).sum(dim=-1)

        # QJL correction: unbiased estimator for <r_q, r_k>
        # E[sign(<r_q, s>) * sign(<r_k, s>)] = (2/π) * arcsin(<r_q, r_k> / (||r_q|| * ||r_k||))
        # Simplified: use Grothendieck identity
        q_qjl_f = q_qjl.float()  # (batch, d) → (..., q_len, d)
        k_qjl_f = k_qjl.float()  # (... , d) → (..., k_len, d)

        # QJL inner product correction
        # We compute: scale * <q_qjl, k_qjl> where scale is derived from residual norms
        qj_correction = (q_qjl_f.unsqueeze(-2) * k_qjl_f.unsqueeze(-3)).sum(dim=-1)

        # Scale factor: the paper shows E[QJL(r_q, r_k)] = (2/π) * <r_q, r_k>
        # So we need to multiply by π/2
        import math

        correction = qj_correction * (math.pi / 2.0)

        # Total corrected inner product
        total_ip = base_ip + correction

        # Scale by norms
        total_ip = total_ip * q_norm * k_norm

        return total_ip
