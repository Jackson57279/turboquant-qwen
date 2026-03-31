"""Random orthogonal rotation for TurboQuant.

The key insight of TurboQuant is that after applying a random orthogonal rotation
to any unit vector in S^{d-1}, each coordinate's distribution becomes identical
and follows Beta((d-1)/2, (d-1)/2) on [-1, 1]. This allows using a single
precomputed codebook for all vectors regardless of their original distribution.

Two implementations:
1. QRRotation: dense orthogonal matrix via QR decomposition (simpler, O(d^2) memory).
2. FastHadamardRotation: structured Hadamard transform (O(d) memory, faster for large d).

For video tensors we add a specialized rotation strategy that respects frame
structure while decorrelating spatial-temporal coordinates.
"""

import math
from typing import Optional

import torch


class RandomRotation:
    """Random orthogonal rotation applied to vectors before quantization.

    Any orthogonal rotation on S^{d-1} produces the same Beta-distributed
    coordinates. This base class defines the interface.
    """

    def __init__(self, d: int, seed: int = 0, device: Optional[str] = None):
        """
        Parameters
        ----------
        d : int
            Vector dimension.
        seed : int
            Random seed for reproducible rotations.
        device : str, optional
            Device for rotation matrix storage. Defaults to CPU for small d,
            GPU for large d.
        """
        self.d = d
        self.seed = seed
        self.device = device or "cpu"

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        """Apply forward rotation: x_rot = R @ x."""
        raise NotImplementedError

    def derotate(self, x_rot: torch.Tensor) -> torch.Tensor:
        """Apply inverse rotation: x = R^T @ x_rot."""
        raise NotImplementedError


class QRRotation(RandomRotation):
    """Orthogonal rotation via QR decomposition of a random Gaussian matrix.

    This uses O(d^2) memory for the rotation matrix but is simple and correct.
    The QR decomposition of a d x d Gaussian matrix produces a uniform sample
    from the orthogonal group O(d).
    """

    _R: Optional[torch.Tensor] = None

    def __init__(self, d: int, seed: int = 0, device: Optional[str] = None):
        super().__init__(d, seed, device)
        self._build()

    def _build(self):
        """Build the orthogonal matrix R from QR decomposition."""
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        A = torch.randn(self.d, self.d, generator=rng, dtype=torch.float32, device=self.device)
        Q, R_qr = torch.linalg.qr(A)

        # Ensure uniform sampling from O(d): R_qr diagonal should be positive
        signs = torch.sign(torch.diag(R_qr))
        Q = Q * signs[None, :]
        self._R = Q

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        R = self._R
        if R.device != x.device:
            R = R.to(x.device)

        # x: (..., d) -> rotate last dim
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.d)
        x_rot = x_flat @ R.T  # (batch, d) @ (d, d) -> (batch, d)
        return x_rot.reshape(orig_shape)

    def derotate(self, x_rot: torch.Tensor) -> torch.Tensor:
        R = self._R
        if R.device != x_rot.device:
            R = R.to(x_rot.device)

        orig_shape = x_rot.shape
        x_flat = x_rot.reshape(-1, self.d)
        x = x_flat @ R  # R^T is R.T for orthogonal, but we need R^T @ x = x @ R
        return x.reshape(orig_shape)


class FastHadamardRotation(RandomRotation):
    """Structured rotation via Fast Walsh-Hadamard Transform + random signs.

    Uses O(d) memory (only random signs stored) and is faster for large d.
    Requires d to be a power of 2. If not, zero-pads to next power of 2.

    The FWHT is a series of butterfly operations that can be parallelized
    efficiently on GPU.
    """

    _signs: Optional[torch.Tensor] = None
    _padded_d: int = 0

    def __init__(self, d: int, seed: int = 0, device: Optional[str] = None):
        # For FWHT we need power-of-2 dimensions
        padded_d = 1
        while padded_d < d:
            padded_d *= 2

        # If d is not power-of-2, we'll use the dense QR approach as fallback
        if padded_d != d and d > 256:
            # Large non-power-of-2: fall back to QR
            self._qr_fallback = QRRotation(d, seed, device)
            self._use_qr = True
            return

        super().__init__(d, seed, device)
        self._use_qr = False
        self._padded_d = padded_d

        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        self._signs = (
            (torch.randn(self._padded_d, generator=rng, device=self.device) > 0)
            .float() * 2 - 1
        )  # ±1

    @staticmethod
    def _fwht(x: torch.Tensor) -> torch.Tensor:
        """Fast Walsh-Hadamard Transform in-place style."""
        h = x.shape[-1]
        orig_shape = x.shape
        x = x.view(-1, h)

        # Iterative butterfly
        stride = 1
        while stride < h:
            x = x.view(-1, stride, 2, h // (2 * stride)).transpose(1, 2)
            a, b = x.unbind(dim=1)
            x = torch.stack([a + b, a - b], dim=1).view(-1, h)
            stride *= 2

        # Normalize by sqrt(d) to preserve energy
        x = x / math.sqrt(h)
        return x.view(orig_shape)

    def _hadamard_transform(self, x: torch.Tensor) -> torch.Tensor:
        """Apply FWHT with normalization."""
        import math

        h = x.shape[-1]
        orig_shape = x.shape
        x_flat = x.view(-1, h)

        # Iterative butterfly
        x = x_flat.clone()
        stride = 1
        while stride < h:
            half = x.view(-1, h // (2 * stride), 2 * stride, 2)
            left = half[..., 0]
            right = half[..., 1]
            half_res = torch.stack([left + right, left - right], dim=-1)
            x = half_res.view(-1, h)
            stride *= 2

        x = x / math.sqrt(h)
        return x.view(orig_shape)

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_qr:
            return self._qr_fallback.rotate(x)  # type: ignore

        signs = self._signs
        if signs.device != x.device:
            signs = signs.to(x.device)

        # Pad if needed
        orig_shape = x.shape
        needs_padding = self._padded_d > self.d

        if needs_padding:
            pad_amount = self._padded_d - self.d
            x = torch.nn.functional.pad(x, (0, pad_amount), "constant", 0.0)

        # Apply random signs
        x = x * signs

        # Apply FWHT
        x_rot = self._hadamard_transform(x)

        if needs_padding:
            x_rot = x_rot[..., : self.d]

        return x_rot

    def derotate(self, x_rot: torch.Tensor) -> torch.Tensor:
        if self._use_qr:
            return self._qr_fallback.derotate(x_rot)  # type: ignore

        # For Hadamard: H is symmetric and H^2 = I (up to normalization)
        # So derotation = apply FWHT, multiply signs, unpad
        signs = self._signs
        if signs.device != x_rot.device:
            signs = signs.to(x_rot.device)

        needs_padding = self._padded_d > self.d

        if needs_padding:
            pad_amount = self._padded_d - self.d
            x_rot = torch.nn.functional.pad(x_rot, (0, pad_amount), "constant", 0.0)

        x = self._hadamard_transform(x_rot)
        x = x * signs

        if needs_padding:
            x = x[..., : self.d]

        return x
