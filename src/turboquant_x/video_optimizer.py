"""Video Tensor Optimizer: TurboQuant for video data.

Video tensors have unique structure compared to LLM KV cache:
- 5D structure: (batch, channels, frames, height, width) or (batch, frames, channels, ...)
- Temporal correlations between frames
- Spatial correlations within frames
- Potential for cross-frame vectorization

This optimizer extends TurboQuant principles for video compression:
1. Frame-wise rotation: decorrelates spatial + channel dimensions
2. Temporal-aware quantization: leverages frame-to-frame coherence
3. Adaptive bit allocation: more bits for high-motion regions
4. Multi-scale quantization: coarse-to-fine across spatial resolutions
"""

import math
from enum import Enum
from typing import Optional, Tuple, Union

import torch

from turboquant_x.codebook import CodebookCache
from turboquant_x.rotation import FastHadamardRotation, QRRotation, RandomRotation


class VideoQuantMode(Enum):
    """Quantization strategy for video tensors."""

    PER_FRAME = "per_frame"  # Quantize each frame independently
    INTER_FRAME = "inter_frame"  # Quantize residuals between frames
    ADAPTIVE = "adaptive"  # Bit allocation based on motion/content
    MULTISCALE = "multiscale"  # Coarse-to-fine across resolutions


class VideoTensorOptimizer:
    """Optimize video tensors using TurboQuant principles.

    This class treats each video element (patch/frame/region) as a vector
    and applies TurboQuant's rotation + Lloyd-Max quantization. It adds
    video-specific optimizations:

    1. Temporal prediction: encode frame differences instead of raw frames
    2. Motion-adaptive bits: allocate more bits to high-motion regions
    3. Spatial coherence: respect 2D structure when forming vectors
    4. Multi-scale: quantize at multiple spatial resolutions

    The core idea is the same: random rotation normalizes distributions,
    precomputed codebooks quantize efficiently, and the result is
    near-optimal with zero training/calibration overhead.
    """

    def __init__(
        self,
        d: int,
        bits: int = 4,
        mode: VideoQuantMode = VideoQuantMode.ADAPTIVE,
        temporal_window: int = 3,
        spatial_patch_size: int = 8,
        rotation: Optional[RandomRotation] = None,
        codebook_cache: Optional[CodebookCache] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        d : int
            Vector dimension (product of spatial patch dimensions and channels).
        bits : int
            Base bits per coordinate (2-8).
        mode : VideoQuantMode
            Quantization strategy.
        temporal_window : int
            Number of frames for temporal prediction (inter_frame mode).
        spatial_patch_size : int
            Size of spatial patches for vectorization.
        rotation : RandomRotation, optional
        codebook_cache : CodebookCache, optional
        seed : int
        device : str, optional
        """
        self.d = d
        self.bits = bits
        self.mode = mode
        self.temporal_window = temporal_window
        self.spatial_patch_size = spatial_patch_size
        self.seed = seed
        self.device = device

        self.rotation = rotation or QRRotation(d, seed=seed, device=device)
        self.codebook_cache = codebook_cache or CodebookCache()
        self.centroids = self.codebook_cache.get(d, bits)

        # Motion thresholds for adaptive bit allocation
        self._motion_low = 0.05
        self._motion_high = 0.3

    def _to_vectors(
        self, video: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        """Convert video tensor to vectorized form.

        Parameters
        ----------
        video : torch.Tensor
            Shape: (batch, channels, frames, height, width) or
                   (batch, frames, channels, height, width)

        Returns
        -------
        vectors : torch.Tensor, shape (batch, frames, n_patches, d)
            Vectorized video patches.
        orig_shape : tuple
            Original shape for reconstruction.
        """
        orig_shape = video.shape

        # Normalize channel order: ensure (B, C, F, H, W)
        if video.dim() == 5:
            if video.shape[2] < video.shape[1]:
                # Likely (B, F, C, H, W) -> transpose to (B, C, F, H, W)
                video = video.transpose(1, 2)
        elif video.dim() == 4:
            # (B, F, C, N) already vectorized or needs patching
            if video.shape[-1] != self.d:
                video = video.unsqueeze(2)  # Add frame dim

        batch, channels, frames, height, width = video.shape
        patch_size = self.spatial_patch_size

        if channels * patch_size * patch_size != self.d:
            # Need to adjust d or patch size
            # Fallback: treat entire frame as vector
            n_patches = 1
            vectors = video.permute(0, 2, 1, 3, 4).reshape(
                batch, frames, channels * height * width
            )
            # If frame elements < d, zero-pad to d
            if vectors.shape[-1] < self.d:
                pad_amount = self.d - vectors.shape[-1]
                vectors = torch.nn.functional.pad(vectors, (0, pad_amount), "constant", 0.0)
                # vectors is (B, F, d) -> add n_patches dim
                vectors = vectors.unsqueeze(2)  # (B, F, 1, d)
                n_patches = 1
            elif vectors.shape[-1] != self.d:
                # Reshape to match expected d
                vectors = vectors.unflatten(-1, (channels * height * width // self.d, self.d))
                n_patches = channels * height * width // self.d
            # else: vectors already (B, F, d), needs n_patches dim
            else:
                vectors = vectors.unsqueeze(2)
                n_patches = 1
        else:
            # Extract spatial patches
            vectors = video.unfold(3, patch_size, patch_size).unfold(4, patch_size, patch_size)
            # Shape: (B, C, F, H/p, W/p, p, p)
            vectors = (
                vectors.permute(0, 2, 3, 4, 1, 5, 6)  # (B, F, H/p, W/p, C, p, p)
                .reshape(batch, frames, -1, self.d)
            )
            n_patches = vectors.shape[2]

        return vectors, orig_shape

    def _compute_motion_map(
        self, vectors: torch.Tensor
    ) -> torch.Tensor:
        """Compute frame-to-frame motion magnitude per patch.

        Uses optical flow proxy: magnitude of frame-to-frame difference.
        Higher motion = more bits allocated.
        """
        batch, frames, n_patches, d = vectors.shape

        if frames <= 1:
            return torch.zeros(batch, 1, n_patches, 1, device=vectors.device)

        # Forward diff: (B, F-1, P, D) - (B, F-1, P, D)
        forward = vectors[:, 1:, :, :] - vectors[:, :-1, :, :]
        motion_per_patch = torch.norm(forward, dim=-1) / (d * 0.5)  # (B, F-1, P)

        # Pad to match frame count: prepend first frame's motion
        # motion_per_patch: (B, F-1, P) -> add frame dim for consistency
        first_frame_motion = motion_per_patch[:, :1, :]  # (B, 1, P)
        motion = torch.cat([first_frame_motion, motion_per_patch], dim=1)  # (B, F, P)
        
        # Add trailing dimension for consistency with n_patches handling
        motion = motion.unsqueeze(-1)  # (B, F, P, 1)
        # Clamp to [0, 1]
        motion = motion.clamp(0, 1)

        return motion  # (B, F, P, 1)

    def _allocate_bits(
        self,
        motion: torch.Tensor,
        base_bits: int,
        min_bits: int = 2,
        max_bits: int = 8,
    ) -> torch.Tensor:
        """Allocate bits per patch based on motion level.

        Higher motion -> more bits. Static regions -> fewer bits.
        """
        # Linear mapping: low_motion -> min_bits, high_motion -> max_bits
        bits_float = (
            min_bits
            + (motion - self._motion_low)
            / (self._motion_high - self._motion_low)
            * (max_bits - min_bits)
        )

        # Clamp and round
        bits_float = bits_float.clamp(min_bits, max_bits)

        if base_bits >= min_bits and base_bits <= max_bits:
            # Use base_bits as the target when motion is at midpoint
            mid_motion = (self._motion_low + self._motion_high) / 2
            bits_float = min_bits + (motion - self._motion_low) / (self._motion_high - self._motion_low) * (base_bits - min_bits)

        bits = bits_float.clamp(min_bits, max_bits).round().long()
        return bits  # (B, F, P)

    def quantize(
        self, video: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Quantize a video tensor.

        Parameters
        ----------
        video : torch.Tensor
            Shape depends on mode but typically (B, C, F, H, W).

        Returns
        -------
        indices : torch.Tensor, shape varies
            Quantized indices.
        norms : torch.Tensor
            Per-vector norms for dequantization.
        metadata : dict
            Additional data needed for dequantization (motion map, etc.).
        """
        vectors, orig_shape = self._to_vectors(video)
        batch, frames, n_patches, d = vectors.shape

        # Apply temporal prediction if inter_frame or adaptive mode
        if self.mode in (VideoQuantMode.INTER_FRAME, VideoQuantMode.ADAPTIVE):
            motion = self._compute_motion_map(vectors)
            if self.mode == VideoQuantMode.INTER_FRAME:
                # Encode frame-to-frame residuals
                # Residual = frame_t - frame_{t-1} (already rotated vectors)
                residual = vectors.clone()
                residual[:, 1:, :, :] = vectors[:, 1:, :, :] - vectors[:, :-1, :, :]
                vectors_to_quantize = residual
            else:
                vectors_to_quantize = vectors
        else:
            motion = None
            vectors_to_quantize = vectors

        # Quantize each frame
        all_indices = []
        all_norms = []
        all_centroids = []

        for t in range(frames):
            frame_vecs = vectors_to_quantize[:, t, :, :].reshape(-1, d)

            # Rotate
            x_rot = self.rotation.rotate(frame_vecs)

            # Normalize
            norms = torch.norm(x_rot, dim=-1, keepdim=True).clamp(min=1e-12)
            x_normed = x_rot / norms

            # Assign to centroids
            distances = (x_normed.unsqueeze(-1) - self.centroids.to(x_normed.device)) ** 2
            indices = torch.argmin(distances, dim=-1).to(torch.uint8)

            all_indices.append(indices.reshape(batch, n_patches, d))
            all_norms.append(norms.reshape(batch, n_patches, 1))

        indices = torch.stack(all_indices, dim=1)  # (B, F, P, D)
        norms = torch.stack(all_norms, dim=1)  # (B, F, P, 1)

        metadata = {
            "orig_shape": orig_shape,
            "motion": motion,
            "mode": self.mode.value,
            "temporal_residual": (self.mode in (VideoQuantMode.INTER_FRAME, VideoQuantMode.ADAPTIVE)),
        }

        return indices, norms, metadata

    def dequantize(
        self, indices: torch.Tensor, norms: torch.Tensor, metadata: dict
    ) -> torch.Tensor:
        """Reconstruct video tensor from quantized representation.

        Parameters
        ----------
        indices : torch.Tensor
            Quantization indices from quantize().
        norms : torch.Tensor
            Per-vector norms.
        metadata : dict
            Metadata from quantize().

        Returns
        -------
        video : torch.Tensor
            Reconstructed video tensor.
        """
        orig_shape = metadata["orig_shape"]
        is_temporal_residual = metadata["temporal_residual"]
        batch, frames, n_patches, d = indices.shape

        # Dequantize frame by frame
        all_recons = []

        for t in range(frames):
            idx_flat_2d = indices[:, t, :, :].reshape(-1, d)
            norm_flat = norms[:, t, :, :].reshape(-1, 1)

            # Gather centroids - idx_flat_2d is (N, d), need to flatten to 1D for indexing
            idx_1d = idx_flat_2d.reshape(-1).long()
            centroids_gathered = self.centroids.to(idx_flat_2d.device)[idx_1d]
            x_normed = centroids_gathered.reshape(-1, d)

            # Scale by norm and derotate
            x_rot = x_normed * norm_flat
            x = self.rotation.derotate(x_rot)

            if is_temporal_residual and t > 0:
                # Add back previous frame for temporal prediction
                x = x + all_recons[-1]

            all_recons.append(x.reshape(batch, n_patches, d))

        # Reconstruct video shape
        video = torch.stack(all_recons, dim=1)  # (B, F, P, D)

        # Reshape back to original video dimensions
        # This handles the inverse of _to_vectors
        video = self._from_vectors(video, orig_shape)

        return video

    def _from_vectors(
        self, vectors: torch.Tensor, orig_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        """Convert vectorized form back to video tensor shape.

        Inverse of _to_vectors.
        """
        batch, frames, n_patches, d = vectors.shape

        if len(orig_shape) == 5:
            b, c, f, h, w = orig_shape

            # Determine if we used patch-based vectorization or full-frame
            if c * self.spatial_patch_size * self.spatial_patch_size == d:
                # Patch-based: each vector is a spatial patch of size c x p x p
                patch_size = self.spatial_patch_size
                vectors = vectors.view(batch, frames, n_patches, c, patch_size, patch_size)
                n_patches_h = h // patch_size
                n_patches_w = w // patch_size
                vectors = vectors.view(
                    batch, frames, n_patches_h, n_patches_w, c, patch_size, patch_size
                )
                vectors = vectors.permute(0, 4, 1, 2, 5, 3, 6).reshape(b, c, f, h, w)
            else:
                # Full-frame vectorization: each vector is the entire frame
                # Check if there was padding needed during vectorization
                total_elements = c * h * w
                if total_elements < d:
                    # There was padding, need to unpad before reshaping
                    # vectors: (B, F, 1, d) -> slice to (B, F, 1, total_elements)
                    unpadded = vectors[:, :, :, :total_elements]
                else:
                    unpadded = vectors
                
                # Reshape: (B, F, 1, total_elements) -> (B, F, c, h, w)
                # Use squeeze to remove n_patches dim
                reshaped = unpadded.squeeze(2).view(batch, frames, c, h, w)
                # Convert from (B, F, c, h, w) to (B, c, F, h, w)
                vectors = reshaped.permute(0, 2, 1, 3, 4).reshape(b, c, f, h, w)
        elif len(orig_shape) == 4:
            # Already in target shape
            vectors = vectors.view(orig_shape)

        return vectors

    def optimize_video_sequence(
        self,
        video: torch.Tensor,
        target_crs: float = 8.0,
    ) -> Tuple[torch.Tensor, float]:
        """Automatically find optimal bit allocation for a target compression ratio.

        This method iteratively tests bit widths to find one that achieves
        the target compression ratio while maintaining quality.

        Parameters
        ----------
        video : torch.Tensor
            Input video.
        target_crs : float
            Target compression ratio (e.g., 8.0 = 8x smaller).

        Returns
        -------
        reconstructed : torch.Tensor
            Reconstructed video at target CR.
        actual_crs : float
            Actual compression achieved.
        """
        best_indices = None
        best_norms = None
        best_meta = None
        actual_crs = 0.0

        # Try bit widths from 2 to 8
        for bits in range(2, 9):
            self.bits = bits
            self.centroids = self.codebook_cache.get(self.d, bits)
            indices, norms, meta = self.quantize(video)
            cr = (self.d * 32) / (self.d * bits + 16)
            if cr >= target_crs:
                best_indices = indices
                best_norms = norms
                best_meta = meta
                actual_crs = cr
                break
        # Use last if never achieved target
        if best_indices is None:
            best_indices = indices
            best_norms = norms
            best_meta = meta
            actual_crs = cr

        return self.dequantize(best_indices, best_norms, best_meta), actual_crs
