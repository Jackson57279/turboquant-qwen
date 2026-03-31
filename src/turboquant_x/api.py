"""Unified API: convenient functions for using TurboQuant-X.

This module provides factory functions and unified abstractions for:
1. KV cache quantization (for LLM inference)
2. Video tensor optimization
3. Semantic search vector quantization
"""

from typing import Optional

import torch

from turboquant_x.codebook import CodebookCache
from turboquant_x.core import TurboQuant, TurboQuantProd
from turboquant_x.rotation import RandomRotation
from turboquant_x.video_optimizer import VideoQuantMode, VideoTensorOptimizer


def create_turboquant(
    d: int,
    bits: int = 3,
    mode: str = "mse",
    seed: int = 0,
    codebook_cache: Optional[CodebookCache] = None,
    rotation: Optional[RandomRotation] = None,
) -> TurboQuant | TurboQuantProd:
    """Create a TurboQuant instance with the specified configuration.

    Parameters
    ----------
    d : int
        Vector dimension.
    bits : int
        Bits per coordinate (2-8).
    mode : str
        'mse' for reconstruction error (TurboQuant_mse, default).
        'prod' for inner-product error (TurboQuant_prod).
    seed : int
        Random seed for rotation and codebook cache.
    codebook_cache : CodebookCache, optional
    rotation : RandomRotation, optional

    Returns
    -------
    quantizer : TurboQuant or TurboQuantProd
        Configured quantizer instance.
    """
    if mode == "prod":
        return TurboQuantProd(d, bits, rotation, codebook_cache, seed)
    return TurboQuant(d, bits, rotation, codebook_cache, seed)


def create_video_optimizer(
    d: int,
    bits: int = 4,
    mode: str = "adaptive",
    seed: int = 42,
    **kwargs,
) -> VideoTensorOptimizer:
    """Create a VideoTensorOptimizer with the specified configuration.

    Parameters
    ----------
    d : int
        Vector dimension per patch (channels * patch_h * patch_w).
    bits : int
        Bits per coordinate (2-8).
    mode : str
        Quantization strategy: 'per_frame', 'inter_frame', 'adaptive', 'multiscale'.
    seed : int
    **kwargs : dict
        Additional kwargs passed to VideoTensorOptimizer (e.g., temporal_window, 
        spatial_patch_size, device).

    Returns
    -------
    optimizer : VideoTensorOptimizer
        Configured video optimizer instance.
    """
    mode_enum = VideoQuantMode(mode)
    return VideoTensorOptimizer(d, bits, mode_enum, seed=seed, **kwargs)


class QuantizedKVCache:
    """Drop-in replacement for KV cache using TurboQuant compression.

    This class wraps the TurboQuant quantizer and provides a simple interface
    for caching quantized keys and values during autoregressive generation.

    Usage:
        cache = QuantizedKVCache(d=256, bits=3)
        cache.update(keys, values)
        attn = cache.attention_with_quantized_keys(query)
    """

    def __init__(
        self,
        d: int,
        bits: int = 3,
        mode: str = "mse",
        seed: int = 0,
        max_seq_len: int = 8192,
    ):
        self.quantizer = create_turboquant(d, bits, mode, seed)
        self.d = d
        self.bits = bits
        self.max_seq_len = max_seq_len

        # Cache buffers
        self._k_indices: Optional[torch.Tensor] = None
        self._k_norms: Optional[torch.Tensor] = None
        self._v_indices: Optional[torch.Tensor] = None
        self._v_norms: Optional[torch.Tensor] = None
        self._seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def update(self, keys: torch.Tensor, values: torch.Tensor):
        """Add new kv cache and values.

        Parameters
        ----------
        keys : torch.Tensor, shape (batch, heads, new_tokens, d)
        values : torch.Tensor, shape (batch, heads, new_tokens, d)
        """
        batch, heads, new_tokens, d = keys.shape
        
        # Allocate buffers if needed
        if self._k_indices is None:
            total_len = self._seq_len + new_tokens
            self._k_indices = torch.zeros(
                batch, heads, total_len, d, dtype=torch.uint8, device=keys.device
            )
            self._k_norms = torch.zeros(
                batch, heads, total_len, 1, dtype=torch.float32, device=keys.device
            )
            self._v_indices = torch.zeros_like(self._k_indices)
            self._v_norms = torch.zeros_like(self._k_norms)
        
        # Expand buffers if needed
        if self._seq_len + new_tokens > self._k_indices.shape[2]:
            new_total = self._seq_len + new_tokens
            expand_factor = (new_total // self.max_seq_len + 1) * self.max_seq_len
            self._k_indices = torch.nn.functional.pad(
                self._k_indices, (0, 0, 0, expand_factor - self._k_indices.shape[2])
            )
            self._k_norms = torch.nn.functional.pad(
                self._k_norms, (0, 0, 0, expand_factor - self._k_norms.shape[2])
            )
            self._v_indices = torch.nn.functional.pad(
                self._v_indices, (0, 0, 0, expand_factor - self._v_indices.shape[2])
            )
            self._v_norms = torch.nn.functional.pad(
                self._v_norms, (0, 0, 0, expand_factor - self._v_norms.shape[2])
            )
        
        # Quantize and store
        k_idx, k_norm, _ = self.quantizer.quantize(
            keys.reshape(-1, d)
        )
        v_idx, v_norm, _ = self.quantizer.quantize(
            values.reshape(-1, d)
        )
        
        self._k_indices[:, :, self._seq_len:self._seq_len+new_tokens] = k_idx.reshape(batch, heads, new_tokens, d)
        self._k_norms[:, :, self._seq_len:self._seq_len+new_tokens] = k_norm.reshape(batch, heads, new_tokens, 1)
        self._v_indices[:, :, self._seq_len:self._seq_len+new_tokens] = v_idx.reshape(batch, heads, new_tokens, d)
        self._v_norms[:, :, self._seq_len:self._seq_len+new_tokens] = v_norm.reshape(batch, heads, new_tokens, 1)
        
        self._seq_len += new_tokens

    def get_kv(
        self, start: int = 0, end: Optional[int] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dequantized KV pairs in [start:end]."""
        idx = slice(start, end if end is not None else self._seq_len)
        
        k_recon = self.quantizer.dequantize(
            self._k_indices[:, :, idx].reshape(-1, self.d),
            self._k_norms[:, :, idx].reshape(-1, 1),
        )
        v_recon = self.quantizer.dequantize(
            self._v_indices[:, :, idx].reshape(-1, self.d),
            self._v_norms[:, :, idx].reshape(-1, 1),
        )
        
        batch, heads = self._k_indices.shape[:2]
        length = self._seq_len if end is None else end - start
        k_recon = k_recon.reshape(batch, heads, length, self.d)
        v_recon = v_recon.reshape(batch, heads, length, self.d)
        
        return k_recon, v_recon
