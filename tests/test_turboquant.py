"""Tests for turboquant-x."""

import math
import numpy as np
import pytest
import torch

from turboquant_x.codebook import build_codebook, CodebookCache
from turboquant_x.core import TurboQuant, TurboQuantProd
from turboquant_x.rotation import QRRotation, FastHadamardRotation
from turboquant_x.video_optimizer import VideoTensorOptimizer, VideoQuantMode
from turboquant_x.quantized_attention import fused_attention_with_quantized_kv
from turboquant_x.api import QuantizedKVCache, create_turboquant, create_video_optimizer


@pytest.fixture(scope="module")
def codebook_cache():
    """Shared codebook cache for all tests."""
    return CodebookCache()


# ==== Codebook Tests ====

class TestCodebook:
    def test_deterministic(self, codebook_cache):
        cb1 = codebook_cache.get(64, 3)
        cb2 = codebook_cache.get(64, 3)
        torch.testing.assert_close(cb1, cb2)

    def test_shape(self):
        for bits in [2, 3, 4]:
            cb = build_codebook(128, bits)
            assert cb.shape == (2 ** bits,)

    def test_sorted(self):
        cb = build_codebook(128, 3)
        assert np.all(np.diff(cb) >= 0)

    def test_in_range(self):
        cb = build_codebook(64, 3)
        assert np.all(cb >= -1.0) and np.all(cb <= 1.0)

    def test_spacing(self):
        """Centroids denser near zero than at edges."""
        cb = build_codebook(256, 4)
        mid = len(cb) // 2
        near_zero = cb[mid+1] - cb[mid-1]
        at_edge = cb[-2] - cb[-4]
        assert near_zero < at_edge  # Zero region has finer granularity


# ==== Rotation Tests ====

class TestRotation:
    def test_qr_norm_preservation(self):
        rot = QRRotation(256, seed=42)
        x = torch.randn(10, 256)
        x_rot = rot.rotate(x)
        torch.testing.assert_close(
            torch.norm(x, dim=-1), torch.norm(x_rot, dim=-1), rtol=1e-3, atol=1e-4
        )

    def test_qr_roundtrip(self):
        rot = QRRotation(128, seed=0)
        x = torch.randn(5, 128)
        x_back = rot.derotate(rot.rotate(x))
        torch.testing.assert_close(x, x_back, rtol=1e-3, atol=1e-4)

    def test_distribution(self):
        """After rotation, coordinates have std ~ 1/sqrt(d)."""
        rot = QRRotation(256, seed=42)
        x = torch.randn(10000, 256)
        x = x / torch.norm(x, dim=-1, keepdim=True)
        x_rot = rot.rotate(x)
        std = x_rot[:, 0].std()
        assert abs(std - 1.0 / math.sqrt(256)) < 0.01

    def test_fast_hadamard(self):
        rot = FastHadamardRotation(256, seed=42)
        x = torch.randn(10, 256)
        x_back = rot.derotate(rot.rotate(x))
        torch.testing.assert_close(x, x_back, rtol=1e-2, atol=1e-3)

    def test_batch_independence(self):
        rot = QRRotation(128, seed=0)
        x1 = torch.randn(5, 128)
        x2 = x1[:2]
        x1_rot = rot.rotate(x1)
        x2_rot = rot.rotate(x2)
        torch.testing.assert_close(x2_rot, x1_rot[:2])


# ==== TurboQuant Tests ====

class TestTurboQuant:
    def test_4bit_quality(self, codebook_cache):
        tq = TurboQuant(64, bits=4, codebook_cache=codebook_cache)
        x = torch.randn(10, 64)
        y = tq(x)
        assert tq.cosine_similarity(x, y) > 0.99

    def test_bits_affects_quality(self, codebook_cache):
        x = torch.randn(100, 64)
        errors = {}
        for bits in [2, 3, 4]:
            tq = TurboQuant(64, bits=bits, codebook_cache=codebook_cache)
            idx, norms, _ = tq.quantize(x)
            y = tq.dequantize(idx, norms)
            errors[bits] = torch.mean((x - y) ** 2).item()
        assert errors[4] < errors[2]

    def test_arbitrary_dims(self, codebook_cache):
        tq = TurboQuant(64, bits=4, codebook_cache=codebook_cache)
        x = torch.randn(2, 3, 4, 64)
        y = tq(x)
        assert y.shape == x.shape

    def test_compression_ratio(self):
        tq = TurboQuant(256, bits=4)
        expected = (256 * 32) / (256 * 4 + 16)
        assert abs(tq.compression_ratio - expected) < 0.01


# ==== TurboQuantProd Tests ====

class TestTurboQuantProd:
    def test_qjl_returns_bits(self, codebook_cache):
        tq = TurboQuantProd(128, bits=4, codebook_cache=codebook_cache)
        x = torch.randn(2, 5, 128)
        idx, norms, qjl = tq.quantize(x)
        assert idx.shape == x.shape
        assert norms.shape == (2, 5, 1)
        assert qjl.shape == x.shape

    def test_qjl_multidim(self, codebook_cache):
        tq = TurboQuantProd(128, bits=4, codebook_cache=codebook_cache)
        q = torch.randn(1, 2, 5, 128)
        k = torch.randn(1, 2, 20, 128)
        q_idx, q_norms, q_qjl = tq.quantize(q)
        k_idx, k_norms, k_qjl = tq.quantize(k)
        assert q_qjl.shape == q.shape
        assert k_qjl.shape == k.shape


# ==== Attention Tests ====

class TestQuantizedAttention:
    def test_shape(self, codebook_cache):
        tq = TurboQuant(64, bits=4, codebook_cache=codebook_cache)
        q = torch.randn(2, 4, 10, 64)
        k = torch.randn(2, 4, 50, 64)
        k_idx, k_norm, _ = tq.quantize(k)
        attn, _ = fused_attention_with_quantized_kv(q, k_idx, k_norm, tq.centroids)
        assert attn.shape == (2, 4, 10, 50)

    def test_causal_masking(self, codebook_cache):
        tq = TurboQuant(64, bits=4, codebook_cache=codebook_cache)
        q = torch.randn(1, 1, 5, 64)
        k = torch.randn(1, 1, 5, 64)
        k_idx, k_norm, _ = tq.quantize(k)
        attn, _ = fused_attention_with_quantized_kv(q, k_idx, k_norm, tq.centroids, causal=True)
        masked = attn[0, 0, 0, 1:].isinf().sum().item()
        assert masked == 4


# ==== KV Cache Tests ====

class TestQuantizedKVCache:
    def test_basic(self, codebook_cache):
        c = QuantizedKVCache(128, bits=4)
        c.quantizer.codebook_cache = codebook_cache
        c.update(torch.randn(1, 2, 5, 128), torch.randn(1, 2, 5, 128))
        assert c.seq_len == 5
        k_r, v_r = c.get_kv()
        assert k_r.shape == (1, 2, 5, 128)

    def test_append(self, codebook_cache):
        c = QuantizedKVCache(128, bits=4)
        c.quantizer.codebook_cache = codebook_cache
        c.update(torch.randn(1, 2, 5, 128), torch.randn(1, 2, 5, 128))
        c.update(torch.randn(1, 2, 3, 128), torch.randn(1, 2, 3, 128))
        assert c.seq_len == 8
        k_r, _ = c.get_kv()
        assert k_r.shape == (1, 2, 8, 128)

    def test_slice(self, codebook_cache):
        c = QuantizedKVCache(128, bits=4)
        c.quantizer.codebook_cache = codebook_cache
        c.update(torch.randn(1, 1, 10, 128), torch.randn(1, 1, 10, 128))
        k_slice, _ = c.get_kv(start=3, end=7)
        assert k_slice.shape == (1, 1, 4, 128)


# ==== Video Optimizer Tests ====

class TestVideoOptimizer:
    def test_per_frame(self, codebook_cache):
        opt = VideoTensorOptimizer(256, bits=4, spatial_patch_size=8, mode=VideoQuantMode.PER_FRAME)
        video = torch.randn(1, 1, 4, 16, 16)
        idx, norms, meta = opt.quantize(video)
        recon = opt.dequantize(idx, norms, meta)
        assert recon.shape == video.shape
        assert meta["mode"] == "per_frame"

    def test_inter_frame(self, codebook_cache):
        opt = VideoTensorOptimizer(256, bits=4, spatial_patch_size=8, mode=VideoQuantMode.INTER_FRAME)
        video = torch.randn(1, 1, 8, 16, 16)
        idx, norms, meta = opt.quantize(video)
        recon = opt.dequantize(idx, norms, meta)
        assert recon.shape == video.shape
        assert meta["temporal_residual"]

    def test_auto_pad(self, codebook_cache):
        opt = VideoTensorOptimizer(256, bits=4, spatial_patch_size=4, mode=VideoQuantMode.PER_FRAME)
        video = torch.randn(1, 3, 4, 8, 8)  # 192 < 256
        idx, norms, meta = opt.quantize(video)
        recon = opt.dequantize(idx, norms, meta)
        assert recon.shape == video.shape

    def test_multichannel_auto_pad(self, codebook_cache):
        opt = VideoTensorOptimizer(256, bits=4, mode=VideoQuantMode.PER_FRAME)
        video = torch.randn(1, 3, 4, 8, 8)
        idx, norms, meta = opt.quantize(video)
        assert idx.shape[-1] == 256  # Padded to d=256
        recon = opt.dequantize(idx, norms, meta)
        assert recon.shape == video.shape


# ==== Factory Function Tests ====

class TestFactory:
    def test_create_turboquant(self):
        tq = create_turboquant(64, bits=4, mode="mse")
        assert isinstance(tq, TurboQuant)
        
        tq = create_turboquant(64, bits=4, mode="prod")
        assert isinstance(tq, TurboQuantProd)

    def test_create_video_optimizer(self):
        opt = create_video_optimizer(256, bits=4, mode="per_frame")
        assert opt.mode == VideoQuantMode.PER_FRAME
        assert opt.bits == 4
