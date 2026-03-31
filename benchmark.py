#!/usr/bin/env python3
"""Benchmark and generate graphs for turboquant-x."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import time
import os
import argparse
from pathlib import Path

# Add package to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from turboquant_x import TurboQuant, TurboQuantProd
from turboquant_x.quantized_attention import fused_attention_with_quantized_kv
from turboquant_x.api import QuantizedKVCache
from turboquant_x.video_optimizer import VideoTensorOptimizer, VideoQuantMode
from turboquant_x.codebook import CodebookCache


def setup_style():
    """Apply clean, publication-quality styling."""
    plt.style.use('default')
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 13,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def build_cache(dims, bits_list):
    """Prebuild codebooks for specified dimensions and bit widths."""
    cache = CodebookCache()
    for d in dims:
        for b in bits_list:
            cache.get(d, b)
    return cache


def plot_bits_vs_quality(cache, save_dir):
    """Plot 1: Cosine similarity vs bit width for various dimensions."""
    print("Plotting: Bits vs Quality...")
    
    dims = [64, 128, 256, 512]
    bits = [2, 3, 4, 5, 6, 7, 8]
    seeds = [42, 100, 200, 300]
    
    # Ensure all codebooks are built
    build_cache(dims, bits)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rng = torch.manual_seed(42)
    x = torch.randn(1000, max(dims))
    
    for d, seed in zip(dims, seeds):
        cos_sims = []
        for b in bits:
            tq = TurboQuant(d, bits=b, codebook_cache=cache, seed=seed)
            x_d = x[:1000, :d]
            y_d = tq(x_d)
            cs = tq.cosine_similarity(x_d, y_d).item()
            cos_sims.append(cs)
        
        label = f'd={d}'
        ax.plot(bits, cos_sims, 'o-', label=label, linewidth=2, markersize=8)
    
    ax.set_xlabel('Bits per coordinate')
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('TurboQuant-X: Reconstruction Quality (Cosine Similarity)')
    ax.legend(title='Vector dimension', loc='lower right')
    ax.set_xticks(bits)
    ax.set_ylim(0.85, 1.0)
    ax.grid(True, alpha=0.3)
    
    # Add annotations for notable points
    for d, seed in zip(dims, seeds):
        idx = bits.index(4)
        tq = TurboQuant(d, bits=4, codebook_cache=cache, seed=seed)
        cs = tq.cosine_similarity(x[:1000, :d], tq(x[:1000, :d])).item()
        cr = tq.compression_ratio
        ax.annotate(f'{cr:.0f}x CR', 
                    xy=(4, tqs.cosine_similarity(x[:1000, :d], tq(x[:1000, :d])).item()),
                    xytext=(4.5, cs - 0.02), fontsize=11)
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'bits_vs_quality.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def _plot_bits_vs_quality_fixed(cache, save_dir):
    """Fixed version of bits vs quality plot."""
    print("Plotting: Bits vs Quality...")
    
    dims = [64, 128, 256, 512]
    bits = [2, 3, 4, 5, 6, 7, 8]
    
    # Ensure all codebooks are built
    build_cache(dims, bits)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rng = torch.manual_seed(42)
    x = torch.randn(1000, max(dims))
    
    for d in dims:
        cos_sims = []
        for b in bits:
            tq = TurboQuant(d, bits=b, codebook_cache=cache, seed=42)
            x_d = x[:1000, :d]
            y_d = tq(x_d)
            cs = tq.cosine_similarity(x_d, y_d).item()
            cos_sims.append(cs)
        
        label = f'd={d}'
        ax.plot(bits, cos_sims, 'o-', label=label, linewidth=2, markersize=8)
        
        # Add compression ratio annotation at 4-bit
        tq4 = TurboQuant(d, bits=4, codebook_cache=cache, seed=42)
        cr = tq4.compression_ratio
        cs4 = cos_sims[bits.index(4)]
        ax.annotate(f'{cr:.0f}x CR', 
                    xy=(4, cs4), xytext=(4.5, cs4 - 0.01), fontsize=10,
                    arrowprops=dict(arrowstyle='->', color='gray', alpha=0.6))
    
    ax.set_xlabel('Bits per coordinate')
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('TurboQuant-X: Reconstruction Quality (Cosine Similarity)')
    ax.legend(title='Vector dimension', loc='lower right')
    ax.set_xticks(bits)
    ax.set_ylim(0.85, 1.0)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'bits_vs_quality.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_compression_vs_quality(cache, save_dir):
    """Plot 2: Cosine similarity vs compression ratio for all dims."""
    print("Plotting: Compression vs Quality...")
    
    dims = [64, 128, 256]
    bits_range = [2, 3, 4, 5, 6, 7, 8]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    max_d = max(dims)
    x = torch.randn(500, max_d)
    
    for d in dims:
        crs = []
        cos_sims = []
        for b in bits_range:
            tq = TurboQuant(d, bits=b, codebook_cache=cache)
            x_d = x[:, :d]
            y_d = tq(x_d)
            crs.append(tq.compression_ratio)
            cs = tq.cosine_similarity(x_d, y_d).item()
            cos_sims.append(cs)
        
        label = f'd={d}'
        ax.plot(crs, cos_sims, 's-', label=label, linewidth=2, markersize=8)
        
        # Annotate each point with bit width
        for cr, cs, b in zip(crs, cos_sims, bits_range):
            ax.annotate(str(b), xy=(cr, cs), textcoords="offset points", 
                       xytext=(-8, 8), fontsize=10, alpha=0.7)
    
    ax.set_xlabel('Compression Ratio (x)')
    ax.set_ylabel('Cosine Similarity')
    ax.set_title('TurboQuant-X: Quality vs Compression Ratio\n(numbers = bits per coordinate)')
    ax.legend(title='Vector dimension', loc='upper right')
    ax.set_xlim(min(crs) * 0.9, max(crs) * 1.05)
    ax.set_ylim(0.80, 1.0)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'compression_vs_quality.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_video_quality(cache, save_dir):
    """Plot 3: Video quantization quality vs compression."""
    print("Plotting: Video Quantization Quality...")
    
    bits_range = [2, 3, 4, 6, 8]
    modes = ['per_frame', 'inter_frame', 'adaptive']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create test video
    video = torch.randn(2, 3, 8, 16, 16)  # (B, C, F, H, W)
    d = 3 * 16 * 16  # = 768 per frame
    
    for mode_name in modes:
        mse_per_bit = []
        cr_per_bit = []
        for b in bits_range:
            opt = VideoTensorOptimizer(d, bits=b, mode=VideoQuantMode(mode_name), 
                                       spatial_patch_size=16)
            recon, actual_cr = opt.optimize_video_sequence(video, target_crs=b * 2)
            mse = torch.mean((video - recon) ** 2).item()
            mse_per_bit.append(mse)
            cr_per_bit.append(actual_cr)
        
        label = mode_name.replace('_', ' ').title()
        ax.plot(cr_per_bit, mse_per_bit, 'D-', label=label, linewidth=2, markersize=8)
    
    ax.set_xlabel('Compression Ratio (x)')
    ax.set_ylabel('MSE (Mean Squared Error)')
    ax.set_title('TurboQuant-X Video: Quality vs Compression\n(lower is better)')
    ax.legend(title='Quantization Mode', loc='upper right')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'video_quality_vs_compression.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_attention_comparison(cache, save_dir):
    """Plot 4: Full-precision vs quantized attention scores."""
    print("Plotting: Attention Score Comparison...")
    
    d = 128
    seq_len_q = 1
    seq_len_k = 50
    
    # Build codebook
    cache.get(d, 4)
    
    q = torch.randn(1, 1, seq_len_q, d)
    k = torch.randn(1, 1, seq_len_k, d)
    scale = 1.0 / (d ** 0.5)
    
    # Full precision attention
    full_attn = (q @ k.transpose(-2, -1)) * scale
    
    # Quantized attention for various bit widths
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    # Plot full precision first
    full_data = full_attn[0, 0].squeeze()
    im0 = axes[0].imshow(full_data.unsqueeze(0).numpy(), aspect='auto', cmap='viridis')
    axes[0].set_title('Full Precision (FP32)')
    axes[0].set_ylabel('Query')
    axes[0].set_xlabel('Key positions')
    axes[0].set_yticks([])
    plt.colorbar(im0, ax=axes[0], shrink=0.8)
    
    # Plot quantized versions
    for i, bits in enumerate([2, 3, 4]):
        tq = TurboQuant(d, bits=bits, codebook_cache=cache)
        k_idx, k_norm, _ = tq.quantize(k)
        
        # Dequantize and compute attention
        k_recon = tq.dequantize(k_idx, k_norm)
        quant_attn = (q @ k_recon.transpose(-2, -1)) * scale
        quant_data = quant_attn[0, 0].squeeze()
        
        # Compute error
        error = torch.abs(full_data - quant_data).numpy()
        
        im = axes[i + 1].imshow(quant_data.unsqueeze(0).numpy(), aspect='auto', cmap='viridis')
        axes[i + 1].set_title(f'{bits}-bit Quantized')
        axes[i + 1].set_yticks([])
        axes[i + 1].set_xlabel('Key positions')
        plt.colorbar(im, ax=axes[i + 1], shrink=0.8)
    
    plt.suptitle('TurboQuant-X Attention Score Heatmaps (Seq: 1×50, d=128)', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, 'attention_heatmaps.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    
    # Plot error rates
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = [2, 3, 4]
    error_attn = []
    error_ip = []
    for bits in x_pos:
        tq = TurboQuant(d, bits=bits, codebook_cache=cache)
        k_idx, k_norm, _ = tq.quantize(k)
        k_recon = tq.dequantize(k_idx, k_norm)
        quant_attn = (q @ k_recon.transpose(-2, -1)) * scale
        error_attn_val = torch.abs(full_attn - quant_attn).mean().item()
        error_attn.append(error_attn_val)
        
        # Inner product error
        full_ip = q.squeeze() @ k.squeeze().T
        quant_ip = q.squeeze() @ k_recon.squeeze().T
        error_ip_val = torch.abs(full_ip - quant_ip).mean().item()
        error_ip.append(error_ip_val)
    
    ax.bar([x - 0.15 for x in x_pos], error_attn, 0.3, label='Attention', alpha=0.8)
    ax.bar([x + 0.15 for x in x_pos], error_ip, 0.3, label='Inner Product', alpha=0.8)
    ax.set_xlabel('Bit Width')
    ax.set_ylabel('Mean Absolute Error')
    ax.set_title('TurboQuant-X: Error vs Bit Width')
    ax.set_xticks(x_pos)
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    
    for i, (ea, ei) in enumerate(zip(error_attn, error_ip)):
        ax.annotate(f'{ea:.3f}', xy=(i - 0.15, ea), textcoords="offset points", 
                   xytext=(0, 8), fontsize=9)
        ax.annotate(f'{ei:.3f}', xy=(i + 0.15, ei), textcoords="offset points", 
                   xytext=(0, 8), fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'attention_error.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_codebook_distribution(save_dir):
    """Plot 5: Visualize Lloyd-Max codebook structure."""
    print("Plotting: Codebook Distribution...")
    
    from turboquant_x.codebook import build_codebook
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    d = 256
    for i, bits in enumerate([2, 3, 4, 6]):
        cb = build_codebook(d, bits)
        
        # Plot centroids
        axes[i].plot(cb, 'o', markersize=8, color='#2196F3', markeredgecolor='#0D47A1')
        axes[i].axhline(y=0, color='#9E9E9E', linestyle='--', alpha=0.5, linewidth=1)
        
        # Draw lines between adjacent centroids to show spacing
        if len(cb) > 1:
            for j in range(len(cb) - 1):
                axes[i].plot([cb[j], cb[j + 1]], [0, 0], 
                            alpha=0.6, linewidth=3, color='#2196F3')
        
        # Add spacing visualization
        spacings = np.diff(cb)
        axes[i].set_title(f'{bits}-bit Codebook\n({2**bits} levels, spacing varies {spacings.min():.4f}-{spacings.max():.4f})')
        axes[i].set_xlabel('Centroid value')
        axes[i].set_ylim(-0.5, 1.2)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_yticks([0])
        axes[i].set_xticks(np.linspace(cb.min(), cb.max(), 5))
    
    plt.suptitle('Lloyd-Max Codebooks for d=256 (Beta-distributed coordinates)',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, 'codebook_distribution.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_memory_benefits(cache, save_dir):
    """Plot: Memory savings visualization."""
    print("Plotting: Memory Benefits...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Memory per vector
    dims = [128, 256, 512, 1024]
    bits = [2, 3, 4, 6]
    
    x = np.arange(len(dims))
    width = 0.2
    
    original_memory = [d * 32 / 8 for d in dims]  # FP32 bytes per vector
    
    memory_data = {b: [] for b in bits}
    for d in dims:
        for b in bits:
            tq = TurboQuant(d, bits=b, codebook_cache=cache)
            memory_data[b].append((d * b + 16) / 8)  # Quantized bytes per vector
    
    for idx, b in enumerate(bits):
        offset = (idx - 1.5) * width
        ax1.bar(x + offset, memory_data[b], width, label=f'{b}-bit', alpha=0.8)
    
    ax1.plot(x, original_memory, 'k--', marker='x', markersize=10, linewidth=2, label='FP32 (original)')
    ax1.set_xlabel('Vector dimension (d)')
    ax1.set_ylabel('Memory per vector (bytes)')
    ax1.set_title('Memory per Vector (bytes)')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(d) for d in dims])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Right: Total KV cache for 8K context (8192 tokens, 32 heads)
    seq_len = 8192
    n_heads = 32
    ax2.set_xlabel('Vector dimension (d)')
    ax2.set_ylabel('Total KV Cache Memory (MB)')
    ax2.set_title(f'KV Cache Memory for 8K Context ({seq_len} tokens, {n_heads} heads)')
    
    kv_cache_original = []
    kv_cache_4bit = []
    kv_cache_2bit = []
    
    for d in dims:
        orig = (seq_len * n_heads * d * 32 * 2) / (8 * 1024 * 1024)  # K+V, FP32
        tq4 = TurboQuant(d, bits=4, codebook_cache=cache)
        q4 = (seq_len * n_heads * (d * 4 + 16)) / (8 * 1024 * 1024)
        tq2 = TurboQuant(d, bits=2, codebook_cache=cache)
        q2 = (seq_len * n_heads * (d * 2 + 16)) / (8 * 1024 * 1024)
        
        kv_cache_original.append(orig)
        kv_cache_4bit.append(q4)
        kv_cache_2bit.append(q2)
    
    bar_positions = np.arange(len(dims))
    width2 = 0.25
    
    ax2.bar(bar_positions - width2, kv_cache_2bit, width2, label='2-bit quantized', color='#4CAF50', alpha=0.8)
    ax2.bar(bar_positions, kv_cache_4bit, width2, label='4-bit quantized', color='#2196F3', alpha=0.8)
    ax2.bar(bar_positions + width2, kv_cache_original, width2, label='FP32 (original)', color='#F44336', alpha=0.8)
    
    # Add annotations
    for i, (orig, q4, q2) in enumerate(zip(kv_cache_original, kv_cache_4bit, kv_cache_2bit)):
        ax2.annotate(f'{q4:.0f}MB', xy=(i, q4), textcoords="offset points",
                    xytext=(0, 8), fontsize=10, fontweight='bold')
        ax2.annotate(f'{orig:.0f}MB', xy=(i + width2, orig), textcoords="offset points",
                    xytext=(0, 8), fontsize=10, color='#F44336')
    
    ax2.set_xticks(bar_positions)
    ax2.set_xticklabels([str(d) for d in dims])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(save_dir, 'memory_benefits.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def print_table(cache):
    """Print a summary table to console."""
    print("\n" + "=" * 60)
    print("TurboQuant-X Benchmark Summary")
    print("=" * 60)
    print(f"{'Bits':<8}{'Cosine Sim':<15}{'Compression':<15}{'Memory/Vec (B)':<15}")
    print("-" * 60)
    
    x = torch.randn(1000, 256)
    for b in [2, 3, 4, 6]:
        tq = TurboQuant(256, bits=b, codebook_cache=cache)
        cs = tq.cosine_similarity(x, tq(x)).item()
        print(f"{b:<8}{cs:<15.4f}{tq.compression_ratio:<15.1f}{(256 * b + 16) / 8:<15.1f}")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='./results', help='Output directory for plots')
    parser.add_argument('--quick', action='store_true', help='Skip codebook rebuild (use cached)')
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    setup_style()
    
    cache = CodebookCache()
    
    # Pre-build needed codebooks (may take ~30-60s)
    print("Building codebooks (this may take a moment)...")
    for d in [64, 128, 256, 512, 1024]:
        for b in [2, 3, 4, 6]:
            cache.get(d, b)
    print("Done.")
    
    # Generate all plots
    _plot_bits_vs_quality_fixed(cache, args.output)
    plot_compression_vs_quality(cache, args.output)
    plot_video_quality(cache, args.output)
    plot_attention_comparison(cache, args.output)
    plot_codebook_distribution(args.output)
    plot_memory_benefits(cache, args.output)
    
    # Print table
    print_table(cache)
    
    print(f"\nAll graphs saved to: {os.path.abspath(args.output)}")


if __name__ == '__main__':
    main()
