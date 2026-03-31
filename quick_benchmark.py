#!/usr/bin/env python3
"""Efficient benchmark: generates graphs using pre-cached codebooks and fast dimensions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os, sys

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 13,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'savefig.dpi': 200,
})

os.makedirs('./results', exist_ok=True)
sys.path.insert(0, './src')

from turboquant_x.codebook import CodebookCache, build_codebook
cache = CodebookCache(cache_dir="./codebooks")

print("Pre-building codebooks (takes ~30s)...\n")
import time
t0 = time.time()

# Only build what we need - skip 7-8 bit to save time
for d in [64, 128, 256]:
    for b in [2, 3, 4, 5, 6]:
        cache.get(d, b)
        print(f"  d={d}, b={b}")

print(f"\nCodebooks built in {time.time()-t0:.1f}s\n")
print("=" * 60)

import torch
from turboquant_x import TurboQuant

###############################################
# GRAPH 1: Bits vs Quality
###############################################
print("\nGraph 1: Bits vs Quality...")
dims = [64, 128, 256]
bits_range = [2, 3, 4, 5, 6]
x = torch.randn(1000, 256)

fig, ax = plt.subplots(figsize=(10, 6))
for d in dims:
    cos_sims = []
    for b in bits_range:
        tq = TurboQuant(d, bits=b, codebook_cache=cache)
        cos_sims.append(tq.cosine_similarity(x[:, :d], tq(x[:, :d])).item())
    ax.plot(bits_range, cos_sims, 'o-', linewidth=2.5, markersize=9, label=f'd={d}')

# Annotate 4-bit CRs
for d in dims:
    tq4 = TurboQuant(d, bits=4, codebook_cache=cache)
    cs4 = tq4.cosine_similarity(x[:, :d], tq4(x[:, :d])).item()
    ax.annotate(f'{tq4.compression_ratio:.0f}x',
                xy=(4, cs4), xytext=(4.7, cs4 - 0.008), fontsize=11,
                arrowprops=dict(arrowstyle='->', color='gray', alpha=0.6))

ax.set_xlabel('Bits per coordinate', fontsize=14)
ax.set_ylabel('Cosine Similarity', fontsize=14)
ax.set_title('TurboQuant-X: Reconstruction Quality\n(Higher = Better)', fontsize=15)
ax.legend(title='Dimension (d)', loc='lower right', fontsize=12)
ax.set_xticks(bits_range)
ax.set_ylim(0.88, 1.0)

plt.tight_layout()
plt.savefig('./results/01_bits_vs_quality.png', bbox_inches='tight')
plt.close()
print("  Saved: results/01_bits_vs_quality.png")

###############################################
# GRAPH 2: Quality vs Compression Ratio
###############################################
print("Graph 2: Quality vs Compression Ratio...")
fig, ax = plt.subplots(figsize=(10, 6))

x = torch.randn(500, 256)

for d in dims:
    crs, css = [], []
    for b in bits_range:
        tq = TurboQuant(d, bits=b, codebook_cache=cache)
        crs.append(tq.compression_ratio)
        css.append(tq.cosine_similarity(x[:, :d], tq(x[:, :d])).item())
    ax.plot(crs, css, 's-', linewidth=2.5, markersize=9, label=f'd={d}')
    for cr, cs, b in zip(crs, css, bits_range):
        ax.annotate(str(b), xy=(cr, cs), textcoords="offset points",
                   xytext=(-10, 10), fontsize=10, alpha=0.8)

ax.set_xlabel('Compression Ratio (x)', fontsize=14)
ax.set_ylabel('Cosine Similarity', fontsize=14)
ax.set_title('TurboQuant-X: Quality vs Compression\n(numbers = bits per coordinate)', fontsize=15)
ax.legend(title='Dimension (d)', loc='lower right', fontsize=12)
ax.set_ylim(0.88, 1.0)

plt.tight_layout()
plt.savefig('./results/02_quality_vs_compression.png', bbox_inches='tight')
plt.close()
print("  Saved: results/02_quality_vs_compression.png")

###############################################
# GRAPH 3: Memory Savings Bar Charts
###############################################
print("Graph 3: Memory Savings...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

d_vals = [128, 256, 512, 1024]
x_pos = np.arange(len(d_vals))
width = 0.22

orig_mem = [d * 32 / 8 for d in d_vals]
mem2 = [(d * 2 + 16) / 8 for d in d_vals]
mem3 = [(d * 3 + 16) / 8 for d in d_vals]
mem4 = [(d * 4 + 16) / 8 for d in d_vals]
mem6 = [(d * 6 + 16) / 8 for d in d_vals]

ax1.bar(x_pos - width*1.5, mem6, width, label='6-bit', color='#9C27B0', alpha=0.85)
ax1.bar(x_pos - width*0.5, mem4, width, label='4-bit', color='#2196F3', alpha=0.85)
ax1.bar(x_pos + width*0.5, mem3, width, label='3-bit', color='#FF9800', alpha=0.85)
ax1.bar(x_pos + width*1.5, mem2, width, label='2-bit', color='#4CAF50', alpha=0.85)
ax1.plot(x_pos, orig_mem, 'k--', marker='x', markersize=12, linewidth=2.5, label='FP32 (orig)')

for i, d in enumerate(d_vals):
    ax1.annotate(f'{mem4[i]:.0f}B', xy=(i, mem4[i] + 15), ha='center', fontsize=9, fontweight='bold')

ax1.set_xticks(x_pos)
ax1.set_xticklabels(d_vals, fontsize=12)
ax1.set_xlabel('Vector dimension', fontsize=13)
ax1.set_ylabel('Bytes per vector', fontsize=13)
ax1.set_title('Bytes per Vector', fontsize=14)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# KV Cache for 8K context
seq_len, n_heads = 8192, 32
kv_orig = [(seq_len * n_heads * d * 32 * 2) / (8 * 1024 * 1024) for d in d_vals]
kv_2 = [(seq_len * n_heads * (d * 2 + 16)) / (8 * 1024 * 1024) for d in d_vals]
kv_3 = [(seq_len * n_heads * (d * 3 + 16)) / (8 * 1024 * 1024) for d in d_vals]
kv_4 = [(seq_len * n_heads * (d * 4 + 16)) / (8 * 1024 * 1024) for d in d_vals]

ax2.bar(x_pos - width, kv_2, width, label='2-bit', color='#4CAF50', alpha=0.85)
ax2.bar(x_pos, kv_3, width, label='3-bit', color='#FF9800', alpha=0.85)
ax2.bar(x_pos + width, kv_4, width, label='4-bit', color='#2196F3', alpha=0.85)
ax2.bar(x_pos + width*2, kv_orig, width, label='FP32', color='#F44336', alpha=0.85)

for i, (q4, q2, o) in enumerate(zip(kv_4, kv_2, kv_orig)):
    ax2.annotate(f'{q2:.0f}MB', xy=(i - width, q2 + 80), ha='center', fontsize=10, fontweight='bold')
    ax2.annotate(f'{o:.0f}MB', xy=(i + width*2, o + 80), ha='center', fontsize=10, color='#F44336', fontweight='bold')

ax2.set_xticks(x_pos)
ax2.set_xticklabels(d_vals, fontsize=12)
ax2.set_xlabel('Vector dimension', fontsize=13)
ax2.set_ylabel('KB Cache (MB)', fontsize=13)
ax2.set_title(f'KV Cache: 8K tokens, {n_heads} heads', fontsize=14)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./results/03_memory_savings.png', bbox_inches='tight')
plt.close()
print("  Saved: results/03_memory_savings.png")

###############################################
# GRAPH 4: Codebook Distribution
###############################################
print("Graph 4: Codebook Distribution...")
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, bits in enumerate([2, 3, 4, 6]):
    cb = build_codebook(256, bits)
    axes[i].scatter(np.arange(len(cb)), cb, s=100, color='#2196F3', zorder=5, edgecolor='#0D47A1', linewidth=1.5)
    axes[i].axhline(y=0, color='#666', linestyle='--', alpha=0.4, linewidth=1)
    spacings = np.diff(cb)
    axes[i].set_title(f'{bits}-bit Codebook: {2**bits} centroids\n'
                      f'Spacing range: {spacings.min():.4f} to {spacings.max():.4f}', fontsize=13)
    axes[i].set_ylabel('Centroid value', fontsize=12)
    axes[i].set_xlabel('Index', fontsize=12)
    axes[i].grid(True, alpha=0.3)
    axes[i].set_ylim(cb.min() - 0.02, cb.max() + 0.02)

plt.suptitle('TurboQuant-X: Lloyd-Max Codebooks for d=256\n(Dense near zero, wider in tails — matching the Beta distribution)',
             fontsize=15, y=1.02, fontweight='bold')
plt.tight_layout()
plt.savefig('./results/04_codebook_distribution.png', bbox_inches='tight')
plt.close()
print("  Saved: results/04_codebook_distribution.png")

###############################################
# GRAPH 5: Attention Heatmaps
###############################################
print("Graph 5: Attention Heatmaps...")
d = 256
torch.manual_seed(42)
q = torch.randn(1, 1, 1, d)
k = torch.randn(1, 1, 30, d)
scale = 1.0 / (d ** 0.5)
full_attn = (q @ k.transpose(-2, -1)) * scale

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

im = axes[0].imshow(full_attn[0, 0].numpy(), aspect='auto', cmap='viridis')
axes[0].set_title('Full Precision (FP32)', fontsize=14)
axes[0].set_ylabel('Query', fontsize=12)
axes[0].set_xlabel('Key positions', fontsize=12)
plt.colorbar(im, ax=axes[0], shrink=0.8, pad=0.02)

for i, bits in enumerate([2, 3, 4]):
    tq = TurboQuant(d, bits=bits, codebook_cache=cache)
    k_idx, k_norm, _ = tq.quantize(k)
    k_recon = tq.dequantize(k_idx, k_norm)
    quant_attn = (q @ k_recon.transpose(-2, -1)) * scale
    error = torch.abs(full_attn - quant_attn).mean().item()
    
    im = axes[i+1].imshow(quant_attn[0, 0].numpy(), aspect='auto', cmap='viridis')
    axes[i+1].set_title(f'{bits}-bit Quantized\nMean Error: {error:.4f}', fontsize=14)
    axes[i+1].set_ylabel('Query', fontsize=12)
    axes[i+1].set_xlabel('Key positions', fontsize=12)
    plt.colorbar(im, ax=axes[i+1], shrink=0.8, pad=0.02)

plt.suptitle('TurboQuant-X: Attention Score Heatmaps (d=256, 1×30 seq)',
             fontsize=15, y=1.02, fontweight='bold')
plt.tight_layout()
plt.savefig('./results/05_attention_heatmaps.png', bbox_inches='tight')
plt.close()
print("  Saved: results/05_attention_heatmaps.png")

# Attention error bar chart
fig, ax = plt.subplots(figsize=(8, 5))
errors = []
for bits in [2, 3, 4]:
    tq = TurboQuant(d, bits=bits, codebook_cache=cache)
    k_idx, k_norm, _ = tq.quantize(k)
    k_recon = tq.dequantize(k_idx, k_norm)
    quant_attn = (q @ k_recon.transpose(-2, -1)) * scale
    errors.append(torch.abs(full_attn - quant_attn).mean().item())

colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = ax.bar([2, 3, 4], errors, color=colors, width=0.5, alpha=0.85)
ax.set_xlabel('Bit width', fontsize=13)
ax.set_ylabel('Mean Absolute Error', fontsize=13)
ax.set_title('Attention Computation Error vs Bit Width', fontsize=14)
ax.set_xticks([2, 3, 4])
ax.set_yscale('log')
ax.grid(True, alpha=0.3, which='both')
for bar, val in zip(bars, errors):
    ax.annotate(f'{val:.4f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                ha='center', xytext=(0, 15), textcoords='offset points', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('./results/06_attention_error_bars.png', bbox_inches='tight')
plt.close()
print("  Saved: results/06_attention_error_bars.png")

###############################################
# GRAPH 7: Summary Comparison Table
###############################################
print("Graph 7: Summary Table...")
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')

headers = ['Bits', 'Cosine Sim', 'Compression', 'Bytes/vec', 'Attn Error', 'KV 8K (1 head)']
row_data = []
for b in [2, 3, 4, 6]:
    tq = TurboQuant(256, bits=b, codebook_cache=cache)
    cs = tq.cosine_similarity(x[:, :256], tq(x[:, :256])).item()
    attn_e = torch.abs(full_attn - (q @ tq.dequantize(*tq.quantize(k)[:2]).transpose(-2, -1)) * scale).mean().item() if b in [2,3,4] else 0.0
    kb = (8192 * 1 * (256 * b + 16)) / (8 * 1024 * 1024)
    row_data.append([f'{b}-bit', f'{cs:.4f}', f'{tq.compression_ratio:.1f}x',
                     f'{(256*b+16)/8:.1f}', f'{attn_e:.4f}', f'{kb:.2f}'])

table = ax.table(cellText=[[h + "\n" + r] for r in row_data],
                 rowLabels=headers[1:],
                 colLabels=headers[:1],
                 cellLoc='center', loc='center',
                 bbox=[0.1, 0.2, 0.8, 0.7])
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2.0)

ax.set_title('TurboQuant-X: Summary Table (d=256)', fontsize=16, pad=20, fontweight='bold')
plt.tight_layout()
plt.savefig('./results/07_summary_table.png', bbox_inches='tight')
plt.close()
print("  Saved: results/07_summary_table.png")

###############################################
# Console output
###############################################
print("\n" + "=" * 70)
print("  TurboQuant-X Benchmark Summary (d=256)")
print("=" * 70)
for b in [2, 3, 4, 6]:
    tq = TurboQuant(256, bits=b, codebook_cache=cache)
    cs = tq.cosine_similarity(x[:, :256], tq(x[:, :256])).item()
    print(f"  {b}-bit: {cs:.4f} cosine sim | {tq.compression_ratio:.1f}x compression | {(256*b+16)/8:.1f} bytes/vec")
print("=" * 70)
print(f"\nAll graphs saved to: {os.path.abspath('./results')}")
