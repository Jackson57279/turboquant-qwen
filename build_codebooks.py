#!/usr/bin/env python3
"""Pre-build and cache all codebooks needed for benchmarking."""
import os, sys, time, json
sys.path.insert(0, './src')

from turboquant_x.codebook import CodebookCache

cache = CodebookCache(cache_dir='./codebooks')

configs = [
    (64, 2), (64, 3), (64, 4), (64, 5), (64, 6),
    (128, 2), (128, 3), (128, 4), (128, 5), (128, 6),
    (256, 2), (256, 3), (256, 4), (256, 5), (256, 6),
]

t0 = time.time()
print(f"Building {len(configs)} codebooks with cache dir: ./codebooks")
os.makedirs('./codebooks', exist_ok=True)

for i, (d, b) in enumerate(configs, 1):
    s = time.time()
    cache.get(d, b)
    print(f"  [{i}/{len(configs)}] d={d}, b={b}: {time.time()-s:.1f}s")

print(f"All done in {time.time()-t0:.1f}s")
print(f"Codebooks saved to: {os.path.abspath('./codebooks')}")
