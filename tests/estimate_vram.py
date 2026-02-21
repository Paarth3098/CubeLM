"""
VRAM Budget Estimator for CubeLM v2
====================================
Estimates memory usage for different configs on your 3060 Ti (8GB).

Usage:
    python tests/estimate_vram.py
"""

import torch
from cubelm import CubeLMv2Config, CubeLMv2Module


def estimate_vram(name: str, config: CubeLMv2Config, batch: int, seq_len: int):
    """Estimate VRAM for a config WITHOUT actually allocating GPU memory."""
    module = CubeLMv2Module(config)

    # Parameter memory
    param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())

    # Optimizer states (Adam: 2 buffers per param)
    adam_bytes = param_bytes * 2

    # Rough activation estimate:
    # - Hash lookups: B * K_total * 27 * n_levels * d_feature * 4 bytes
    # - Conditioned features: same
    # - Pooled tokens: B * K_total * d_model * 4
    # - GRU states: B * d_model * n_steps * 4
    K_total = config.K_max
    n_points = config.subcube_size ** 3
    feat_dim = config.n_levels * config.d_feature

    act_bytes = (
        batch * K_total * n_points * feat_dim * 4  # hash features
        + batch * K_total * n_points * feat_dim * 4  # conditioned
        + batch * K_total * config.d_model * 4  # pooled tokens
        + batch * config.d_model * config.n_retrieval_steps * 4  # GRU states
    ) * 2  # rough 2x for backward pass activations

    total = param_bytes + adam_bytes + act_bytes

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  d_model={config.d_model}, levels={config.n_levels}, "
          f"hashmap=2^{config.log2_hashmap_size}")
    print(f"  K_total={K_total} (steps={config.n_retrieval_steps} x K/step={config.K_per_step})")
    print(f"  memory_types={config.use_memory_types} ({config.memory_type_mode})")
    print(f"  batch={batch}, seq_len={seq_len}")
    print(f"  {'─'*46}")

    total_params = sum(p.numel() for p in module.parameters())
    print(f"  Parameters:    {total_params:>12,}  ({param_bytes/1e6:.1f} MB)")
    print(f"  Adam states:   {' ':>12}  ({adam_bytes/1e6:.1f} MB)")
    print(f"  Activations:   {' ':>12}  ({act_bytes/1e6:.1f} MB)")
    print(f"  {'─'*46}")
    print(f"  ESTIMATED:     {' ':>12}  ({total/1e6:.0f} MB / 8192 MB)")
    headroom = 8192 - total / 1e6
    status = '✅ FITS' if headroom > 500 else ('⚠️  TIGHT' if headroom > 0 else '❌ OOM')
    print(f"  Headroom:      {' ':>12}  ({headroom:.0f} MB) {status}")

    return total


def main():
    print("\n" + "="*50)
    print("  VRAM Budget for RTX 3060 Ti (8GB)")
    print("  CubeLM v2 module ONLY (no transformer)")
    print("="*50)

    # Test configs
    estimate_vram(
        "Unit test config (tiny)",
        CubeLMv2Config(
            d_model=128, n_levels=4, log2_hashmap_size=12,
            use_memory_types=True, memory_type_mode='lightweight',
        ),
        batch=4, seq_len=128,
    )

    estimate_vram(
        "Mini training config (small)",
        CubeLMv2Config(
            d_model=256, n_levels=4, log2_hashmap_size=14,
            use_memory_types=True, memory_type_mode='lightweight',
        ),
        batch=4, seq_len=128,
    )

    estimate_vram(
        "Full training config (medium)",
        CubeLMv2Config(
            d_model=512, n_levels=8, log2_hashmap_size=16,
            use_memory_types=True, memory_type_mode='lightweight',
        ),
        batch=4, seq_len=256,
    )

    estimate_vram(
        "Production config (large) — d_model=1024",
        CubeLMv2Config(
            d_model=1024, n_levels=8, log2_hashmap_size=18,
            use_memory_types=True, memory_type_mode='lightweight',
        ),
        batch=2, seq_len=512,
    )

    estimate_vram(
        "Production FULL types (separate grids) — d_model=1024",
        CubeLMv2Config(
            d_model=1024, n_levels=8, log2_hashmap_size=18,
            use_memory_types=True, memory_type_mode='full',
        ),
        batch=2, seq_len=512,
    )

    print("\n⚡ Note: These are CubeLM-only estimates.")
    print("   A full TinySphereLM (4 transformer layers) adds ~20-50 MB.")
    print("   The real SphereLM (24 layers) needs more VRAM for attention/FF.\n")


if __name__ == '__main__':
    main()
