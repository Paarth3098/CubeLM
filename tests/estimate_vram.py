"""
VRAM Budget Estimator for Multi-Scale Benchmarks
=================================================
Estimates memory usage for all benchmark scales × variants on 8GB GPU.

Usage:
    python tests/estimate_vram.py
"""

import sys
from pathlib import Path

# Allow running as standalone script from repo root or tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from benchmarks.configs import get_scale_configs, get_ablation_configs, get_model_hparams
from benchmarks.model import BenchmarkLM


GPU_MB = 8192  # RTX 3060 Ti budget
SCALES = ('small', 'medium', 'large')
VARIANTS = ('vanilla', 'full')  # bookend variants: simplest vs everything


def _status(headroom_mb: float) -> str:
    """Return a status indicator based on headroom."""
    if headroom_mb > 1000:
        return '✅ comfortable'
    if headroom_mb > 500:
        return '✅ fits'
    if headroom_mb > 0:
        return '⚠️  tight'
    return '❌ OOM'


def _build_model(scale: str, variant: str) -> BenchmarkLM:
    """Construct a BenchmarkLM for (scale, variant) without allocating on GPU."""
    ablation_configs = get_ablation_configs(scale)
    cube_cfg = ablation_configs[variant]
    hparams = get_model_hparams(variant, scale)
    return BenchmarkLM(cube_config=cube_cfg, **hparams)


def estimate_one(
    scale: str,
    variant: str,
    *,
    amp: bool = False,
) -> dict:
    """Estimate VRAM for a single (scale, variant) config.

    Returns a dict with all the memory breakdown numbers.
    """
    _, _, _, train_hp = get_scale_configs(scale)
    batch = train_hp['batch_size']
    seq_len = train_hp['seq_len']

    model = _build_model(scale, variant)
    n_params = model.param_count()
    n_layers = len(model.early) + len(model.late)
    d_model = model.d_model

    # ── Parameter memory ──
    bytes_per_param = 2 if amp else 4  # fp16 vs fp32
    param_bytes = n_params * bytes_per_param

    # ── Adam optimizer state (always fp32: m + v = 2 copies) ──
    adam_bytes = n_params * 4 * 2  # always fp32 regardless of AMP

    # ── Activation memory (rough upper bound) ──
    # Each layer stores: input tensor (B × S × d_model) for backward.
    # Factor of 2 accounts for attention intermediates + FFN.
    act_elem_bytes = 2 if amp else 4
    act_bytes = (
        batch * seq_len * d_model * n_layers * act_elem_bytes * 2
    )

    total = param_bytes + adam_bytes + act_bytes
    headroom = GPU_MB - total / 1e6

    return {
        'scale': scale,
        'variant': variant,
        'amp': amp,
        'n_params': n_params,
        'n_layers': n_layers,
        'd_model': d_model,
        'batch': batch,
        'seq_len': seq_len,
        'param_mb': param_bytes / 1e6,
        'adam_mb': adam_bytes / 1e6,
        'act_mb': act_bytes / 1e6,
        'total_mb': total / 1e6,
        'headroom_mb': headroom,
        'status': _status(headroom),
    }


def _header(title: str) -> None:
    print(f"\n{'═' * 78}")
    print(f"  {title}")
    print(f"{'═' * 78}")


def _row(r: dict) -> str:
    """Format a single result dict as a table row."""
    tag = 'AMP' if r['amp'] else 'FP32'
    return (
        f"  {r['scale']:>6s}  {r['variant']:>8s}  {tag:>4s}  "
        f"{r['n_params']:>10,}  "
        f"{r['param_mb']:>7.1f}  {r['adam_mb']:>7.1f}  {r['act_mb']:>7.1f}  "
        f"{r['total_mb']:>8.1f}  {r['headroom_mb']:>+8.0f}  {r['status']}"
    )


def _table_header() -> str:
    return (
        f"  {'Scale':>6s}  {'Variant':>8s}  {'Prec':>4s}  "
        f"{'Params':>10s}  "
        f"{'Par MB':>7s}  {'Adam MB':>7s}  {'Act MB':>7s}  "
        f"{'Total MB':>8s}  {'Hdroom':>8s}  Status"
    )


def print_recommendations(results: list[dict]) -> None:
    """Print a human-friendly recommendation summary."""
    _header('Recommendations for 8 GB GPU')

    comfortable = [r for r in results if r['headroom_mb'] > 1000]
    fits = [r for r in results if 0 < r['headroom_mb'] <= 1000]
    oom = [r for r in results if r['headroom_mb'] <= 0]

    if comfortable:
        print("\n  ✅ Fits comfortably (>1 GB headroom):")
        for r in comfortable:
            tag = ' (AMP)' if r['amp'] else ''
            print(f"     • {r['scale']}/{r['variant']}{tag}")

    if fits:
        print("\n  ⚠️  Fits but tight — consider AMP or smaller batch:")
        for r in fits:
            tag = ' (AMP)' if r['amp'] else ''
            print(f"     • {r['scale']}/{r['variant']}{tag}")

    if oom:
        print("\n  ❌ OOM — needs activation checkpointing or bigger GPU:")
        for r in oom:
            tag = ' (AMP)' if r['amp'] else ''
            print(f"     • {r['scale']}/{r['variant']}{tag}")

    print()


def main() -> None:
    _header(f'VRAM Budget Estimator — {GPU_MB} MB target')
    print(f"  Scales:   {', '.join(SCALES)}")
    print(f"  Variants: {', '.join(VARIANTS)}")

    results: list[dict] = []

    # ── FP32 estimates ──
    _header('FP32 Training')
    print(_table_header())
    print(f"  {'─' * 74}")
    for scale in SCALES:
        for variant in VARIANTS:
            r = estimate_one(scale, variant, amp=False)
            results.append(r)
            print(_row(r))

    # ── AMP (mixed precision) estimates ──
    _header('AMP (Mixed Precision) Training')
    print(_table_header())
    print(f"  {'─' * 74}")
    for scale in SCALES:
        for variant in VARIANTS:
            r = estimate_one(scale, variant, amp=True)
            results.append(r)
            print(_row(r))

    # ── Recommendations ──
    print_recommendations(results)


if __name__ == '__main__':
    main()
