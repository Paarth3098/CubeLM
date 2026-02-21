#!/usr/bin/env python3
"""
Compare ablation results across variants and scales.

Reads metrics.json files from each variant's checkpoint directory
and produces a summary table + convergence plots (if matplotlib available).

Supports cross-scale comparison when multiple scales are provided.

Usage:
    # Single scale (backward compatible)
    python benchmarks/compare_results.py --dir checkpoints/ablation

    # Multiple scales
    python benchmarks/compare_results.py --dir checkpoints/ablation --scales small medium large
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.trainer import TrainMetrics

# Walmart brand colors per variant
VARIANT_COLORS = {
    'vanilla': '#888888',
    'baseline': '#888888',
    'iterative': '#0053e2',
    'topo': '#2a8703',
    'types': '#ffc220',
    'full': '#ea1100',
}

VARIANT_LINESTYLES = {
    'baseline': '--',
}


def load_all_metrics(base_dir: str, scales: list[str]) -> dict[str, TrainMetrics]:
    """Load metrics.json from each variant subdirectory, across scales.

    Returns dict keyed by "{scale}/{variant}" (e.g. "small/full").
    Falls back to flat layout {base_dir}/variant/metrics.json when
    the scale subdirectory doesn't exist (backward compat).
    """
    results: dict[str, TrainMetrics] = {}
    base = Path(base_dir)
    if not base.exists():
        print(f"Directory not found: {base_dir}")
        return results

    for scale in scales:
        scale_dir = base / scale
        # Prefer {base}/{scale}/variant/ layout
        if scale_dir.is_dir():
            _load_variants_from(scale_dir, scale, results)
        else:
            # Fallback: flat layout {base}/variant/ (original behavior)
            _load_variants_from(base, scale, results)

    return results


def _load_variants_from(
    search_dir: Path, scale: str, out: dict[str, TrainMetrics]
) -> None:
    """Scan *search_dir* for variant subdirectories containing metrics.json."""
    for subdir in sorted(search_dir.iterdir()):
        if not subdir.is_dir():
            continue
        metrics_path = subdir / 'metrics.json'
        if metrics_path.exists():
            key = f"{scale}/{subdir.name}"
            out[key] = TrainMetrics.load(str(metrics_path))


def _parse_key(key: str) -> tuple[str, str]:
    """Split 'scale/variant' into (scale, variant)."""
    parts = key.split('/', 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ('default', parts[0])


def _group_by_scale(
    results: dict[str, TrainMetrics],
) -> dict[str, dict[str, TrainMetrics]]:
    """Group results into {scale: {variant: metrics}}."""
    grouped: dict[str, dict[str, TrainMetrics]] = defaultdict(dict)
    for key, m in results.items():
        scale, variant = _parse_key(key)
        grouped[scale][variant] = m
    return dict(grouped)


# ── Summary printing ─────────────────────────────────────────────────

def _print_variant_table(variants: dict[str, TrainMetrics], header: str) -> None:
    """Print the per-variant comparison table for one scale."""
    print(f"\n{'='*85}")
    print(f"  {header}")
    print(f"{'='*85}")

    print(
        f"\n  {'Variant':<12} {'Params':>8} {'Final LM':>10} "
        f"{'Best PPL':>10} {'Final PPL':>10} {'Time':>8} "
        f"{'Coord Spr':>10}"
    )
    print(f"  {'-'*72}")

    baseline_ppl = None
    for name, m in variants.items():
        final_lm = m.lm_losses[-1] if m.lm_losses else float('nan')
        final_ppl = m.eval_ppls[-1] if m.eval_ppls else float('nan')
        best_ppl = min(m.eval_ppls) if m.eval_ppls else float('nan')
        t_min = m.total_time_s / 60
        coord_spr = m.coord_spreads[-1] if m.coord_spreads else 0.0

        if name in ('baseline', 'vanilla'):
            baseline_ppl = final_ppl

        print(
            f"  {name:<12} {m.total_params/1e6:>7.1f}M "
            f"{final_lm:>10.4f} {best_ppl:>10.2f} {final_ppl:>10.2f} "
            f"{t_min:>7.1f}m {coord_spr:>10.4f}"
        )

    # Relative improvement vs baseline / vanilla
    if baseline_ppl and len(variants) > 1:
        ref_name = 'baseline' if 'baseline' in variants else 'vanilla'
        print(f"\n  Relative PPL improvement vs {ref_name} ({baseline_ppl:.2f}):")
        for name, m in variants.items():
            if name in ('baseline', 'vanilla') or not m.eval_ppls:
                continue
            final_ppl = m.eval_ppls[-1]
            delta = (baseline_ppl - final_ppl) / baseline_ppl * 100
            arrow = '↓' if delta > 0 else '↑'
            print(f"    {name:<12}: {delta:+.2f}% {arrow}")

    # Type routing summary
    print(f"\n  Type Routing:")
    for name, m in variants.items():
        if m.type_entropies:
            print(f"    {name:<12}: entropy={m.type_entropies[-1]:.3f}")
        else:
            print(f"    {name:<12}: (types disabled)")

    # Step coord divergence
    print(f"\n  Iterative Retrieval:")
    for name, m in variants.items():
        if m.step_coord_diffs:
            avg_diff = sum(m.step_coord_diffs[-10:]) / min(10, len(m.step_coord_diffs))
            print(f"    {name:<12}: step coord divergence={avg_diff:.4f}")
        else:
            print(f"    {name:<12}: (iterative disabled)")

    print()


def _print_cross_scale_section(
    grouped: dict[str, dict[str, TrainMetrics]],
) -> None:
    """Print cross-scale comparison: how each variant's PPL changes across scales."""
    scale_names = sorted(grouped.keys())
    # Collect all variant names across scales
    all_variants: list[str] = []
    seen: set[str] = set()
    for variants in grouped.values():
        for v in variants:
            if v not in seen:
                all_variants.append(v)
                seen.add(v)

    print(f"{'='*85}")
    print("  CROSS-SCALE COMPARISON")
    print(f"{'='*85}")

    # PPL across scales per variant
    scale_header = ''.join(f'{s:>12}' for s in scale_names)
    print(f"\n  {'Variant':<12} {scale_header}")
    print(f"  {'-'*(12 + 12 * len(scale_names))}")

    best_ppls: dict[str, dict[str, float]] = defaultdict(dict)
    for variant in all_variants:
        row = f"  {variant:<12}"
        for scale in scale_names:
            m = grouped.get(scale, {}).get(variant)
            if m and m.eval_ppls:
                ppl = min(m.eval_ppls)
                best_ppls[variant][scale] = ppl
                row += f"{ppl:>12.2f}"
            else:
                row += f"{'—':>12}"
        print(row)

    # Scaling efficiency: does full vs vanilla/baseline gap grow with scale?
    ref_variant = 'vanilla' if 'vanilla' in all_variants else 'baseline'
    test_variant = 'full'
    if ref_variant in best_ppls and test_variant in best_ppls:
        print(f"\n  Scaling Efficiency ('{test_variant}' vs '{ref_variant}' gap):")
        print(f"  {'Scale':<12} {ref_variant + ' PPL':>12} {test_variant + ' PPL':>12} "
              f"{'Gap':>8} {'Rel Δ':>8}")
        print(f"  {'-'*52}")
        for scale in scale_names:
            ref_ppl = best_ppls[ref_variant].get(scale)
            test_ppl = best_ppls[test_variant].get(scale)
            if ref_ppl is not None and test_ppl is not None:
                gap = ref_ppl - test_ppl
                rel = gap / ref_ppl * 100
                print(f"  {scale:<12} {ref_ppl:>12.2f} {test_ppl:>12.2f} "
                      f"{gap:>8.2f} {rel:>7.2f}%")
            else:
                print(f"  {scale:<12} {'—':>12} {'—':>12} {'—':>8} {'—':>8}")

        # Trend verdict
        gaps = []
        for scale in scale_names:
            ref_ppl = best_ppls[ref_variant].get(scale)
            test_ppl = best_ppls[test_variant].get(scale)
            if ref_ppl is not None and test_ppl is not None:
                gaps.append((ref_ppl - test_ppl) / ref_ppl * 100)
        if len(gaps) >= 2:
            if gaps[-1] > gaps[0]:
                print(f"\n  ✅ CubeLM advantage GROWS with scale "
                      f"({gaps[0]:.1f}% → {gaps[-1]:.1f}%)")
            elif gaps[-1] < gaps[0]:
                print(f"\n  ⚠️  CubeLM advantage SHRINKS with scale "
                      f"({gaps[0]:.1f}% → {gaps[-1]:.1f}%)")
            else:
                print(f"\n  ➡️  CubeLM advantage is STABLE across scales")

    print()


def print_summary(results: dict[str, TrainMetrics]) -> None:
    """Print comparison tables, grouped by scale."""
    if not results:
        print("No results found.")
        return

    grouped = _group_by_scale(results)

    for scale in sorted(grouped):
        header = (
            "ABLATION COMPARISON"
            if len(grouped) == 1
            else f"ABLATION COMPARISON — scale: {scale}"
        )
        _print_variant_table(grouped[scale], header)

    if len(grouped) > 1:
        _print_cross_scale_section(grouped)


# ── Plotting ─────────────────────────────────────────────────────────

def _plot_convergence_axes(
    axes, variants: dict[str, TrainMetrics], title_suffix: str = ''
) -> None:
    """Draw the 4 standard convergence subplots on a 2×2 axes array."""
    suffix = f" ({title_suffix})" if title_suffix else ''

    # 1. LM Loss
    ax = axes[0, 0]
    for name, m in variants.items():
        if m.lm_losses:
            ax.plot(
                m.steps, m.lm_losses, label=name,
                color=VARIANT_COLORS.get(name, '#000'),
                linestyle=VARIANT_LINESTYLES.get(name, '-'),
                alpha=0.8,
            )
    ax.set_title(f'Training Loss{suffix}')
    ax.set_xlabel('Step')
    ax.set_ylabel('LM Loss')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Eval PPL
    ax = axes[0, 1]
    for name, m in variants.items():
        if m.eval_ppls:
            ax.plot(
                m.eval_steps, m.eval_ppls, 'o-', label=name,
                color=VARIANT_COLORS.get(name, '#000'),
                linestyle=VARIANT_LINESTYLES.get(name, '-'),
                alpha=0.8,
            )
    ax.set_title(f'Eval Perplexity{suffix}')
    ax.set_xlabel('Step')
    ax.set_ylabel('Perplexity')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Coord Spread
    ax = axes[1, 0]
    for name, m in variants.items():
        if m.coord_spreads:
            ax.plot(
                m.steps, m.coord_spreads, label=name,
                color=VARIANT_COLORS.get(name, '#000'),
                linestyle=VARIANT_LINESTYLES.get(name, '-'),
                alpha=0.8,
            )
    ax.set_title(f'Coordinate Spread{suffix}')
    ax.set_xlabel('Step')
    ax.set_ylabel('Std of centers')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Type Entropy
    ax = axes[1, 1]
    for name, m in variants.items():
        if m.type_entropies:
            ax.plot(
                m.steps, m.type_entropies, label=name,
                color=VARIANT_COLORS.get(name, '#000'),
                linestyle=VARIANT_LINESTYLES.get(name, '-'),
                alpha=0.8,
            )
    ax.set_title(f'Type Routing Entropy{suffix}')
    ax.set_xlabel('Step')
    ax.set_ylabel('Entropy')
    ax.axhline(y=1.099, color='red', linestyle='--', alpha=0.3,
               label='max (uniform)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def _plot_scaling_chart(
    ax, grouped: dict[str, dict[str, TrainMetrics]],
) -> None:
    """The killer chart: best PPL per variant across scales."""
    scale_names = sorted(grouped.keys())
    # Use param count as x-axis when available, otherwise ordinal index
    x_values: list[float] = []
    x_labels: list[str] = []
    for i, scale in enumerate(scale_names):
        # Try to pull param count from any variant at this scale
        params = None
        for m in grouped[scale].values():
            if m.total_params > 0:
                params = m.total_params
                break
        x_values.append(params / 1e6 if params else float(i))
        x_labels.append(scale)

    all_variants: list[str] = []
    seen: set[str] = set()
    for variants in grouped.values():
        for v in variants:
            if v not in seen:
                all_variants.append(v)
                seen.add(v)

    for variant in all_variants:
        ys = []
        xs = []
        for i, scale in enumerate(scale_names):
            m = grouped.get(scale, {}).get(variant)
            if m and m.eval_ppls:
                xs.append(x_values[i])
                ys.append(min(m.eval_ppls))
        if xs:
            ax.plot(
                xs, ys, 'o-', label=variant,
                color=VARIANT_COLORS.get(variant, '#000'),
                linestyle=VARIANT_LINESTYLES.get(variant, '-'),
                linewidth=2, markersize=8, alpha=0.9,
            )

    ax.set_title('Scaling: Best PPL vs Model Size')
    ax.set_xlabel('Parameters (M)')
    ax.set_ylabel('Best Perplexity')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Use scale names as tick labels if we used param counts
    if all(isinstance(x, float) for x in x_values):
        ax.set_xticks(x_values)
        ax.set_xticklabels(
            [f"{l}\n({v:.0f}M)" for l, v in zip(x_labels, x_values)],
            fontsize=8,
        )


def try_plot(
    results: dict[str, TrainMetrics], save_path: str = 'ablation_comparison.png',
) -> None:
    """Plot convergence curves if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed, skipping plots")
        return

    grouped = _group_by_scale(results)
    multi_scale = len(grouped) > 1

    if not multi_scale:
        # Single-scale: classic 2×2 layout
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('CubeLM v2 Ablation Study', fontsize=14, fontweight='bold')
        only_scale = next(iter(grouped))
        _plot_convergence_axes(axes, grouped[only_scale])
    else:
        # Multi-scale: 2×2 convergence (merged) + scaling chart = 5 panels
        fig = plt.figure(figsize=(18, 12))
        fig.suptitle(
            'CubeLM v2 Ablation Study — Cross-Scale',
            fontsize=14, fontweight='bold',
        )

        # Top row: 3 columns — loss, ppl, scaling chart
        ax_loss = fig.add_subplot(2, 3, 1)
        ax_ppl = fig.add_subplot(2, 3, 2)
        ax_scale = fig.add_subplot(2, 3, 3)
        # Bottom row: 3 columns — coord spread, type entropy, (empty or dup)
        ax_coord = fig.add_subplot(2, 3, 4)
        ax_type = fig.add_subplot(2, 3, 5)

        # Merge all variants across scales into convergence plots
        merged: dict[str, TrainMetrics] = {}
        for scale, variants in grouped.items():
            for variant, m in variants.items():
                label = f"{scale}/{variant}"
                merged[label] = m

        # Build a 2×2 array-like for _plot_convergence_axes
        import numpy as np
        conv_axes = np.array([[ax_loss, ax_ppl], [ax_coord, ax_type]])
        _plot_convergence_axes(conv_axes, merged, title_suffix='all scales')

        # The killer chart
        _plot_scaling_chart(ax_scale, grouped)

        # Hide unused 6th subplot
        ax_empty = fig.add_subplot(2, 3, 6)
        ax_empty.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Plot saved to {save_path}")


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Compare ablation results')
    parser.add_argument(
        '--dir', type=str, default='checkpoints/ablation',
        help='Base directory with variant subdirectories',
    )
    parser.add_argument(
        '--scales', nargs='+', default=['small'],
        help='Scale(s) to compare, e.g. --scales small medium large',
    )
    parser.add_argument(
        '--plot', type=str, default='ablation_comparison.png',
        help='Path to save comparison plot',
    )
    args = parser.parse_args()

    results = load_all_metrics(args.dir, args.scales)
    print_summary(results)
    if results:
        try_plot(results, args.plot)


if __name__ == '__main__':
    main()
