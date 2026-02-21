#!/usr/bin/env python3
"""
Compare ablation results across variants.

Reads metrics.json files from each variant's checkpoint directory
and produces a summary table + convergence plots (if matplotlib available).

Usage:
    python benchmarks/compare_results.py --dir checkpoints/ablation
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.trainer import TrainMetrics


def load_all_metrics(base_dir: str) -> dict:
    """Load metrics.json from each subdirectory."""
    results = {}
    base = Path(base_dir)
    if not base.exists():
        print(f"Directory not found: {base_dir}")
        return results

    for subdir in sorted(base.iterdir()):
        metrics_path = subdir / 'metrics.json'
        if metrics_path.exists():
            results[subdir.name] = TrainMetrics.load(str(metrics_path))

    return results


def print_summary(results: dict):
    """Print a comparison table."""
    if not results:
        print("No results found.")
        return

    print(f"\n{'='*85}")
    print("  ABLATION COMPARISON")
    print(f"{'='*85}")

    # Main table
    print(f"\n  {'Variant':<12} {'Params':>8} {'Final LM':>10} "
          f"{'Best PPL':>10} {'Final PPL':>10} {'Time':>8} "
          f"{'Coord Spr':>10}")
    print(f"  {'-'*72}")

    baseline_ppl = None
    for name, m in results.items():
        final_lm = m.lm_losses[-1] if m.lm_losses else float('nan')
        final_ppl = m.eval_ppls[-1] if m.eval_ppls else float('nan')
        best_ppl = min(m.eval_ppls) if m.eval_ppls else float('nan')
        t_min = m.total_time_s / 60
        coord_spr = m.coord_spreads[-1] if m.coord_spreads else 0.0

        if name == 'baseline':
            baseline_ppl = final_ppl

        print(
            f"  {name:<12} {m.total_params/1e6:>7.1f}M "
            f"{final_lm:>10.4f} {best_ppl:>10.2f} {final_ppl:>10.2f} "
            f"{t_min:>7.1f}m {coord_spr:>10.4f}"
        )

    # Relative improvement
    if baseline_ppl and len(results) > 1:
        print(f"\n  Relative PPL improvement vs baseline ({baseline_ppl:.2f}):")
        for name, m in results.items():
            if name == 'baseline' or not m.eval_ppls:
                continue
            final_ppl = m.eval_ppls[-1]
            delta = (baseline_ppl - final_ppl) / baseline_ppl * 100
            arrow = '↓' if delta > 0 else '↑'
            print(f"    {name:<12}: {delta:+.2f}% {arrow}")

    # Type routing summary
    print(f"\n  Type Routing:")
    for name, m in results.items():
        if m.type_entropies:
            final_ent = m.type_entropies[-1]
            print(f"    {name:<12}: entropy={final_ent:.3f}")
        else:
            print(f"    {name:<12}: (types disabled)")

    # Step coord divergence
    print(f"\n  Iterative Retrieval:")
    for name, m in results.items():
        if m.step_coord_diffs:
            avg_diff = sum(m.step_coord_diffs[-10:]) / 10
            print(f"    {name:<12}: step coord divergence={avg_diff:.4f}")
        else:
            print(f"    {name:<12}: (iterative disabled)")

    print()


def try_plot(results: dict, save_path: str = 'ablation_comparison.png'):
    """Plot convergence curves if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed, skipping plots")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('CubeLM v2 Ablation Study', fontsize=14, fontweight='bold')

    colors = {
        'baseline': '#888888',
        'iterative': '#0053e2',
        'topo': '#2a8703',
        'types': '#ffc220',
        'full': '#ea1100',
    }

    # 1. LM Loss
    ax = axes[0, 0]
    for name, m in results.items():
        if m.lm_losses:
            ax.plot(m.steps, m.lm_losses, label=name,
                    color=colors.get(name, '#000'), alpha=0.8)
    ax.set_title('Training Loss')
    ax.set_xlabel('Step')
    ax.set_ylabel('LM Loss')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Eval PPL
    ax = axes[0, 1]
    for name, m in results.items():
        if m.eval_ppls:
            ax.plot(m.eval_steps, m.eval_ppls, 'o-', label=name,
                    color=colors.get(name, '#000'), alpha=0.8)
    ax.set_title('Eval Perplexity')
    ax.set_xlabel('Step')
    ax.set_ylabel('Perplexity')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Coord Spread
    ax = axes[1, 0]
    for name, m in results.items():
        if m.coord_spreads:
            ax.plot(m.steps, m.coord_spreads, label=name,
                    color=colors.get(name, '#000'), alpha=0.8)
    ax.set_title('Coordinate Spread')
    ax.set_xlabel('Step')
    ax.set_ylabel('Std of centers')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Type Entropy
    ax = axes[1, 1]
    for name, m in results.items():
        if m.type_entropies:
            ax.plot(m.steps, m.type_entropies, label=name,
                    color=colors.get(name, '#000'), alpha=0.8)
    ax.set_title('Type Routing Entropy')
    ax.set_xlabel('Step')
    ax.set_ylabel('Entropy')
    ax.axhline(y=1.099, color='red', linestyle='--', alpha=0.3,
               label='max (uniform)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare ablation results')
    parser.add_argument('--dir', type=str, default='checkpoints/ablation',
                        help='Base directory with variant subdirectories')
    parser.add_argument('--plot', type=str, default='ablation_comparison.png',
                        help='Path to save comparison plot')
    args = parser.parse_args()

    results = load_all_metrics(args.dir)
    print_summary(results)
    if results:
        try_plot(results, args.plot)


if __name__ == '__main__':
    main()
