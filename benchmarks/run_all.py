#!/usr/bin/env python3
"""
Master Benchmark Runner
========================
Runs all benchmark layers in sequence:
  1. Ablation training (or quick smoke test)
  2. Architecture diagnostics
  3. Efficiency benchmarks
  4. Comparison + plots

Usage:
    # Full run (overnight, ~15 hours on 3060 Ti):
    PYTHONPATH=. python benchmarks/run_all.py

    # Quick smoke test (30 min):
    PYTHONPATH=. python benchmarks/run_all.py --quick

    # Skip training, just run diagnostics + efficiency:
    PYTHONPATH=. python benchmarks/run_all.py --skip-training
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


SCALE_CHOICES = ['small', 'medium', 'large', 'max8gb']


def main():
    parser = argparse.ArgumentParser(description='CubeLM v2 Full Benchmark Suite')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: 500 steps, random data')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip ablation training, run diagnostics only')
    parser.add_argument('--dataset', type=str, default='wikitext-2',
                        choices=['wikitext-2', 'wikitext-103', 'random', 'slimpajama'])
    parser.add_argument('--save-dir', type=str, default='checkpoints/ablation')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--scale', type=str, default='small',
                        choices=[*SCALE_CHOICES, 'all'],
                        help='Model scale to benchmark (default: small)')
    parser.add_argument('--amp', action='store_true',
                        help='Enable mixed precision (AMP) training')
    parser.add_argument('--activation-checkpointing', action='store_true',
                        help='Enable activation checkpointing to save memory')
    parser.add_argument('--skip', type=str, nargs='+', default=[],
                        choices=['vanilla', 'baseline', 'iterative', 'topo', 'types', 'full', 'lean'],
                        help='Skip specific variants during training')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from latest checkpoint for each variant')
    args = parser.parse_args()

    scales = SCALE_CHOICES if args.scale == 'all' else [args.scale]

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n\U0001f3ae GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device('cpu')
        print("\n\u26a0\ufe0f  Running on CPU (will be slow)")

    start = time.time()

    scale_label = ', '.join(scales)
    print(f"\n{'\u2550'*70}")
    print(f"  CubeLM v2 BENCHMARK SUITE")
    print(f"  Mode: {'quick' if args.quick else 'full'} | "
          f"Device: {device} | Dataset: {args.dataset}")
    print(f"  Scale: {scale_label} | "
          f"AMP: {'on' if args.amp else 'off'} | "
          f"Act-ckpt: {'on' if args.activation_checkpointing else 'off'}")
    print(f"{'\u2550'*70}")

    # ─────────────────────────────────────────────────────────────────
    # Layer 1: Ablation Training
    # ─────────────────────────────────────────────────────────────────

    if not args.skip_training:
        from benchmarks.train_ablation import main as train_main

        for scale in scales:
            print(f"\n\n{'\u2501'*70}")
            print(f"  LAYER 1: Ablation Training [{scale}]")
            print(f"{'\u2501'*70}\n")

            train_args = ['--save-dir', args.save_dir, '--scale', scale]
            if args.quick:
                train_args += ['--dataset', 'random', '--steps', '500',
                               '--eval-every', '100']
            else:
                train_args += ['--dataset', args.dataset]

            if args.device:
                train_args += ['--device', args.device]
            if args.amp:
                train_args.append('--amp')
            if args.activation_checkpointing:
                train_args.append('--activation-checkpointing')
            if args.skip:
                train_args += ['--skip'] + args.skip
            if args.resume:
                train_args.append('--resume')

            old_argv = sys.argv
            sys.argv = ['train_ablation.py'] + train_args
            try:
                train_main()
            finally:
                sys.argv = old_argv

    # ─────────────────────────────────────────────────────────────────
    # Layer 2: Architecture Diagnostics
    # ─────────────────────────────────────────────────────────────────

    # Diagnostics run once on 'small' for speed (even when --scale all)
    diag_scale = 'small' if args.scale == 'all' else args.scale

    print(f"\n\n{'\u2501'*70}")
    print(f"  LAYER 2: Architecture Diagnostics [{diag_scale}]")
    print(f"{'\u2501'*70}\n")

    from benchmarks.run_diagnostics import main as diag_main

    ckpt_path = os.path.join(args.save_dir, diag_scale, 'full', 'step_2000.pt')
    diag_args = ['--variant', 'full']
    if os.path.exists(ckpt_path):
        diag_args += ['--checkpoint', ckpt_path]
    else:
        diag_args += ['--untrained']

    if args.device:
        diag_args += ['--device', args.device]

    old_argv = sys.argv
    sys.argv = ['run_diagnostics.py'] + diag_args
    try:
        diag_main()
    finally:
        sys.argv = old_argv

    # ─────────────────────────────────────────────────────────────────
    # Layer 5: Efficiency Benchmarks
    # ─────────────────────────────────────────────────────────────────

    # Efficiency runs once on 'small' for speed (even when --scale all)
    eff_scale = 'small' if args.scale == 'all' else args.scale

    print(f"\n\n{'\u2501'*70}")
    print(f"  LAYER 5: Efficiency Benchmarks [{eff_scale}]")
    print(f"{'\u2501'*70}\n")

    from benchmarks.eval_efficiency import main as eff_main

    eff_args = []
    if args.device:
        eff_args += ['--device', args.device]

    old_argv = sys.argv
    sys.argv = ['eval_efficiency.py'] + eff_args
    try:
        eff_main()
    finally:
        sys.argv = old_argv

    # ─────────────────────────────────────────────────────────────────
    # Comparison
    # ─────────────────────────────────────────────────────────────────

    if not args.skip_training:
        print(f"\n\n{'\u2501'*70}")
        print("  COMPARISON")
        print(f"{'\u2501'*70}\n")

        from benchmarks.compare_results import main as cmp_main

        cmp_args = ['compare_results.py', '--dir', args.save_dir,
                    '--scales', *scales]
        old_argv = sys.argv
        sys.argv = cmp_args
        try:
            cmp_main()
        finally:
            sys.argv = old_argv

    # ─────────────────────────────────────────────────────────────────
    # Done
    # ─────────────────────────────────────────────────────────────────

    elapsed = time.time() - start
    print(f"\n{'\u2550'*70}")
    print(f"  ALL BENCHMARKS COMPLETE")
    print(f"  Total time: {elapsed/60:.1f} min ({elapsed/3600:.1f} hours)")
    print(f"{'\u2550'*70}\n")


if __name__ == '__main__':
    main()
