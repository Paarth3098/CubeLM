#!/usr/bin/env python3
"""
Layer 1: Ablation Study
========================
Trains 5 model variants (baseline, +iterative, +topo, +types, full)
on the same dataset with the same hyperparameters.

Usage:
    # Train all variants:
    python benchmarks/train_ablation.py

    # Train a single variant:
    python benchmarks/train_ablation.py --variant full

    # Use random data (no deps):
    python benchmarks/train_ablation.py --dataset random

    # Quick smoke test (500 steps):
    python benchmarks/train_ablation.py --steps 500 --eval-every 100

Estimated time on 3060 Ti:
    ~2-3 hours per variant, ~12-15 hours for all 5.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.configs import get_ablation_configs, get_model_hparams, TRAIN_HPARAMS
from benchmarks.model import BenchmarkLM
from benchmarks.data import load_wikitext, load_random
from benchmarks.trainer import train


def main():
    parser = argparse.ArgumentParser(description='CubeLM v2 Ablation Study')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['vanilla', 'baseline', 'iterative', 'topo', 'types', 'full'],
                        help='Train a specific variant (default: all)')
    parser.add_argument('--dataset', type=str, default='wikitext-2',
                        choices=['wikitext-2', 'wikitext-103', 'random'],
                        help='Training dataset')
    parser.add_argument('--steps', type=int, default=None,
                        help='Override total training steps')
    parser.add_argument('--eval-every', type=int, default=None,
                        help='Override eval frequency')
    parser.add_argument('--save-dir', type=str, default='checkpoints/ablation',
                        help='Base directory for checkpoints')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (auto-detected if not set)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        print("\u26a0\ufe0f  No GPU found, running on CPU (will be slow)")

    # Training params
    tp = dict(TRAIN_HPARAMS)
    if args.steps:
        tp['total_steps'] = args.steps
    if args.eval_every:
        tp['eval_every'] = args.eval_every

    torch.manual_seed(args.seed)

    # Data
    print(f"\nLoading dataset: {args.dataset}")
    vocab_size = 32000  # same across all variants

    if args.dataset == 'random':
        train_loader = load_random(
            vocab_size=vocab_size,
            seq_len=tp['seq_len'],
            batch_size=tp['batch_size'],
        )
        eval_loader = load_random(
            vocab_size=vocab_size,
            seq_len=tp['seq_len'],
            batch_size=tp['batch_size'],
            n_samples=500,
        )
    elif args.dataset.startswith('wikitext'):
        variant = args.dataset.split('-')[1]
        train_loader = load_wikitext(
            variant=variant, split='train',
            seq_len=tp['seq_len'], batch_size=tp['batch_size'],
        )
        eval_loader = load_wikitext(
            variant=variant, split='validation',
            seq_len=tp['seq_len'], batch_size=tp['batch_size'],
        )
        if train_loader is None:
            print("Falling back to random data")
            train_loader = load_random(
                vocab_size=vocab_size,
                seq_len=tp['seq_len'],
                batch_size=tp['batch_size'],
            )
            eval_loader = load_random(
                vocab_size=vocab_size,
                seq_len=tp['seq_len'],
                batch_size=tp['batch_size'],
                n_samples=500,
            )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # Variants to train
    all_configs = get_ablation_configs()
    if args.variant:
        variants = {args.variant: all_configs[args.variant]}
    else:
        variants = all_configs

    # Train each variant
    results = {}
    for name, cube_config in variants.items():
        print(f"\n{'#'*70}")
        print(f"  VARIANT: {name}")
        if cube_config is None:
            print(f"  VANILLA transformer (no CubeLM)")
        else:
            print(f"  iterative={cube_config.use_iterative_retrieval} | "
                  f"topo={cube_config.use_topological_loss} | "
                  f"types={cube_config.use_memory_types}")
        print(f"{'#'*70}")

        torch.manual_seed(args.seed)  # same init for all variants

        model_hparams = get_model_hparams(name)
        model = BenchmarkLM(
            cube_config=cube_config,
            **model_hparams,
        )

        metrics = train(
            variant=name,
            model=model,
            cube_config=cube_config,
            train_loader=train_loader,
            eval_loader=eval_loader,
            device=device,
            total_steps=tp['total_steps'],
            lr=tp['lr'],
            warmup_steps=tp['warmup_steps'],
            gradient_accumulation=tp['gradient_accumulation'],
            clip_grad_norm=tp['clip_grad_norm'],
            eval_every=tp['eval_every'],
            save_every=tp['save_every'],
            save_dir=args.save_dir,
        )

        results[name] = metrics

    # Summary
    print(f"\n{'='*70}")
    print("  ABLATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Variant':<15} {'Params':>10} {'Final LM':>10} "
          f"{'Eval PPL':>10} {'Time':>10}")
    print(f"  {'-'*55}")
    for name, m in results.items():
        final_lm = m.lm_losses[-1] if m.lm_losses else float('nan')
        eval_ppl = m.eval_ppls[-1] if m.eval_ppls else float('nan')
        t_min = m.total_time_s / 60
        print(f"  {name:<15} {m.total_params:>10,} {final_lm:>10.4f} "
              f"{eval_ppl:>10.2f} {t_min:>8.1f}m")
    print()


if __name__ == '__main__':
    main()
