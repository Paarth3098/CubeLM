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

    # Multi-scale training:
    python benchmarks/train_ablation.py --scale medium --amp
    python benchmarks/train_ablation.py --scale large --amp --activation-checkpointing

Estimated time on 3060 Ti:
    ~2-3 hours per variant, ~12-15 hours for all 5.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.configs import (
    get_ablation_configs,
    get_model_hparams,
    get_scale_configs,
)
from benchmarks.model import BenchmarkLM
from benchmarks.data import load_wikitext, load_random, load_pile_streaming
from benchmarks.trainer import train, DEFAULT_TRANSFORMER_BLOCK, DEFAULT_CUBE_BLOCK
from cubelm.v3 import CubeLMv3Config


def main():
    parser = argparse.ArgumentParser(description='CubeLM v2 Ablation Study')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['vanilla', 'vanilla_v3', 'baseline', 'iterative', 'topo', 'types', 'full', 'lean', 'v3'],
                        help='Train a specific variant (default: all)')
    parser.add_argument('--skip', type=str, nargs='+', default=[],
                        choices=['vanilla', 'vanilla_v3', 'baseline', 'iterative', 'topo', 'types', 'full', 'lean', 'v3'],
                        help='Skip specific variants (e.g. --skip vanilla baseline)')
    parser.add_argument('--dataset', type=str, default='wikitext-2',
                        choices=['wikitext-2', 'wikitext-103', 'random', 'slimpajama'],
                        help='Training dataset')
    parser.add_argument('--scale', type=str, default='small',
                        choices=['small', 'medium', 'large', 'max8gb'],
                        help='Model/training scale (default: small)')
    parser.add_argument('--amp', action='store_true',
                        help='Enable mixed precision training (bfloat16)')
    parser.add_argument('--activation-checkpointing', action='store_true',
                        help='Enable activation checkpointing to save memory')
    parser.add_argument('--steps', type=int, default=None,
                        help='Override total training steps')
    parser.add_argument('--eval-every', type=int, default=None,
                        help='Override eval frequency')
    parser.add_argument('--save-dir', type=str, default='checkpoints/ablation',
                        help='Base directory for checkpoints')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (auto-detected if not set)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from latest checkpoint for each variant')
    parser.add_argument('--transformer-block', type=int, default=None,
                        help='v3 alternating: transformer block size (default: 100)')
    parser.add_argument('--cube-block', type=int, default=None,
                        help='v3 alternating: cube block size (default: 50)')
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

    # Scale-aware configs
    cube_base, model_hp, vanilla_hp, train_hp = get_scale_configs(args.scale)
    vocab_size = model_hp['vocab_size']

    # Training params from scale, with CLI overrides
    tp = dict(train_hp)
    if args.steps:
        tp['total_steps'] = args.steps
    if args.eval_every:
        tp['eval_every'] = args.eval_every

    # Save dir includes scale for separation
    save_dir = os.path.join(args.save_dir, args.scale)

    torch.manual_seed(args.seed)

    # Data
    print(f"\nLoading dataset: {args.dataset}")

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
            max_vocab_size=vocab_size,
        )
        eval_loader = load_wikitext(
            variant=variant, split='validation',
            seq_len=tp['seq_len'], batch_size=tp['batch_size'],
            max_vocab_size=vocab_size,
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
    elif args.dataset == 'slimpajama':
        train_loader = load_pile_streaming(
            split='train',
            seq_len=tp['seq_len'],
            batch_size=tp['batch_size'],
            max_vocab_size=vocab_size,
        )
        # For eval, use a small wikitext-2 validation set
        eval_loader = load_wikitext(
            variant='2', split='validation',
            seq_len=tp['seq_len'], batch_size=tp['batch_size'],
            max_vocab_size=vocab_size,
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
    all_configs = get_ablation_configs(scale=args.scale)
    if args.variant:
        variants = {args.variant: all_configs[args.variant]}
    else:
        variants = {k: v for k, v in all_configs.items() if k not in args.skip}

    if not variants:
        print("No variants to train (all skipped).")
        return

    if args.skip:
        print(f"Skipping variants: {', '.join(args.skip)}")

    # Train each variant
    results = {}
    for name, cube_config in variants.items():
        is_v3 = isinstance(cube_config, CubeLMv3Config)

        print(f"\n{'#'*70}")
        print(f"  VARIANT: {name}  |  SCALE: {args.scale}")
        if cube_config is None:
            print(f"  VANILLA transformer (no CubeLM)")
        elif is_v3:
            print(f"  CubeLM v3 (chunked retrieval)")
            print(f"  chunk_size={cube_config.chunk_size} | n_lookups={cube_config.n_lookups}")
            print(f"  grid: {cube_config.n_levels} levels, 2^{cube_config.log2_hashmap_size} entries, d_feat={cube_config.d_feature}")
        else:
            print(f"  iterative={cube_config.use_iterative_retrieval} | "
                  f"topo={cube_config.use_topological_loss} | "
                  f"types={cube_config.use_memory_types}")
        if args.amp:
            print(f"  AMP: bfloat16")
        if args.activation_checkpointing:
            print(f"  Activation checkpointing: enabled")
        print(f"{'#'*70}")

        torch.manual_seed(args.seed)  # same init for all variants

        model_hparams = get_model_hparams(name, scale=args.scale)
        model = BenchmarkLM(
            cube_config=None if is_v3 else cube_config,
            cube_v3_config=cube_config if is_v3 else None,
            activation_checkpointing=args.activation_checkpointing,
            **model_hparams,
        )

        resume_path = None
        if args.resume:
            variant_ckpt_dir = os.path.join(save_dir, name)
            if os.path.isdir(variant_ckpt_dir):
                resume_path = variant_ckpt_dir

        metrics = train(
            variant=name,
            model=model,
            cube_config=None if is_v3 else cube_config,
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
            save_dir=save_dir,
            use_amp=args.amp,
            amp_dtype=torch.bfloat16,
            scale=args.scale,
            activation_checkpointing=args.activation_checkpointing,
            resume_from=resume_path,
            transformer_block=args.transformer_block or DEFAULT_TRANSFORMER_BLOCK,
            cube_block=args.cube_block or DEFAULT_CUBE_BLOCK,
        )

        results[name] = metrics

    # Summary
    print(f"\n{'='*70}")
    print(f"  ABLATION SUMMARY  (scale={args.scale})")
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
