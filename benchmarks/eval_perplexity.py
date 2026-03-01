#!/usr/bin/env python3
"""
Layer 3: Standard LM Perplexity Evaluation
============================================
Evaluates a trained checkpoint on standard benchmarks:
  - WikiText-2
  - WikiText-103 (if available)
  - Random (fallback/sanity check)

Usage:
    python benchmarks/eval_perplexity.py \
        --checkpoint checkpoints/ablation/full/step_10000.pt \
        --datasets wikitext-2
"""

import argparse
import math
import os
import sys
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.configs import get_ablation_configs, get_model_hparams, get_scale_configs, MODEL_HPARAMS
from benchmarks.model import BenchmarkLM
from benchmarks.data import load_wikitext, load_random


@torch.no_grad()
def compute_perplexity(
    model: BenchmarkLM,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int = 0,  # 0 = all
) -> Dict[str, float]:
    """Compute perplexity on a dataset."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    for batch in dataloader:
        if max_batches > 0 and n_batches >= max_batches:
            break
        ids = batch['input_ids'].to(device)
        logits, _, _ = model(ids)

        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, model.vocab_size),
            ids[:, 1:].reshape(-1),
            reduction='sum',
        )
        total_loss += loss.item()
        total_tokens += ids[:, 1:].numel()
        n_batches += 1

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))

    model.train()
    return {
        'loss': avg_loss,
        'perplexity': ppl,
        'tokens_evaluated': total_tokens,
        'batches': n_batches,
    }


@torch.no_grad()
def compute_perplexity_by_context(
    model: BenchmarkLM,
    dataloader: DataLoader,
    device: torch.device,
    context_positions: list = None,
    max_batches: int = 50,
) -> Dict[int, float]:
    """Compute perplexity as a function of position in sequence.

    Tests whether CubeLM helps with long-range dependencies:
    the model should maintain lower perplexity at later positions.
    """
    if context_positions is None:
        context_positions = [32, 64, 128, 192, 255]

    model.eval()
    position_losses = {pos: [] for pos in context_positions}

    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        ids = batch['input_ids'].to(device)
        logits, _ = model(ids)  # (B, S, V)

        for pos in context_positions:
            if pos >= logits.shape[1]:
                continue
            # Loss at this specific position
            loss = F.cross_entropy(
                logits[:, pos-1, :],  # predict token at pos
                ids[:, pos],
                reduction='mean',
            )
            position_losses[pos].append(loss.item())

    result = {}
    for pos in context_positions:
        if position_losses[pos]:
            avg = sum(position_losses[pos]) / len(position_losses[pos])
            result[pos] = math.exp(min(avg, 20))

    model.train()
    return result


def main():
    parser = argparse.ArgumentParser(
        description='CubeLM v2 Perplexity Evaluation',
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--variant', type=str, default='full',
                        choices=['vanilla', 'baseline', 'iterative', 'topo', 'types', 'full'])
    parser.add_argument('--scale', type=str, default='small',
                        choices=['small', 'medium', 'large'])
    parser.add_argument('--datasets', type=str, default='wikitext-2',
                        help='Comma-separated: wikitext-2,wikitext-103')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--seq-len', type=int, default=None)
    parser.add_argument('--context-analysis', action='store_true',
                        help='Also compute perplexity by position')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # Scale-aware defaults for seq_len and batch_size
    _, _, _, train_hp = get_scale_configs(args.scale)
    seq_len = args.seq_len if args.seq_len is not None else train_hp['seq_len']
    batch_size = args.batch_size if args.batch_size is not None else train_hp['batch_size']

    # Build model
    cube_config = get_ablation_configs(args.scale)[args.variant]
    model_hparams = get_model_hparams(args.variant, args.scale)
    vocab_size = model_hparams['vocab_size']
    model = BenchmarkLM(cube_config=cube_config, **model_hparams)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model'])
        print(f"Loaded: {args.checkpoint}")
    else:
        print("\u26a0\ufe0f  No checkpoint — evaluating untrained model")

    model = model.to(device)

    print(f"\n{'='*60}")
    print(f"  Perplexity Evaluation: {args.variant} (scale={args.scale})")
    print(f"  Device: {device} | Seq len: {seq_len} | Batch: {batch_size}")
    print(f"{'='*60}\n")

    dataset_names = [d.strip() for d in args.datasets.split(',')]

    for ds_name in dataset_names:
        print(f"\n\u2500\u2500 {ds_name} \u2500\u2500")

        if ds_name.startswith('wikitext'):
            variant = ds_name.split('-')[1]
            loader = load_wikitext(
                variant=variant, split='test',
                seq_len=seq_len, batch_size=batch_size,
                max_vocab_size=vocab_size,
            )
            if loader is None:
                loader = load_random(
                    vocab_size=MODEL_HPARAMS['vocab_size'],
                    seq_len=seq_len, batch_size=batch_size,
                    n_samples=500,
                )
                print("  (using random data as fallback)")
        else:
            loader = load_random(
                vocab_size=MODEL_HPARAMS['vocab_size'],
                seq_len=seq_len, batch_size=batch_size,
                n_samples=500,
            )

        result = compute_perplexity(model, loader, device)
        print(f"  Loss:       {result['loss']:.4f}")
        print(f"  Perplexity: {result['perplexity']:.2f}")
        print(f"  Tokens:     {result['tokens_evaluated']:,}")

        # Context-position analysis
        if args.context_analysis:
            print(f"\n  Perplexity by position:")
            pos_ppls = compute_perplexity_by_context(
                model, loader, device,
            )
            for pos, ppl in sorted(pos_ppls.items()):
                bar = '\u2588' * min(int(ppl / 50), 40)
                print(f"    pos={pos:3d}: ppl={ppl:8.2f}  {bar}")

    print()


if __name__ == '__main__':
    main()
