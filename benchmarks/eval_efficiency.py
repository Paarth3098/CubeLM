#!/usr/bin/env python3
"""
Layer 5: Efficiency Benchmarks
================================
Measures throughput, latency, and VRAM for each ablation variant.

Usage:
    python benchmarks/eval_efficiency.py
    python benchmarks/eval_efficiency.py --variant full --batch-size 8
"""

import argparse
import os
import sys
import time
from typing import Dict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.configs import get_ablation_configs, get_model_hparams, get_scale_configs
from benchmarks.model import BenchmarkLM


def benchmark_throughput(
    model: BenchmarkLM,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
    n_warmup: int = 10,
    n_measure: int = 100,
) -> Dict[str, float]:
    """Measure forward-pass throughput (tokens/sec)."""
    model.eval()
    ids = torch.randint(0, model.vocab_size, (batch_size, seq_len), device=device)

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            model(ids)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    start = time.perf_counter()
    for _ in range(n_measure):
        with torch.no_grad():
            model(ids)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    total_tokens = batch_size * seq_len * n_measure
    tok_per_sec = total_tokens / elapsed
    ms_per_batch = elapsed / n_measure * 1000

    return {
        'tokens_per_sec': tok_per_sec,
        'ms_per_batch': ms_per_batch,
        'batches_measured': n_measure,
    }


def benchmark_training_throughput(
    model: BenchmarkLM,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
    n_warmup: int = 5,
    n_measure: int = 50,
) -> Dict[str, float]:
    """Measure forward + backward throughput (tokens/sec)."""
    model.train()
    ids = torch.randint(0, model.vocab_size, (batch_size, seq_len), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Warmup
    for _ in range(n_warmup):
        logits, _, _ = model(ids)
        loss = logits.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure
    start = time.perf_counter()
    for _ in range(n_measure):
        logits, _ = model(ids)
        loss = logits.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    total_tokens = batch_size * seq_len * n_measure
    tok_per_sec = total_tokens / elapsed
    ms_per_step = elapsed / n_measure * 1000

    return {
        'train_tokens_per_sec': tok_per_sec,
        'ms_per_train_step': ms_per_step,
    }


def benchmark_vram(
    model: BenchmarkLM,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
) -> Dict[str, float]:
    """Measure peak GPU VRAM during forward + backward."""
    if device.type != 'cuda':
        return {'peak_vram_mb': 0, 'note': 'CPU mode, no VRAM'}

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    ids = torch.randint(0, model.vocab_size, (batch_size, seq_len), device=device)
    logits, _ = model(ids)
    loss = logits.sum()
    loss.backward()

    peak_mb = torch.cuda.max_memory_allocated(device) / 1e6
    total_mb = torch.cuda.get_device_properties(device).total_memory / 1e6

    return {
        'peak_vram_mb': peak_mb,
        'total_vram_mb': total_mb,
        'utilization_pct': peak_mb / total_mb * 100,
    }


def main():
    parser = argparse.ArgumentParser(description='CubeLM v2 Efficiency Benchmarks')
    parser.add_argument('--variant', type=str, default=None,
                        choices=['vanilla', 'baseline', 'iterative', 'topo', 'types', 'full'])
    parser.add_argument('--scale', type=str, default='small',
                        choices=['small', 'medium', 'large'])
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--seq-len', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # Scale-aware defaults for batch_size and seq_len
    _, _, _, train_hp = get_scale_configs(args.scale)
    batch_size = args.batch_size if args.batch_size is not None else train_hp['batch_size']
    seq_len = args.seq_len if args.seq_len is not None else train_hp['seq_len']

    all_configs = get_ablation_configs(scale=args.scale)
    if args.variant:
        variants = {args.variant: all_configs[args.variant]}
    else:
        variants = all_configs

    print(f"\n{'='*80}")
    print(f"  Efficiency Benchmarks | scale={args.scale} | device={device} | "
          f"batch={batch_size} | seq_len={seq_len}")
    print(f"{'='*80}\n")

    # Header
    print(f"  {'Variant':<12} {'Params':>8} {'Fwd tok/s':>12} "
          f"{'Fwd ms':>8} {'Train tok/s':>12} {'Train ms':>10} "
          f"{'VRAM MB':>10}")
    print(f"  {'-'*78}")

    for name, cube_config in variants.items():
        model_hparams = get_model_hparams(name, scale=args.scale)
        model = BenchmarkLM(cube_config=cube_config, **model_hparams).to(device)
        params = model.param_count()

        fwd = benchmark_throughput(
            model, device, batch_size, seq_len,
            n_warmup=5, n_measure=30,
        )
        trn = benchmark_training_throughput(
            model, device, batch_size, seq_len,
            n_warmup=3, n_measure=20,
        )
        vram = benchmark_vram(model, device, batch_size, seq_len)

        print(
            f"  {name:<12} {params/1e6:>7.1f}M "
            f"{fwd['tokens_per_sec']:>12,.0f} "
            f"{fwd['ms_per_batch']:>7.1f} "
            f"{trn['train_tokens_per_sec']:>12,.0f} "
            f"{trn['ms_per_train_step']:>9.1f} "
            f"{vram.get('peak_vram_mb', 0):>9.0f}"
        )

        # Cleanup
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print()


if __name__ == '__main__':
    main()
