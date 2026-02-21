#!/usr/bin/env python3
"""
Layer 2: Architecture Diagnostics
==================================
Runs after training to validate that each feature is actually working:
  1. Step diversity    - do retrieval steps look at different places?
  2. GRU utilization   - is the GRU actually changing context?
  3. Topology quality  - do similar inputs cluster in coord space?
  4. Type routing      - does the router use all types meaningfully?

Usage:
    # Run all diagnostics on a trained model:
    python benchmarks/run_diagnostics.py --checkpoint checkpoints/ablation/full/step_10000.pt

    # Or run on an untrained model (tests that metrics aren't degenerate):
    python benchmarks/run_diagnostics.py --untrained

    # Run at medium scale:
    python benchmarks/run_diagnostics.py --scale medium --untrained
"""

import argparse
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.configs import (
    get_ablation_configs,
    get_model_hparams,
    get_scale_configs,
    MODEL_HPARAMS,
)
from benchmarks.model import BenchmarkLM
from benchmarks.data import load_random, load_ag_news


# ──────────────────────────────────────────────────────────────────
# Diagnostic 1: Step Diversity
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def diagnose_step_diversity(
    model: BenchmarkLM,
    dataloader,
    device: torch.device,
    n_batches: int = 50,
) -> Dict[str, float]:
    """Measure how much coordinates and tokens differ across retrieval steps."""
    model.eval()
    cube_config = model.cube.config

    if not cube_config.use_iterative_retrieval or cube_config.n_retrieval_steps < 2:
        print("  [skip] Iterative retrieval disabled")
        return {'skipped': True}

    K = cube_config.K_per_step
    n_steps = cube_config.n_retrieval_steps
    coord_dists = []
    token_sims = []

    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        ids = batch['input_ids'].to(device)
        ids = ids.clamp(0, model.vocab_size - 1)  # safety clamp
        _, result = model(ids)
        centers = result.all_centers  # (B, K_total, 3)
        tokens = result.tokens  # (B, K_total, d_model)

        for s in range(n_steps - 1):
            c_a = centers[:, s*K:(s+1)*K, :]
            c_b = centers[:, (s+1)*K:(s+2)*K, :]
            coord_dists.append(
                (c_a - c_b).norm(dim=-1).mean().item()
            )

            t_a = tokens[:, s*K:(s+1)*K, :].mean(dim=1)
            t_b = tokens[:, (s+1)*K:(s+2)*K, :].mean(dim=1)
            sim = F.cosine_similarity(t_a, t_b, dim=-1).mean().item()
            token_sims.append(sim)

    avg_coord_dist = sum(coord_dists) / len(coord_dists)
    avg_token_sim = sum(token_sims) / len(token_sims)

    status = '✅' if avg_coord_dist > 0.05 else '❌'
    print(f"  {status} Avg step-to-step coord distance: {avg_coord_dist:.4f}"
          f"  (want > 0.05)")
    status = '✅' if avg_token_sim < 0.95 else '❌'
    print(f"  {status} Avg step-to-step token cosine:   {avg_token_sim:.4f}"
          f"  (want < 0.95)")

    model.train()
    return {'coord_dist': avg_coord_dist, 'token_sim': avg_token_sim}


# ──────────────────────────────────────────────────────────────────
# Diagnostic 2: GRU Utilization
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def diagnose_gru_utilization(
    model: BenchmarkLM,
    dataloader,
    device: torch.device,
    n_batches: int = 50,
) -> Dict[str, float]:
    """Measure how much the GRU changes context at each step."""
    model.eval()
    cube_config = model.cube.config

    if not cube_config.use_iterative_retrieval:
        print("  [skip] Iterative retrieval disabled")
        return {'skipped': True}

    gate_changes = []

    def hook_fn(module, inp, out):
        # GRUCell: inp = (input, hx), out = new_hx
        old_h = inp[1]
        new_h = out
        change = (new_h - old_h).abs().mean().item()
        gate_changes.append(change)

    handle = model.cube.controller.context_gru.register_forward_hook(hook_fn)

    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        ids = batch['input_ids'].to(device)
        ids = ids.clamp(0, model.vocab_size - 1)  # safety clamp
        model(ids)

    handle.remove()

    avg_change = sum(gate_changes) / max(len(gate_changes), 1)
    status = '✅' if avg_change > 0.01 else '❌'
    print(f"  {status} Avg GRU context change per step:  {avg_change:.4f}"
          f"  (want > 0.01)")

    model.train()
    return {'gru_change': avg_change}


# ──────────────────────────────────────────────────────────────────
# Diagnostic 3: Topology Quality
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def diagnose_topology(
    model: BenchmarkLM,
    labeled_loader,
    device: torch.device,
    n_batches: int = 50,
) -> Dict[str, float]:
    """Measure intra vs inter cluster coordinate distance using labeled data."""
    model.eval()

    if labeled_loader is None:
        print("  [skip] No labeled dataset available")
        return {'skipped': True}

    coords_by_label = defaultdict(list)

    for i, batch in enumerate(labeled_loader):
        if i >= n_batches:
            break
        ids = batch['input_ids'].to(device)
        ids = ids.clamp(0, model.vocab_size - 1)  # safety clamp
        _, result = model(ids)
        coord_mean = result.all_centers.mean(dim=1).cpu()  # (B, 3)

        labels = batch['label']  # (B,)
        label_names = batch['label_name']

        for j in range(ids.shape[0]):
            coords_by_label[label_names[j]].append(coord_mean[j])

    if len(coords_by_label) < 2:
        print("  [skip] Need at least 2 label categories")
        return {'skipped': True}

    # Intra-cluster distances
    intra_dists = []
    for label, coords in coords_by_label.items():
        if len(coords) < 2:
            continue
        stacked = torch.stack(coords)
        dists = torch.cdist(stacked, stacked)
        mask = ~torch.eye(len(coords), dtype=torch.bool)
        intra_dists.append(dists[mask].mean().item())

    # Inter-cluster distances
    labels = list(coords_by_label.keys())
    inter_dists = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            ci = torch.stack(coords_by_label[labels[i]])
            cj = torch.stack(coords_by_label[labels[j]])
            inter_dists.append(torch.cdist(ci, cj).mean().item())

    avg_intra = sum(intra_dists) / max(len(intra_dists), 1)
    avg_inter = sum(inter_dists) / max(len(inter_dists), 1)
    ratio = avg_inter / (avg_intra + 1e-8)

    status = '✅' if ratio > 1.3 else ('⚠\ufe0f' if ratio > 1.0 else '❌')
    print(f"  Intra-cluster coord distance: {avg_intra:.4f}")
    print(f"  Inter-cluster coord distance: {avg_inter:.4f}")
    print(f"  {status} Separation ratio: {ratio:.2f}x  (want > 1.3x)")

    # Per-label breakdown
    for label in sorted(coords_by_label):
        stacked = torch.stack(coords_by_label[label])
        centroid = stacked.mean(dim=0)
        print(f"    {label:15s}: centroid=({centroid[0]:.3f}, "
              f"{centroid[1]:.3f}, {centroid[2]:.3f})  "
              f"n={len(coords_by_label[label])}")

    model.train()
    return {'intra_dist': avg_intra, 'inter_dist': avg_inter, 'ratio': ratio}


# ──────────────────────────────────────────────────────────────────
# Diagnostic 4: Type Routing
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def diagnose_type_routing(
    model: BenchmarkLM,
    dataloader,
    device: torch.device,
    n_batches: int = 50,
    labeled: bool = False,
) -> Dict[str, float]:
    """Measure routing distribution and per-category patterns."""
    model.eval()
    cube_config = model.cube.config

    if not cube_config.use_memory_types:
        print("  [skip] Memory types disabled")
        return {'skipped': True}

    all_weights = []
    weights_by_label = defaultdict(list)
    type_names = ['semantic', 'procedural', 'episodic']

    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        ids = batch['input_ids'].to(device)
        ids = ids.clamp(0, model.vocab_size - 1)  # safety clamp
        _, result = model(ids)

        if result.type_weights is not None:
            tw = result.type_weights.cpu()
            all_weights.append(tw)

            if labeled and 'label_name' in batch:
                for j in range(tw.shape[0]):
                    weights_by_label[batch['label_name'][j]].append(tw[j])

    if not all_weights:
        print("  [skip] No type weights collected")
        return {'skipped': True}

    weights = torch.cat(all_weights, dim=0)  # (N, n_types)
    avg = weights.mean(dim=0)
    max_entropy = math.log(cube_config.n_memory_types)
    entropy = -(avg * torch.log(avg + 1e-8)).sum().item()
    utilization = entropy / max_entropy * 100

    status = '✅' if utilization > 60 else ('⚠\ufe0f' if utilization > 30 else '❌')
    print(f"  Avg type weights:")
    for t, name in enumerate(type_names[:cube_config.n_memory_types]):
        print(f"    {name:12s}: {avg[t]:.3f}")
    print(f"  {status} Type utilization: {utilization:.1f}%  (want > 60%)")
    print(f"  Entropy: {entropy:.3f} / {max_entropy:.3f}")

    # Per-label breakdown (if labeled dataset)
    if weights_by_label:
        print(f"\n  Per-category routing:")
        for label in sorted(weights_by_label):
            avg_w = torch.stack(weights_by_label[label]).mean(dim=0)
            dominant = type_names[avg_w.argmax().item()]
            parts = '  '.join(f"{type_names[t][:4]}={avg_w[t]:.3f}"
                              for t in range(len(type_names)))
            print(f"    {label:15s} -> {parts}  (dominant: {dominant})")

    model.train()
    return {'utilization': utilization, 'entropy': entropy}


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='CubeLM v2 Architecture Diagnostics')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--untrained', action='store_true',
                        help='Run on untrained model (sanity check)')
    parser.add_argument('--variant', type=str, default='full',
                        choices=['vanilla', 'baseline', 'iterative',
                                 'topo', 'types', 'full'])
    parser.add_argument('--scale', type=str, default='small',
                        choices=['small', 'medium', 'large'],
                        help='Model scale (small/medium/large)')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--n-batches', type=int, default=50)
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # Build model using scale-aware config helpers
    cube_config = get_ablation_configs(args.scale)[args.variant]
    model_hparams = get_model_hparams(args.variant, args.scale)
    model = BenchmarkLM(cube_config=cube_config, **model_hparams)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model'])
        print(f"Loaded checkpoint: {args.checkpoint}")

    model = model.to(device)

    # Data — pass max_vocab_size so token IDs stay within embedding bounds
    vocab_size = model_hparams['vocab_size']
    random_loader = load_random(
        vocab_size=vocab_size, seq_len=256, batch_size=8,
    )
    ag_loader = load_ag_news(
        batch_size=8,
        max_vocab_size=vocab_size,
    )

    # Run diagnostics
    print(f"\n{'='*70}")
    print(f"  Architecture Diagnostics: {args.variant} (scale={args.scale})")
    print(f"  {'(untrained)' if args.untrained else '(trained)'}")
    print(f"{'='*70}")

    results = {}

    print(f"\n── 1. Step Diversity ──")
    results['step_diversity'] = diagnose_step_diversity(
        model, random_loader, device, args.n_batches,
    )

    print(f"\n── 2. GRU Utilization ──")
    results['gru_util'] = diagnose_gru_utilization(
        model, random_loader, device, args.n_batches,
    )

    print(f"\n── 3. Topology Quality ──")
    results['topology'] = diagnose_topology(
        model, ag_loader, device, args.n_batches,
    )

    print(f"\n── 4. Type Routing ──")
    loader_for_routing = ag_loader or random_loader
    results['type_routing'] = diagnose_type_routing(
        model, loader_for_routing, device, args.n_batches,
        labeled=(ag_loader is not None),
    )

    print(f"\n{'='*70}")
    print("  DIAGNOSTICS COMPLETE")
    print(f"{'='*70}\n")

    return results


if __name__ == '__main__':
    main()
