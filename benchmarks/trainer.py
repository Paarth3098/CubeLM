"""
Training engine shared across all benchmark scripts.

Provides a single `train()` function that handles:
  - Forward/backward with gradient accumulation
  - Auxiliary losses (topological, type diversity, type specialization)
  - Warmup + cosine LR schedule
  - v3 3-phase training (grid → grid+late → full)
  - Periodic evaluation
  - Checkpoint saving
  - File logging per run
  - Metric collection for downstream comparison
"""

import json
import logging
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cubelm import CubeLMv2Config
from cubelm.losses import TopologicalLoss, TypeSpecializationLoss

from benchmarks.model import BenchmarkLM


@dataclass
class TrainMetrics:
    """Collected during training for later comparison."""
    variant: str = ''
    scale: str = 'small'
    steps: List[int] = field(default_factory=list)
    lm_losses: List[float] = field(default_factory=list)
    topo_losses: List[float] = field(default_factory=list)
    type_entropies: List[float] = field(default_factory=list)
    eval_losses: List[float] = field(default_factory=list)
    eval_ppls: List[float] = field(default_factory=list)
    eval_steps: List[int] = field(default_factory=list)
    coord_spreads: List[float] = field(default_factory=list)
    step_coord_diffs: List[float] = field(default_factory=list)
    grid_grad_norms: List[float] = field(default_factory=list)
    phases: List[int] = field(default_factory=list)
    total_time_s: float = 0.0
    total_params: int = 0

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'TrainMetrics':
        with open(path) as f:
            data = json.load(f)
            valid = {f.name for f in __import__('dataclasses').fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in valid})


def _cosine_lr(step: int, warmup: int, total: int, lr: float) -> float:
    if step < warmup:
        return lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ─────────────────────────────────────────────────────────
# File Logger
# ─────────────────────────────────────────────────────────

def _setup_logger(variant: str, scale: str, save_dir: str) -> logging.Logger:
    """Create a file logger named after the run config.

    Log file: {save_dir}/{variant}_{scale}_{timestamp}.log
    """
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_name = f"{variant}_{scale}_{ts}"
    log_path = os.path.join(save_dir, f"{log_name}.log")
    os.makedirs(save_dir, exist_ok=True)

    logger = logging.getLogger(log_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter(
        '%(asctime)s | %(message)s', datefmt='%H:%M:%S',
    ))
    logger.addHandler(fh)
    logger.propagate = False

    logger.info(f"Log file: {log_path}")
    return logger


# ─────────────────────────────────────────────────────────
# v3 Alternating Block Training
# ─────────────────────────────────────────────────────────
# Alternate between training the transformer and the cube
# in short blocks, forcing mutual adaptation.
#
# Block 0 (transformer):  steps 0   .. T-1      train transformer, freeze cube
# Block 1 (cube):         steps T   .. T+C-1    train cube, freeze transformer
# Block 2 (transformer):  steps T+C .. 2T+C-1   train transformer, freeze cube
# ...

DEFAULT_TRANSFORMER_BLOCK = 1000
DEFAULT_CUBE_BLOCK = 500


def _get_alternating_phase(
    step: int, transformer_block: int, cube_block: int,
) -> str:
    """Return 'transformer' or 'cube' based on current step."""
    cycle = transformer_block + cube_block
    pos = step % cycle
    return 'transformer' if pos < transformer_block else 'cube'


def _apply_alternating_phase(
    phase: str, model: BenchmarkLM, logger: logging.Logger,
) -> None:
    """Freeze / unfreeze for alternating block training.

    'transformer': Train embed + early + late + ln_f + head + gate_proj.
    'cube':        Train cube_v3 (grid + coord_net + project + gate_proj).

    gate_proj is ALWAYS trainable — it's the bridge between the two
    components.  During T blocks the transformer can learn to close/open
    the gate.  During C blocks the cube can adjust its signal strength.
    """
    def _freeze(module: nn.Module):
        for p in module.parameters():
            p.requires_grad = False

    def _unfreeze(module: nn.Module):
        for p in module.parameters():
            p.requires_grad = True

    if phase == 'transformer':
        _unfreeze(model)
        _freeze(model.cube_v3)
        # Gate is the bridge — always trainable
        _unfreeze(model.cube_v3.gate_proj)
    elif phase == 'cube':
        _freeze(model)
        _unfreeze(model.cube_v3)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"BLOCK [{phase}]: {trainable/1e6:.1f}M / {total/1e6:.1f}M trainable"
    )


def _compute_aux_losses(
    cube_result,
    pooled: torch.Tensor,
    cube_config: CubeLMv2Config,
    topo_loss_fn: TopologicalLoss,
    spec_loss_fn: TypeSpecializationLoss,
    step: int,
) -> Dict[str, torch.Tensor]:
    """Compute all auxiliary losses from a CubeResult."""
    aux = {}
    device = pooled.device

    # Topological loss
    if cube_config.use_topological_loss:
        raw_topo = topo_loss_fn(pooled.detach(), cube_result.all_centers)
        # Warmup ramp
        if step < cube_config.topo_warmup_steps:
            ramp = 0.0
        else:
            elapsed = step - cube_config.topo_warmup_steps
            ramp = min(1.0, elapsed / max(cube_config.topo_rampup_steps, 1))
        aux['topo'] = ramp * cube_config.topo_loss_weight * raw_topo

    # Type diversity (maximize entropy)
    if cube_config.use_memory_types and cube_result.type_weights is not None:
        tw = cube_result.type_weights
        entropy = -(tw * torch.log(tw + 1e-8)).sum(-1).mean()
        aux['type_div'] = -cube_config.type_diversity_weight * entropy
        aux['_type_entropy'] = entropy  # for logging only

    # Type specialization (penalize identical types)
    if (cube_config.use_memory_types
            and cube_result.per_type_features is not None):
        spec = spec_loss_fn(cube_result.per_type_features)
        aux['type_spec'] = cube_config.type_specialization_weight * spec

    return aux


@torch.no_grad()
def evaluate(
    model: BenchmarkLM,
    eval_loader: DataLoader,
    device: torch.device,
    max_batches: int = 50,
    use_amp: bool = False,
    amp_dtype=torch.bfloat16,
) -> Dict[str, float]:
    """Compute eval loss and perplexity."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i, batch in enumerate(eval_loader):
        if i >= max_batches:
            break
        ids = batch['input_ids'].to(device)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            logits, _, _, _, _ = model(ids)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, model.vocab_size),
                ids[:, 1:].reshape(-1),
                reduction='sum',
            )
        total_loss += loss.item()
        total_tokens += ids[:, 1:].numel()

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))  # cap to avoid overflow
    model.train()
    return {'eval_loss': avg_loss, 'eval_ppl': ppl}


def train(
    variant: str,
    model: BenchmarkLM,
    cube_config: CubeLMv2Config,
    train_loader: DataLoader,
    eval_loader: Optional[DataLoader],
    device: torch.device,
    total_steps: int = 10_000,
    lr: float = 3e-4,
    warmup_steps: int = 500,
    gradient_accumulation: int = 4,
    clip_grad_norm: float = 1.0,
    eval_every: int = 500,
    save_every: int = 2000,
    save_dir: str = 'checkpoints',
    log_every: int = 50,
    use_amp: bool = False,
    amp_dtype=torch.bfloat16,
    scale: str = 'small',
    activation_checkpointing: bool = False,
    resume_from: Optional[str] = None,
    transformer_block: int = DEFAULT_TRANSFORMER_BLOCK,
    cube_block: int = DEFAULT_CUBE_BLOCK,
) -> TrainMetrics:
    """Train a BenchmarkLM and collect metrics."""
    model = model.to(device)
    model.train()

    # ── File logger ──
    logger = _setup_logger(variant, scale, save_dir)

    # ── Optimizer — separate param groups per architecture ──
    if cube_config is not None and model.has_cube:
        optimizer = torch.optim.AdamW([
            {'params': list(model.cube.grid_params()), 'lr': lr * 0.1,
             'weight_decay': 0.0},
            {'params': list(model.cube.gru_params()), 'lr': lr * 0.5},
            {'params': list(model.cube.controller_params()), 'lr': lr},
            {'params': [
                p for n, p in model.named_parameters()
                if 'cube' not in n
            ], 'lr': lr, 'weight_decay': 0.1},
        ])
    elif model.has_cube_v3:
        # v3: joint training — no alternating freeze.
        # Grid gets high LR (lr * 10) because entries are raw features,
        # not weight matrices.  Short gradient path (3 hops) means
        # joint training works fine without tricks.
        late_params = [
            p for n, p in model.named_parameters()
            if any(k in n for k in ('late.', 'ln_f.', 'head.'))
        ]
        early_params = [
            p for n, p in model.named_parameters()
            if any(k in n for k in ('early.', 'embed.', 'pos_embed.'))
        ]
        optimizer = torch.optim.AdamW([
            {'params': list(model.cube_v3.grid_params()),
             'lr': lr * 10, 'weight_decay': 0.0},
            {'params': list(model.cube_v3.non_grid_params()),
             'lr': lr},
            {'params': late_params,
             'lr': lr, 'weight_decay': 0.1},
            {'params': early_params,
             'lr': lr, 'weight_decay': 0.1},
        ])
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.1,
        )

    # Store initial LRs for schedule (do NOT read back from pg each step)
    initial_lrs = [pg['lr'] for pg in optimizer.param_groups]

    # AMP: GradScaler only needed for fp16 (bf16 doesn't need loss scaling)
    use_fp16_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_fp16_scaler)

    topo_loss_fn = TopologicalLoss()
    spec_loss_fn = TypeSpecializationLoss()

    metrics = TrainMetrics(
        variant=variant,
        scale=scale,
        total_params=model.param_count(),
    )

    is_v3 = model.has_cube_v3

    # ── Resume from checkpoint ──
    start_step = 0
    if resume_from is not None:
        if os.path.isdir(resume_from):
            # Find latest checkpoint in directory
            ckpts = sorted(
                [f for f in os.listdir(resume_from) if f.startswith('step_') and f.endswith('.pt')],
                key=lambda f: int(f.split('_')[1].split('.')[0]),
            )
            if ckpts:
                resume_from = os.path.join(resume_from, ckpts[-1])
                print(f"  Found latest checkpoint: {resume_from}")
            else:
                print(f"  No checkpoints found in {resume_from}, starting fresh")
                resume_from = None

        if resume_from is not None:
            print(f"  Resuming from {resume_from}")
            ckpt = torch.load(resume_from, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            if 'scaler' in ckpt:
                scaler.load_state_dict(ckpt['scaler'])
            start_step = ckpt['step']
            if 'metrics' in ckpt:
                saved_metrics = ckpt['metrics']
                metrics.steps = saved_metrics.get('steps', [])
                metrics.lm_losses = saved_metrics.get('lm_losses', [])
                metrics.topo_losses = saved_metrics.get('topo_losses', [])
                metrics.type_entropies = saved_metrics.get('type_entropies', [])
                metrics.eval_losses = saved_metrics.get('eval_losses', [])
                metrics.eval_ppls = saved_metrics.get('eval_ppls', [])
                metrics.eval_steps = saved_metrics.get('eval_steps', [])
                metrics.coord_spreads = saved_metrics.get('coord_spreads', [])
                metrics.step_coord_diffs = saved_metrics.get('step_coord_diffs', [])
            print(f"  Resumed at step {start_step}, continuing to {total_steps}")

    start_time = time.time()
    data_iter = iter(train_loader)
    accumulated_loss = 0.0
    global_step = start_step
    micro_step = 0

    amp_status = f"{amp_dtype}" if use_amp else "off"
    header_lines = [
        f"\n{'='*70}",
        f"  Training: {variant} | scale={scale} | "
        f"{model.param_count()/1e6:.1f}M params | device={device}",
        f"  steps={total_steps} | batch={train_loader.batch_size} | "
        f"grad_accum={gradient_accumulation} | AMP={amp_status}",
    ]
    if activation_checkpointing:
        header_lines.append(f"  activation_checkpointing=enabled")
    if is_v3:
        header_lines.append(
            f"  v3 joint training | grid_lr={lr * 10:.2e} | "
            f"coord_diversity_loss=0.1"
        )
    header_lines.append(f"{'='*70}\n")
    header = '\n'.join(header_lines)
    print(header)
    logger.info(header)

    pbar = tqdm(total=total_steps, initial=start_step, desc=f"Training {variant}", unit="step",
                dynamic_ncols=True)

    # Track current alternating phase for v3
    current_alt_phase = None

    while global_step < total_steps:
        # -- v3: joint training (no alternating freeze) --
        # All params train every step.  The 3-hop gradient path is
        # short enough for joint optimisation and avoids stale Adam
        # momentum caused by alternating freeze/unfreeze.

        # Get next batch (loop over dataset)
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        ids = batch['input_ids'].to(device)

        # Forward (with optional AMP autocast)
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            logits, cube_result, v3_coords, v3_live_coords, v3_gate = model(ids)
            lm_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, model.vocab_size),
                ids[:, 1:].reshape(-1),
            )

            # Aux losses (only for CubeLM variants)
            if cube_config is not None and cube_result is not None:
                pooled = model.encode(ids)
                aux = _compute_aux_losses(
                    cube_result, pooled, cube_config,
                    topo_loss_fn, spec_loss_fn, global_step,
                )
                aux_total = sum(
                    v for k, v in aux.items() if not k.startswith('_')
                )
            else:
                aux = {}
                aux_total = 0.0

            # v3 coordinate diversity loss — penalise all chunks
            # mapping to the same coordinate (c_spread collapse).
            # Uses live_coords (with grad) so the coord_net learns.
            if is_v3 and v3_live_coords is not None and len(v3_live_coords) > 1:
                all_c = torch.cat(v3_live_coords, dim=1)  # (B, n_chunks*n_lookups, 3)
                coord_var = all_c.var(dim=1).mean()        # mean variance across batch
                coord_div_loss = -0.1 * coord_var          # maximise spread
                aux_total = aux_total + coord_div_loss

            total_loss = (lm_loss + aux_total) / gradient_accumulation

        # Backward (scaler handles fp16; bf16 uses plain backward)
        scaler.scale(total_loss).backward()
        accumulated_loss += lm_loss.item()
        micro_step += 1

        # Gradient accumulation step
        if micro_step % gradient_accumulation == 0:
            # LR schedule
            current_lr = _cosine_lr(global_step, warmup_steps, total_steps, lr)
            ratio = current_lr / lr if lr > 0 else 0.0
            for pg, init_lr in zip(optimizer.param_groups, initial_lrs):
                pg['lr'] = init_lr * ratio

            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

            # v3 grid gradient norms (must read BEFORE zero_grad)
            if model.has_cube_v3:
                gnorm = sum(
                    p.grad.norm().item() for p in model.cube_v3.grid_params()
                    if p.grad is not None
                )
                metrics.grid_grad_norms.append(gnorm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # Collect metrics
            avg_lm = accumulated_loss / gradient_accumulation
            metrics.steps.append(global_step)
            metrics.lm_losses.append(avg_lm)

            topo_val = aux.get('topo', torch.tensor(0.0)).item()
            metrics.topo_losses.append(topo_val)

            ent_val = aux.get('_type_entropy', torch.tensor(0.0)).item()
            metrics.type_entropies.append(ent_val)

            metrics.coord_spreads.append(
                cube_result.all_centers.std(dim=0).mean().item()
                if cube_result is not None else 0.0
            )

            # v3 coord spread (from chunked retrieval)
            if v3_coords is not None and len(v3_coords) > 0:
                all_c = torch.cat(v3_coords, dim=1)  # (B, n_chunks * n_lookups, 3)
                metrics.coord_spreads[-1] = all_c.std(dim=1).mean().item()

            # Step coord divergence
            K = cube_config.K_per_step if cube_config else 0
            n_steps = cube_config.n_retrieval_steps if cube_config else 0
            if (cube_config is not None
                    and cube_config.use_iterative_retrieval
                    and n_steps > 1
                    and cube_result is not None):
                c = cube_result.all_centers.detach()
                diff = (c[:, :K] - c[:, K:2*K]).abs().mean().item()
                metrics.step_coord_diffs.append(diff)

            # Log
            if global_step % log_every == 0:
                parts = [f"step {global_step:5d}",
                         f"lm={avg_lm:.4f}"]
                if cube_config is not None and cube_config.use_topological_loss:
                    parts.append(f"topo={topo_val:.4f}")
                if cube_config is not None and cube_config.use_memory_types:
                    parts.append(f"ent={ent_val:.3f}")
                if cube_result is not None:
                    parts.append(f"k={cube_result.k_values.float().mean():.1f}")
                elif is_v3:
                    grid_gnorm = metrics.grid_grad_norms[-1] if metrics.grid_grad_norms else 0.0
                    coord_spread = metrics.coord_spreads[-1] if metrics.coord_spreads else 0.0
                    parts.append(f"grid_gn={grid_gnorm:.4f}")
                    parts.append(f"c_spread={coord_spread:.4f}")
                    parts.append(f"gate={v3_gate:.3f}")
                else:
                    parts.append("k=N/A")
                parts.append(f"lr={current_lr:.2e}")
                line = '  ' + ' | '.join(parts)
                tqdm.write(line)
                logger.info(line.strip())

            accumulated_loss = 0.0
            global_step += 1
            pbar.update(1)
            pbar.set_postfix_str(
                f"lm={avg_lm:.4f} lr={current_lr:.2e}"
                + (f" ppl={metrics.eval_ppls[-1]:.1f}" if metrics.eval_ppls else "")
            )

            # Eval
            if eval_loader and global_step % eval_every == 0:
                ev = evaluate(model, eval_loader, device,
                              use_amp=use_amp, amp_dtype=amp_dtype)
                metrics.eval_steps.append(global_step)
                metrics.eval_losses.append(ev['eval_loss'])
                metrics.eval_ppls.append(ev['eval_ppl'])
                eval_msg = (f"  >>> EVAL step {global_step}: "
                            f"loss={ev['eval_loss']:.4f} ppl={ev['eval_ppl']:.2f}")
                tqdm.write(eval_msg)
                logger.info(eval_msg.strip())

            # Save
            if global_step % save_every == 0:
                ckpt_path = os.path.join(save_dir, variant,
                                         f'step_{global_step}.pt')
                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                torch.save({
                    'step': global_step,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(),
                    'metrics': asdict(metrics),
                }, ckpt_path)
                save_msg = f"  >>> Saved {ckpt_path}"
                tqdm.write(save_msg)
                logger.info(save_msg.strip())

    pbar.close()
    metrics.total_time_s = time.time() - start_time

    # Final eval
    if eval_loader:
        ev = evaluate(model, eval_loader, device,
                      use_amp=use_amp, amp_dtype=amp_dtype)
        metrics.eval_steps.append(global_step)
        metrics.eval_losses.append(ev['eval_loss'])
        metrics.eval_ppls.append(ev['eval_ppl'])
        final_msg = (f"  FINAL EVAL: loss={ev['eval_loss']:.4f} "
                     f"ppl={ev['eval_ppl']:.2f}")
        print(f"\n{final_msg}")
        logger.info(final_msg)

    # Save metrics
    metrics_path = os.path.join(save_dir, variant, 'metrics.json')
    metrics.save(metrics_path)
    summary = (f"  Metrics saved to {metrics_path}\n"
               f"  Total time: {metrics.total_time_s/60:.1f} min")
    print(summary + '\n')
    logger.info(summary)

    # Clean up logger file handles
    for h in logger.handlers[:]:
        h.close()
        logger.removeHandler(h)

    return metrics
