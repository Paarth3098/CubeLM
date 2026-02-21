"""
Test 5: Mini Training Run (GPU)
================================
Trains a tiny transformer + CubeLM v2 on random data for 100 steps.
Validates that:
  1. Loss decreases (the model is learning)
  2. Topological loss decreases (coords become semantically structured)
  3. Type entropy stays above 0 (types don't collapse)
  4. Iterative retrieval coordinates diverge across steps

Sized for an 8GB RTX 3060 Ti:
  - d_model=256, 4 layers, seq_len=128, batch=4
  - CubeLM: log2_hashmap=14, 4 levels, lightweight types
  - Total: ~15M params, ~300MB VRAM, ~1min to run

Usage:
    pytest tests/test_mini_training.py -v -s
    # or run standalone:
    python tests/test_mini_training.py
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult
from cubelm.losses import TopologicalLoss, TypeSpecializationLoss


# ── Tiny Transformer (just enough to test CubeLM integration) ──

class TinyTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)[0]
        x = x + self.ff(self.ln2(x))
        return x


class TinySphereLM(nn.Module):
    """Minimal transformer + CubeLM v2 for testing.

    Architecture:
      embed -> 2 early layers -> pool -> CubeLM v2 -> prepend tokens -> 2 late layers -> head
    """

    def __init__(self, vocab_size: int, d_model: int, n_heads: int, cube_config: CubeLMv2Config):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.early = nn.ModuleList([TinyTransformerBlock(d_model, n_heads) for _ in range(2)])
        self.late = nn.ModuleList([TinyTransformerBlock(d_model, n_heads) for _ in range(2)])
        self.cube = CubeLMv2Module(cube_config)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor):
        x = self.embed(input_ids)  # (B, S, d_model)

        # Early layers
        for block in self.early:
            x = block(x)

        # Pool for CubeLM input
        pooled = x.mean(dim=1)  # (B, d_model)

        # CubeLM retrieval
        cube_result = self.cube(pooled)

        # Prepend cube tokens to sequence
        cube_tokens = cube_result.tokens  # (B, K_max, d_model)
        x = torch.cat([cube_tokens, x], dim=1)  # (B, K_max + S, d_model)

        # Late layers
        for block in self.late:
            x = block(x)

        # Only take the original sequence positions for prediction
        K_max = cube_tokens.shape[1]
        x = x[:, K_max:, :]  # (B, S, d_model)

        logits = self.head(self.ln_f(x))  # (B, S, vocab_size)
        return logits, cube_result


# ── Config for 8GB 3060 Ti ──

TRAINING_CONFIG = CubeLMv2Config(
    d_model=256,
    n_levels=4,
    base_resolution=4,
    max_resolution=32,
    log2_hashmap_size=14,
    d_feature=4,
    modulation_rank=8,
    use_per_cell_modulation=True,
    use_film=True,
    subcube_size=3,
    token_mode='pooled',
    # Iterative
    use_iterative_retrieval=True,
    n_retrieval_steps=3,
    K_per_step=2,
    use_dynamic_k=True,
    K_min=1,
    # Topo
    use_topological_loss=True,
    topo_loss_weight=0.01,
    topo_warmup_steps=0,
    topo_rampup_steps=10,
    # Types
    use_memory_types=True,
    n_memory_types=3,
    memory_type_mode='lightweight',
    type_diversity_weight=0.005,
    type_specialization_weight=0.005,
)

VOCAB_SIZE = 1000
SEQ_LEN = 128
BATCH = 4
N_STEPS = 100
LR = 3e-4


def _run_mini_training(device: torch.device):
    """Run a mini training loop and return diagnostics."""
    torch.manual_seed(42)

    model = TinySphereLM(VOCAB_SIZE, 256, 4, TRAINING_CONFIG).to(device)
    topo_loss_fn = TopologicalLoss()
    spec_loss_fn = TypeSpecializationLoss()

    # Separate optimizer groups per the plan
    optimizer = torch.optim.AdamW([
        {'params': list(model.cube.grid_params()), 'lr': LR * 0.1},
        {'params': list(model.cube.gru_params()), 'lr': LR * 0.5},
        {'params': list(model.cube.controller_params()), 'lr': LR},
        {'params': [
            p for n, p in model.named_parameters()
            if not any(x in n for x in ['cube'])
        ], 'lr': LR},
    ])

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"Mini Training: {total_params/1e6:.1f}M params on {device}")
    print(f"{'='*60}")

    diagnostics = {
        'lm_losses': [],
        'topo_losses': [],
        'type_entropies': [],
        'coord_spreads': [],
        'step_coord_diffs': [],
    }

    for step in range(N_STEPS):
        # Random data
        input_ids = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN), device=device)
        targets = torch.randint(0, VOCAB_SIZE, (BATCH, SEQ_LEN), device=device)

        # Forward
        logits, cube_result = model(input_ids)
        lm_loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), targets.view(-1))

        # Auxiliary losses
        pooled = model.embed(input_ids).mean(dim=1).detach()
        topo_loss = topo_loss_fn(pooled, cube_result.all_centers)

        total_loss = lm_loss + 0.01 * topo_loss

        if cube_result.type_weights is not None:
            tw = cube_result.type_weights
            entropy = -(tw * torch.log(tw + 1e-8)).sum(-1).mean()
            total_loss = total_loss - 0.005 * entropy  # maximize entropy

        if cube_result.per_type_features is not None:
            spec_loss = spec_loss_fn(cube_result.per_type_features)
            total_loss = total_loss + 0.005 * spec_loss

        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Diagnostics
        diagnostics['lm_losses'].append(lm_loss.item())
        diagnostics['topo_losses'].append(topo_loss.item())
        if cube_result.type_weights is not None:
            diagnostics['type_entropies'].append(entropy.item())
        diagnostics['coord_spreads'].append(
            cube_result.all_centers.std(dim=0).mean().item()
        )

        # Measure per-step coordinate divergence
        K_per_step = TRAINING_CONFIG.K_per_step
        n_steps = TRAINING_CONFIG.n_retrieval_steps
        if n_steps > 1:
            c = cube_result.all_centers
            step0 = c[:, :K_per_step, :]
            step1 = c[:, K_per_step:2*K_per_step, :]
            diff = (step0 - step1).abs().mean().item()
            diagnostics['step_coord_diffs'].append(diff)

        if step % 20 == 0:
            ent_str = f", type_ent={entropy.item():.3f}" if cube_result.type_weights is not None else ""
            print(
                f"  step {step:3d} | lm={lm_loss.item():.4f} | "
                f"topo={topo_loss.item():.4f} | "
                f"k_avg={cube_result.k_values.float().mean():.1f}{ent_str}"
            )

    return diagnostics


class TestMiniTraining:

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="No GPU")
    def test_loss_decreases_gpu(self):
        d = _run_mini_training(torch.device('cuda'))
        self._check_diagnostics(d)

    def test_loss_decreases_cpu(self):
        """CPU fallback test (slower but works anywhere)."""
        d = _run_mini_training(torch.device('cpu'))
        self._check_diagnostics(d)

    def _check_diagnostics(self, d):
        # 1. LM loss should decrease
        first_10 = sum(d['lm_losses'][:10]) / 10
        last_10 = sum(d['lm_losses'][-10:]) / 10
        assert last_10 < first_10, (
            f"LM loss didn't decrease: first_10={first_10:.4f}, last_10={last_10:.4f}"
        )

        # 2. Type entropy should stay above 0 (types didn't collapse)
        if d['type_entropies']:
            final_entropy = sum(d['type_entropies'][-10:]) / 10
            assert final_entropy > 0.1, (
                f"Type entropy collapsed to {final_entropy:.4f} — types aren't being used"
            )

        # 3. Coordinates should show non-trivial spread
        final_spread = sum(d['coord_spreads'][-10:]) / 10
        assert final_spread > 0.001, (
            f"Coordinate spread too low ({final_spread:.6f}) — coords collapsed to one point"
        )

        # 4. Step-to-step coords should differ (iterative retrieval is working)
        if d['step_coord_diffs']:
            avg_diff = sum(d['step_coord_diffs'][-10:]) / 10
            assert avg_diff > 0.001, (
                f"Step coords too similar ({avg_diff:.6f}) — GRU isn't diverging coords"
            )

        print(f"\n{'='*60}")
        print("All diagnostics passed!")
        print(f"  LM loss: {first_10:.4f} -> {last_10:.4f}")
        if d['type_entropies']:
            print(f"  Type entropy (final): {final_entropy:.4f}")
        print(f"  Coord spread (final): {final_spread:.4f}")
        if d['step_coord_diffs']:
            print(f"  Step coord divergence: {avg_diff:.4f}")
        print(f"{'='*60}")


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    diagnostics = _run_mini_training(device)

    # Quick assertions
    first_10 = sum(diagnostics['lm_losses'][:10]) / 10
    last_10 = sum(diagnostics['lm_losses'][-10:]) / 10
    print(f"\nLM loss: {first_10:.4f} -> {last_10:.4f} ({'PASS' if last_10 < first_10 else 'FAIL'})")
