"""
Ablation configs for CubeLM v2 benchmarks.

All configs are sized for an 8GB RTX 3060 Ti.
Each ablation variant toggles one feature at a time.
"""

from dataclasses import replace

from cubelm import CubeLMv2Config

# ── Shared CubeLM base (features OFF by default) ──
_CUBE_BASE = CubeLMv2Config(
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
    # All features OFF as default
    use_iterative_retrieval=False,
    n_retrieval_steps=1,
    K_per_step=6,
    use_dynamic_k=True,
    K_min=1,
    use_topological_loss=False,
    topo_loss_weight=0.01,
    topo_warmup_steps=500,
    topo_rampup_steps=2000,
    use_memory_types=False,
    n_memory_types=3,
    memory_type_mode='lightweight',
    type_diversity_weight=0.005,
    type_specialization_weight=0.005,
)

# ── Model hyperparams (not in CubeLMv2Config) ──
MODEL_HPARAMS = dict(
    vocab_size=32000,
    d_model=256,
    n_heads=4,
    n_early=2,
    n_late=2,
    dropout=0.1,
)

# ── Training hyperparams ──
TRAIN_HPARAMS = dict(
    seq_len=256,
    batch_size=8,
    gradient_accumulation=4,
    lr=3e-4,
    weight_decay=0.1,
    total_steps=10_000,
    warmup_steps=500,
    eval_every=500,
    save_every=2000,
    clip_grad_norm=1.0,
    seed=42,
)


# ── Vanilla transformer model hparams ──
# Uses more layers (3+3=6) instead of cube (2+2=4 + cube) to match param count.
VANILLA_HPARAMS = dict(
    vocab_size=32000,
    d_model=256,
    n_heads=4,
    n_early=3,
    n_late=3,
    dropout=0.1,
)


# ── 6 Ablation Variants ──

def get_ablation_configs():
    """Return dict of variant_name -> CubeLMv2Config (None for vanilla)."""
    return {
        # Vanilla: pure transformer, NO cube, extra layers to match params
        'vanilla': None,

        # A: CubeLM v1 behavior — single-shot, no topo, no types
        'baseline': _CUBE_BASE,

        # B: +Iterative retrieval only
        'iterative': replace(
            _CUBE_BASE,
            use_iterative_retrieval=True,
            n_retrieval_steps=3,
            K_per_step=2,
        ),

        # C: +Topological loss only
        'topo': replace(
            _CUBE_BASE,
            use_topological_loss=True,
        ),

        # D: +Memory types only
        'types': replace(
            _CUBE_BASE,
            use_memory_types=True,
        ),

        # E: Full v2 (all features)
        'full': replace(
            _CUBE_BASE,
            use_iterative_retrieval=True,
            n_retrieval_steps=3,
            K_per_step=2,
            use_topological_loss=True,
            use_memory_types=True,
        ),
    }


def get_model_hparams(variant: str) -> dict:
    """Return model hparams for a variant.

    Vanilla gets extra layers to match the param count of CubeLM variants.
    All CubeLM variants share the same transformer config.
    """
    if variant == 'vanilla':
        return VANILLA_HPARAMS
    return MODEL_HPARAMS
