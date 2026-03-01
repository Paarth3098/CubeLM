"""
Ablation configs for CubeLM v2 benchmarks.

All configs are sized for an 8GB RTX 3060 Ti (small/medium) or 24GB RTX 3090 (large).
Each ablation variant toggles one feature at a time.

Scales:
  - small  (~22M params)  — original config
  - medium (~80M params)  — d_model=512, 6 levels
  - large  (~150M params) — d_model=768, 8 levels
  - max8gb (~350M params) — d_model=1024, squeeze into 8GB VRAM w/ AMP
"""

from dataclasses import replace

from cubelm import CubeLMv2Config
from cubelm.v3 import CubeLMv3Config

# ─────────────────────────────────────────────────────────
# SMALL scale (~22M params) — original configs
# ─────────────────────────────────────────────────────────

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

MODEL_HPARAMS = dict(
    vocab_size=32000,
    d_model=256,
    n_heads=4,
    n_early=2,
    n_late=2,
    dropout=0.1,
)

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

# Vanilla: extra layers (3+3=6) instead of cube (2+2=4 + cube) to match params.
VANILLA_HPARAMS = dict(
    vocab_size=32000,
    d_model=256,
    n_heads=4,
    n_early=3,
    n_late=3,
    dropout=0.1,
)

# ─────────────────────────────────────────────────────────
# MEDIUM scale (~80M params)
# ─────────────────────────────────────────────────────────

_CUBE_MEDIUM = replace(
    _CUBE_BASE,
    d_model=512,
    n_levels=6,
    log2_hashmap_size=15,
    modulation_rank=12,
)

MODEL_HPARAMS_MEDIUM = dict(
    vocab_size=32000,
    d_model=512,
    n_heads=8,
    n_early=3,
    n_late=3,
    dropout=0.1,
)

TRAIN_HPARAMS_MEDIUM = dict(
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

# Vanilla medium: extra layers (4+4=8) to match CubeLM param count.
VANILLA_HPARAMS_MEDIUM = dict(
    vocab_size=32000,
    d_model=512,
    n_heads=8,
    n_early=4,
    n_late=4,
    dropout=0.1,
)

# ─────────────────────────────────────────────────────────
# LARGE scale (~150M params)
# ─────────────────────────────────────────────────────────

_CUBE_LARGE = replace(
    _CUBE_BASE,
    d_model=768,
    n_levels=8,
    log2_hashmap_size=16,
    d_feature=4,
    modulation_rank=16,
)

MODEL_HPARAMS_LARGE = dict(
    vocab_size=32000,
    d_model=768,
    n_heads=12,
    n_early=3,
    n_late=3,
    dropout=0.1,
)

TRAIN_HPARAMS_LARGE = dict(
    seq_len=256,
    batch_size=4,
    gradient_accumulation=8,
    lr=3e-4,
    weight_decay=0.1,
    total_steps=10_000,
    warmup_steps=500,
    eval_every=500,
    save_every=2000,
    clip_grad_norm=1.0,
    seed=42,
)

# Vanilla large: extra layers (4+4=8) to match CubeLM param count.
VANILLA_HPARAMS_LARGE = dict(
    vocab_size=32000,
    d_model=768,
    n_heads=12,
    n_early=4,
    n_late=4,
    dropout=0.1,
)

# ─────────────────────────────────────────────────────────
# MAX8GB scale (~350M params) — squeeze maximum into 8GB VRAM
# Requires: --amp --activation-checkpointing
# ─────────────────────────────────────────────────────────

_CUBE_MAX8GB = replace(
    _CUBE_BASE,
    d_model=1024,
    n_levels=8,
    log2_hashmap_size=18,       # 2^18 = 262K entries per level
    d_feature=8,                # 2× capacity per entry (was 4)
    modulation_rank=16,
    n_retrieval_steps=3,
    K_per_step=2,
    n_causal_segments=2,        # 50/50 split: 1 CubeLM call (was 4 → 3 calls)
    use_memory_types=False,     # types dead at this scale (ent=1.099 for 10K steps)
)

MODEL_HPARAMS_MAX8GB = dict(
    vocab_size=32000,
    d_model=1024,
    n_heads=16,
    n_early=6,
    n_late=6,
    dropout=0.1,
)

TRAIN_HPARAMS_MAX8GB = dict(
    seq_len=512,                # 2× longer context (was 256) — memory needs this
    batch_size=4,               # halved to fit seq_len=512 in VRAM
    gradient_accumulation=8,    # effective batch still = 32
    lr=1.5e-4,
    weight_decay=0.1,
    total_steps=50_000,         # ~819M tokens (2.96 tok/param)
    warmup_steps=2_000,
    eval_every=1_000,
    save_every=3_000,           # checkpoint every 3K steps
    clip_grad_norm=1.0,
    seed=42,
)

# Vanilla max8gb: extra layers (8+8=16) to match CubeLM param count
VANILLA_HPARAMS_MAX8GB = dict(
    vocab_size=32000,
    d_model=1024,
    n_heads=16,
    n_early=8,
    n_late=8,
    dropout=0.1,
)

# ─────────────────────────────────────────────────────────
# MAX8GB CubeLM v3 — chunked retrieval (no modulation)
# ─────────────────────────────────────────────────────────

_CUBE_V3_MAX8GB = CubeLMv3Config(
    d_model=1024,
    n_levels=8,
    base_resolution=4,
    max_resolution=128,
    log2_hashmap_size=18,
    d_feature=8,
    chunk_size=64,
    n_lookups=1,
)

# v3 uses the same transformer as v2 CubeLM variants (6+6 layers)
MODEL_HPARAMS_V3_MAX8GB = dict(
    vocab_size=32000,
    d_model=1024,
    n_heads=16,
    n_early=6,
    n_late=6,
    dropout=0.1,
)

# Vanilla param-matched to v3: 7+6=13 layers ≈ 233.5M (vs v3's 238.3M, Δ=4.8M)
VANILLA_V3_HPARAMS_MAX8GB = dict(
    vocab_size=32000,
    d_model=1024,
    n_heads=16,
    n_early=7,
    n_late=6,
    dropout=0.1,
)

# ─────────────────────────────────────────────────────────
# Scale registry
# ─────────────────────────────────────────────────────────

SCALES = {
    'small': {
        'cube_base': _CUBE_BASE,
        'model_hparams': MODEL_HPARAMS,
        'vanilla_hparams': VANILLA_HPARAMS,
        'train_hparams': TRAIN_HPARAMS,
    },
    'medium': {
        'cube_base': _CUBE_MEDIUM,
        'model_hparams': MODEL_HPARAMS_MEDIUM,
        'vanilla_hparams': VANILLA_HPARAMS_MEDIUM,
        'train_hparams': TRAIN_HPARAMS_MEDIUM,
    },
    'large': {
        'cube_base': _CUBE_LARGE,
        'model_hparams': MODEL_HPARAMS_LARGE,
        'vanilla_hparams': VANILLA_HPARAMS_LARGE,
        'train_hparams': TRAIN_HPARAMS_LARGE,
    },
    'max8gb': {
        'cube_base': _CUBE_MAX8GB,
        'model_hparams': MODEL_HPARAMS_MAX8GB,
        'vanilla_hparams': VANILLA_HPARAMS_MAX8GB,
        'train_hparams': TRAIN_HPARAMS_MAX8GB,
        'cube_v3': _CUBE_V3_MAX8GB,
        'v3_hparams': MODEL_HPARAMS_V3_MAX8GB,
        'vanilla_v3_hparams': VANILLA_V3_HPARAMS_MAX8GB,
    },
}

_VALID_SCALES = frozenset(SCALES)


def _validate_scale(scale: str) -> None:
    if scale not in _VALID_SCALES:
        raise ValueError(
            f"Unknown scale {scale!r}. Choose from: {sorted(_VALID_SCALES)}"
        )


def get_scale_configs(scale: str = 'small'):
    """Return (cube_base, model_hparams, vanilla_hparams, train_hparams) for a scale."""
    _validate_scale(scale)
    s = SCALES[scale]
    return s['cube_base'], s['model_hparams'], s['vanilla_hparams'], s['train_hparams']


# ── 6 Ablation Variants ──

def get_ablation_configs(scale: str = 'small'):
    """Return dict of variant_name -> config (CubeLMv2Config, CubeLMv3Config, or None).

    Uses the appropriate cube base config for the given scale.
    v3 is only available at scales that define a 'cube_v3' key.
    """
    _validate_scale(scale)
    cube_base = SCALES[scale]['cube_base']

    configs = {
        # Vanilla: pure transformer, NO cube, extra layers to match params
        'vanilla': None,

        # A: CubeLM v1 behavior — single-shot, no topo, no types
        'baseline': cube_base,

        # B: +Iterative retrieval only
        'iterative': replace(
            cube_base,
            use_iterative_retrieval=True,
            n_retrieval_steps=3,
            K_per_step=2,
        ),

        # C: +Topological loss only
        'topo': replace(
            cube_base,
            use_topological_loss=True,
        ),

        # D: +Memory types only
        'types': replace(
            cube_base,
            use_memory_types=True,
        ),

        # E: Full v2 (all features)
        'full': replace(
            cube_base,
            use_iterative_retrieval=True,
            n_retrieval_steps=3,
            K_per_step=2,
            use_topological_loss=True,
            use_memory_types=True,
        ),

        # F: Lean (iterative + topo, NO types) — best config for max8gb
        'lean': replace(
            cube_base,
            use_iterative_retrieval=True,
            n_retrieval_steps=3,
            K_per_step=2,
            use_topological_loss=True,
            use_memory_types=False,
        ),
    }

    # v3 only available where defined
    if 'cube_v3' in SCALES[scale]:
        configs['v3'] = SCALES[scale]['cube_v3']
        configs['vanilla_v3'] = None  # param-matched vanilla for v3 comparison

    return configs


def get_model_hparams(variant: str, scale: str = 'small') -> dict:
    """Return model hparams for a variant at a given scale.

    Vanilla gets extra layers to match the param count of CubeLM variants.
    v3 may have its own hparams at scales that define them.
    All other CubeLM variants share the same transformer config for their scale.
    """
    _validate_scale(scale)
    s = SCALES[scale]
    if variant == 'vanilla' or variant == 'vanilla_v3':
        key = 'vanilla_v3_hparams' if variant == 'vanilla_v3' else 'vanilla_hparams'
        return s.get(key, s['vanilla_hparams'])
    if variant == 'v3' and 'v3_hparams' in s:
        return s['v3_hparams']
    return s['model_hparams']
