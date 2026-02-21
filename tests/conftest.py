"""
Shared test fixtures and tiny configs for CubeLM v2 tests.

All configs are sized to run comfortably on an 8GB RTX 3060 Ti.
"""

import pytest
import torch

from cubelm.config import CubeLMv2Config


# ── Tiny config: ~4M params, fits in CPU easily ──
TINY_CONFIG = CubeLMv2Config(
    d_model=128,
    n_levels=4,
    base_resolution=4,
    max_resolution=32,
    log2_hashmap_size=12,  # 4K entries per level (tiny)
    d_feature=4,
    modulation_rank=8,
    use_per_cell_modulation=True,
    use_film=True,
    subcube_size=3,
    token_mode='pooled',
    # Iterative retrieval
    use_iterative_retrieval=True,
    n_retrieval_steps=3,
    K_per_step=2,
    use_dynamic_k=True,
    K_min=1,
    # Topological loss
    use_topological_loss=True,
    topo_loss_weight=0.01,
    topo_warmup_steps=0,  # no warmup for tests
    topo_rampup_steps=1,
    # Memory types
    use_memory_types=True,
    n_memory_types=3,
    memory_type_mode='lightweight',
    type_diversity_weight=0.005,
    type_specialization_weight=0.005,
)

# ── Config with features disabled (for ablation / v1 comparison) ──
TINY_CONFIG_VANILLA = CubeLMv2Config(
    d_model=128,
    n_levels=4,
    base_resolution=4,
    max_resolution=32,
    log2_hashmap_size=12,
    d_feature=4,
    modulation_rank=8,
    use_per_cell_modulation=True,
    use_film=True,
    subcube_size=3,
    token_mode='pooled',
    use_iterative_retrieval=False,
    n_retrieval_steps=1,
    K_per_step=6,
    use_dynamic_k=True,
    K_min=1,
    use_topological_loss=False,
    use_memory_types=False,
)

BATCH_SIZE = 4


@pytest.fixture
def tiny_config():
    return TINY_CONFIG


@pytest.fixture
def vanilla_config():
    return TINY_CONFIG_VANILLA


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


@pytest.fixture
def pooled(tiny_config, device):
    """Random pooled input: (B, d_model)."""
    torch.manual_seed(42)
    return torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
