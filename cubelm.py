"""
CubeLM: Multi-Resolution Hash Cube Memory with Query-Conditional Cells
======================================================================

BACKWARD COMPATIBILITY SHIM
----------------------------
This file preserves the v1 API. All classes have been moved to the
cubelm/ package. Import from here if you need the original v1 interface:

    from cubelm import CubeLMConfig, CubeLMModule

For v2 with iterative retrieval, topological loss, and memory types:

    from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult
"""

# ── v1 API (preserved for backward compat with spherelm_training.py) ──
# These are the original classes, now living in the cubelm/ package submodules.
# CubeLMConfig is kept here directly since v2 uses CubeLMv2Config with different fields.

from dataclasses import dataclass


@dataclass
class CubeLMConfig:
    """Configuration for the multi-resolution hash cube memory (v1)."""

    # Multi-resolution hash grid
    n_levels: int = 8
    base_resolution: int = 4
    max_resolution: int = 128
    log2_hashmap_size: int = 18
    d_feature: int = 4

    # Query conditioning
    d_model: int = 1024
    use_per_cell_modulation: bool = True
    modulation_rank: int = 16
    use_film: bool = True

    # Sub-cube extraction
    subcube_size: int = 3
    subcube_spacing: float = 0.0

    # Dynamic K
    K_max: int = 8
    K_min: int = 1
    use_dynamic_k: bool = True

    # Pooling
    token_mode: str = 'pooled'


# Re-export shared components from the package
from cubelm.hash_grid import HashLevel, MultiResHashGrid, HASH_PRIMES
from cubelm.conditioner import QueryConditioner
from cubelm.extractor import SubCubeExtractor
from cubelm.pooling import CubeLMPooling, CubeLMInjector

# v1-specific classes that aren't in the package (replaced by IterativeController)
from typing import Tuple, Optional
import torch
import torch.nn as nn


class CubeLMController(nn.Module):
    """Predicts sub-cube center coordinates and dynamic K from pooled input. (v1, single-shot)"""

    def __init__(self, config: CubeLMConfig):
        super().__init__()
        self.K_max = config.K_max
        self.K_min = config.K_min
        self.use_dynamic_k = config.use_dynamic_k
        hidden = config.d_model * 2

        self.coord_net = nn.Sequential(
            nn.Linear(config.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, config.K_max * 3),
        )

        if config.use_dynamic_k:
            self.k_predictor = nn.Sequential(
                nn.Linear(config.d_model, hidden // 2),
                nn.SiLU(),
                nn.Linear(hidden // 2, 1),
            )

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = pooled.shape[0]
        raw = self.coord_net(pooled).view(B, self.K_max, 3)
        centers = torch.sigmoid(raw) * 0.9 + 0.05

        if self.use_dynamic_k:
            k_logits = self.k_predictor(pooled).squeeze(-1)
            k_cont = torch.sigmoid(k_logits) * (self.K_max - self.K_min) + self.K_min
            k_values = torch.clamp(torch.round(k_cont).long(), self.K_min, self.K_max)
        else:
            k_values = torch.full((B,), self.K_max, dtype=torch.long, device=pooled.device)

        return centers, k_values


class CubeLMModule(nn.Module):
    """Complete v1 cube memory pipeline: controller -> extract -> condition -> pool -> inject.

    For v2 with iterative retrieval, use CubeLMv2Module from the cubelm package.
    """

    def __init__(self, config: CubeLMConfig):
        super().__init__()
        self.config = config
        self.grid = MultiResHashGrid(config)
        self.conditioner = QueryConditioner(
            config,
            total_feature_dim=self.grid.total_feature_dim,
            total_mod_dim=self.grid.total_mod_dim,
        )
        self.controller = CubeLMController(config)
        self.extractor = SubCubeExtractor(config)
        self.token_mode = config.token_mode
        if config.token_mode == 'pooled':
            self.pooling = CubeLMPooling(
                d_input=self.grid.total_feature_dim,
                d_model=config.d_model,
                n_points=self.extractor.n_points,
            )
        else:
            self.all_proj = nn.Linear(self.grid.total_feature_dim, config.d_model)
        self.injector = CubeLMInjector()

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centers, k_values = self.controller(pooled)
        patches = self.extractor(self.grid, centers, pooled, self.conditioner)

        if self.token_mode == 'pooled':
            tokens = self.pooling(patches)
            cube_tokens, mask = self.injector(tokens, k_values)
        else:
            B, K, N, D = patches.shape
            flat = patches.reshape(B, K * N, D)
            tokens = self.all_proj(flat)
            expanded_k = k_values * N
            cube_tokens, mask = self.injector(tokens, expanded_k)

        return cube_tokens, k_values, mask

    @property
    def prefix_token_count(self) -> int:
        if self.token_mode == 'pooled':
            return self.config.K_max
        return self.config.K_max * (self.config.subcube_size ** 3)

    def extra_repr(self) -> str:
        cfg = self.config
        hashmap_size = 2 ** cfg.log2_hashmap_size
        total_hash_params = cfg.n_levels * hashmap_size * cfg.d_feature
        if cfg.use_per_cell_modulation:
            total_hash_params += cfg.n_levels * hashmap_size * cfg.modulation_rank
        resolutions = ', '.join(str(r) for r in self.grid.resolutions)
        return (
            f'levels={cfg.n_levels}, resolutions=[{resolutions}], '
            f'hashmap=2^{cfg.log2_hashmap_size}, d_feat={cfg.d_feature}, '
            f'hash_params={total_hash_params / 1e6:.2f}M, '
            f'per_cell_mod={cfg.use_per_cell_modulation}(rank={cfg.modulation_rank}), '
            f'film={cfg.use_film}, K=[{cfg.K_min},{cfg.K_max}]'
        )


# ── v2 API (re-exported from package for convenience) ──
from cubelm.config import CubeLMv2Config
from cubelm.module import CubeLMv2Module, CubeResult
from cubelm.losses import TopologicalLoss, TypeSpecializationLoss
from cubelm.iterative_controller import IterativeController
from cubelm.memory_types import TypedMemoryGrid, LightweightTypedMemory
