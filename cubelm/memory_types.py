"""
Typed Memory Grids
==================
Separate memory types (semantic, procedural, episodic) with learned routing.

Two modes:
  - 'full':        3 separate MultiResHashGrids, soft-routed via learned weights.
                   More expressive, ~3x hash table params.
  - 'lightweight': 1 shared grid + 3 small projection heads.
                   Near-zero param overhead, validates the concept first.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CubeLMv2Config
from .hash_grid import MultiResHashGrid


class TypedMemoryGrid(nn.Module):
    """Multi-type memory with learned routing (full mode).

    Three separate hash grids (semantic, procedural, episodic)
    combined via a learned soft router. Each grid has its own
    hash tables but shares the resolution structure.
    """

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        self.n_types = config.n_memory_types

        # Separate grids per type
        self.grids = nn.ModuleList([
            MultiResHashGrid(config) for _ in range(self.n_types)
        ])

        # Soft router: input -> type weights
        self.router = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.SiLU(),
            nn.Linear(config.d_model // 4, self.n_types),
        )

        # Expose dims from first grid (all grids have same structure)
        self.total_feature_dim = self.grids[0].total_feature_dim
        self.total_mod_dim = self.grids[0].total_mod_dim

    def forward(
        self,
        coords: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """Query all typed grids and combine via routing.

        Args:
            coords: (B, N, 3) in [0, 1]
            query:  (B, d_model) for routing decision

        Returns:
            features:          (B, N, D_feat) weighted combination
            mod_features:      (B, N, D_mod) weighted combination, or None
            type_weights:      (B, n_types) soft routing weights
            per_type_features: list of n_types tensors (B, N, D_feat) for specialization loss
        """
        # Route
        type_weights = F.softmax(self.router(query), dim=-1)  # (B, n_types)

        # Query each grid
        all_features = []
        all_mods = []
        for grid in self.grids:
            feat, mod = grid(coords)
            all_features.append(feat)
            all_mods.append(mod)

        # Weighted combination
        features = sum(
            w.unsqueeze(1).unsqueeze(2) * f
            for w, f in zip(type_weights.unbind(dim=-1), all_features)
        )

        mod_features = None
        if all_mods[0] is not None:
            mod_features = sum(
                w.unsqueeze(1).unsqueeze(2) * m
                for w, m in zip(type_weights.unbind(dim=-1), all_mods)
            )

        return features, mod_features, type_weights, all_features


class LightweightTypedMemory(nn.Module):
    """Shared grid + per-type projection heads (lightweight mode).

    Uses 1 shared MultiResHashGrid and 3 small linear projections.
    Adds only ~3K params per type instead of ~14M.
    Good for validating the concept before committing to full separate grids.
    """

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        self.n_types = config.n_memory_types

        # Single shared grid
        self.shared_grid = MultiResHashGrid(config)

        # Per-type projection heads
        feat_dim = self.shared_grid.total_feature_dim
        self.type_projections = nn.ModuleList([
            nn.Linear(feat_dim, feat_dim)
            for _ in range(self.n_types)
        ])

        # Soft router
        self.router = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.SiLU(),
            nn.Linear(config.d_model // 4, self.n_types),
        )

        self.total_feature_dim = feat_dim
        self.total_mod_dim = self.shared_grid.total_mod_dim

    def forward(
        self,
        coords: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """Query shared grid and apply per-type projections.

        Args:
            coords: (B, N, 3) in [0, 1]
            query:  (B, d_model)

        Returns:
            features:          (B, N, D_feat) weighted combination
            mod_features:      (B, N, D_mod) from shared grid (no per-type mod)
            type_weights:      (B, n_types) soft routing weights
            per_type_features: list of n_types tensors for specialization loss
        """
        # Query shared grid once
        base_feat, base_mod = self.shared_grid(coords)  # (B, N, D_feat)

        # Route
        type_weights = F.softmax(self.router(query), dim=-1)  # (B, n_types)

        # Apply per-type projections and combine
        per_type_features = [proj(base_feat) for proj in self.type_projections]

        features = sum(
            w.unsqueeze(1).unsqueeze(2) * f
            for w, f in zip(type_weights.unbind(dim=-1), per_type_features)
        )

        return features, base_mod, type_weights, per_type_features
