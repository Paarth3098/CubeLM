"""
CubeLM v3: Chunked Hash Grid Retrieval
======================================
Every N tokens, pool the chunk, look up the hash grid once,
and add the retrieved features directly to the next N tokens.

No special tokens, no conditioning, no iterative refinement.
The grid's job is storage. The transformer's job is processing.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .hash_grid import MultiResHashGrid


@dataclass
class CubeLMv3Config:
    """Configuration for CubeLM v3 chunked retrieval.

    Fields match the subset of CubeLMv2Config that MultiResHashGrid
    reads, so the grid can be initialized via duck typing.
    """

    d_model: int = 1024
    n_levels: int = 8
    base_resolution: int = 4
    max_resolution: int = 128
    log2_hashmap_size: int = 18
    d_feature: int = 8
    chunk_size: int = 64
    n_lookups: int = 1

    # Grid compat — v3 never uses per-cell modulation.
    use_per_cell_modulation: bool = False
    modulation_rank: int = 0


class CubeLMv3Module(nn.Module):
    """Chunked hash grid retrieval.

    For each chunk i (0 … S/N - 2):
      1. Pool chunk i into a single vector.
      2. Predict n_lookups × 3D coordinates.
      3. Look up the hash grid at those coordinates.
      4. Average across lookups, project to d_model.
      5. Add the result to every token in chunk i+1.

    Gradient path to the grid: loss → late layers → bias → project → grid.
    That's 3 hops.  v2 had 10+.
    """

    def __init__(self, config: CubeLMv3Config):
        super().__init__()
        self.config = config
        self.N = config.chunk_size
        self.n_lookups = config.n_lookups

        self.grid = MultiResHashGrid(config)  # duck-typed config
        self.coord_net = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.SiLU(),
            nn.Linear(config.d_model // 2, 3 * config.n_lookups),
        )
        self.project = nn.Linear(
            self.grid.total_feature_dim, config.d_model, bias=False,
        )
        self._init_weights()

    def _init_weights(self):
        """Small init so v3 starts near identity (bias ≈ 0)."""
        nn.init.normal_(self.project.weight, std=0.001)
        for m in self.coord_net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def grid_params(self):
        """Hash table parameters (for separate LR / no weight decay)."""
        return self.grid.parameters()

    def non_grid_params(self):
        """Coord net + projection parameters."""
        grid_ids = {id(p) for p in self.grid.parameters()}
        return (p for p in self.parameters() if id(p) not in grid_ids)

    def forward(
        self, x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Apply chunked retrieval.

        Args:
            x: (B, S, d_model) from early transformer layers.

        Returns:
            out:    (B, S, d_model) — augmented token representations.
            coords: list of (B, n_lookups, 3) per chunk, or None.
        """
        B, S, D = x.shape
        N = self.N
        n_chunks = S // N

        if n_chunks < 2:
            return x, None

        out = x.clone()
        all_coords: List[torch.Tensor] = []

        for i in range(n_chunks - 1):
            # 1. Pool chunk i
            chunk_repr = x[:, i * N : (i + 1) * N, :].mean(dim=1)  # (B, D)

            # 2. Predict coordinates
            raw = self.coord_net(chunk_repr)  # (B, n_lookups * 3)
            coords = torch.sigmoid(raw).reshape(B, self.n_lookups, 3)

            # 3. Look up grid
            feat, _ = self.grid(coords)  # (B, n_lookups, feat_dim)

            # 4. Average lookups → project
            feat = feat.mean(dim=1)  # (B, feat_dim)
            bias = self.project(feat)  # (B, d_model)

            # 5. Augment next chunk
            out[:, (i + 1) * N : (i + 2) * N, :] += bias.unsqueeze(1)

            all_coords.append(coords.detach())

        return out, all_coords
