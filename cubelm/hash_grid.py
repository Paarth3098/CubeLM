"""
Multi-Resolution Hash Grid (Instant-NGP style)
===============================================
L resolution levels with spatial hashing and trilinear interpolation.
Coarse levels capture abstract knowledge, fine levels capture specifics.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .config import CubeLMv2Config

# Large primes for spatial hashing (from Instant-NGP / Muller et al. 2022)
HASH_PRIMES = (1, 2654435761, 805459861)


class HashLevel(nn.Module):
    """Single resolution level: hash table + trilinear interpolation."""

    def __init__(self, resolution: int, hashmap_size: int, d_feature: int, modulation_rank: int = 0):
        super().__init__()
        self.resolution = resolution
        self.hashmap_size = hashmap_size

        self.table = nn.Embedding(hashmap_size, d_feature)
        nn.init.uniform_(self.table.weight, -1e-4, 1e-4)

        # Fixed corner offsets for trilinear interpolation (avoid creating tensor on device in forward)
        self.register_buffer(
            '_corner_offsets',
            torch.tensor(
                [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                 [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
                dtype=torch.long,
            ),
        )

        self.has_mod = modulation_rank > 0
        if self.has_mod:
            self.mod_table = nn.Embedding(hashmap_size, modulation_rank)
            nn.init.uniform_(self.mod_table.weight, -1e-4, 1e-4)

    def _hash(self, coords_int: torch.Tensor) -> torch.Tensor:
        """Spatial hash: (x*P1) XOR (y*P2) XOR (z*P3) mod T. Uses int64 to avoid overflow on CUDA."""
        # Ensure int64 so products (e.g. 127 * 2654435761) don't overflow
        x = coords_int[..., 0].to(torch.int64)
        y = coords_int[..., 1].to(torch.int64)
        z = coords_int[..., 2].to(torch.int64)
        h = torch.bitwise_xor(
            x * HASH_PRIMES[0],
            torch.bitwise_xor(y * HASH_PRIMES[1], z * HASH_PRIMES[2]),
        )
        # Non-negative modulo (handles negative from any platform quirk)
        return torch.remainder(h.abs(), self.hashmap_size)

    def forward(self, coords: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Trilinear lookup at this resolution.

        Args:
            coords: (..., 3) in [0, 1]

        Returns:
            features:     (..., d_feature)
            mod_features: (..., modulation_rank) or None
        """
        # Clamp to [0, 1] to avoid OOB from numerical drift / NaN / overflow in hash
        coords = coords.clamp(0.0, 1.0)
        coords = torch.nan_to_num(coords, nan=0.5, posinf=1.0, neginf=0.0)
        R = self.resolution
        scaled = coords * (R - 1)

        floor_c = scaled.floor().long().clamp(0, R - 2)
        frac = scaled - floor_c.float()

        corners = floor_c.unsqueeze(-2) + self._corner_offsets  # (..., 8, 3)
        corners = corners.clamp(0, R - 1)

        indices = self._hash(corners)  # (..., 8)
        # Clamp to valid embedding range (defensive for any hash/platform quirk)
        indices = indices.clamp(0, self.hashmap_size - 1).long()

        # Lookup
        orig_shape = indices.shape
        flat_idx = indices.reshape(-1)
        feat = self.table(flat_idx).reshape(*orig_shape, -1)  # (..., 8, d_feat)

        mod = None
        if self.has_mod:
            mod = self.mod_table(flat_idx).reshape(*orig_shape, -1)  # (..., 8, mod_rank)

        # Trilinear weights
        fx, fy, fz = frac[..., 0], frac[..., 1], frac[..., 2]
        w = torch.stack([
            (1 - fx) * (1 - fy) * (1 - fz),
            (1 - fx) * (1 - fy) * fz,
            (1 - fx) * fy * (1 - fz),
            (1 - fx) * fy * fz,
            fx * (1 - fy) * (1 - fz),
            fx * (1 - fy) * fz,
            fx * fy * (1 - fz),
            fx * fy * fz,
        ], dim=-1)  # (..., 8)

        features = (feat * w.unsqueeze(-1)).sum(-2)  # (..., d_feature)
        mod_features = (mod * w.unsqueeze(-1)).sum(-2) if mod is not None else None

        return features, mod_features


class MultiResHashGrid(nn.Module):
    """Stack of L resolution levels -- the core spatial memory.

    Each level captures knowledge at a different spatial scale.
    Features from all levels are concatenated into a single vector.
    """

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        hashmap_size = 2 ** config.log2_hashmap_size
        mod_rank = config.modulation_rank if config.use_per_cell_modulation else 0

        # Geometric spacing: res_l = base * growth^l
        if config.n_levels > 1:
            growth = (config.max_resolution / config.base_resolution) ** (1.0 / (config.n_levels - 1))
        else:
            growth = 1.0

        self.levels = nn.ModuleList()
        self.resolutions: List[int] = []
        for l in range(config.n_levels):
            res = max(2, int(math.floor(config.base_resolution * (growth ** l))))
            self.resolutions.append(res)
            self.levels.append(HashLevel(res, hashmap_size, config.d_feature, mod_rank))

        self.total_feature_dim = config.n_levels * config.d_feature
        self.total_mod_dim = config.n_levels * mod_rank if mod_rank > 0 else 0

    def forward(self, coords: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Query all levels and concatenate.

        Args:
            coords: (B, N, 3) in [0, 1]

        Returns:
            features: (B, N, n_levels * d_feature)
            mod_features: (B, N, n_levels * mod_rank) or None
        """
        feats, mods = [], []
        for level in self.levels:
            f, m = level(coords)
            feats.append(f)
            if m is not None:
                mods.append(m)

        features = torch.cat(feats, dim=-1)
        mod_features = torch.cat(mods, dim=-1) if mods else None
        return features, mod_features
