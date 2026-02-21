"""
Sub-Cube Extractor
==================
Samples a 3x3x3 neighborhood around each predicted center from the hash grid.
"""

import torch
import torch.nn as nn

from .config import CubeLMv2Config
from .hash_grid import MultiResHashGrid
from .conditioner import QueryConditioner


class SubCubeExtractor(nn.Module):
    """Samples a 3x3x3 neighborhood around each predicted center from the hash grid."""

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        half = config.subcube_size // 2
        spacing = config.subcube_spacing
        if spacing <= 0.0:
            spacing = 1.0 / max(config.max_resolution - 1, 1)
        self.spacing = spacing

        # Pre-compute offsets for the sub-cube grid
        offsets = []
        for dx in range(-half, half + 1):
            for dy in range(-half, half + 1):
                for dz in range(-half, half + 1):
                    offsets.append([dx * spacing, dy * spacing, dz * spacing])
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))
        self.n_points = len(offsets)  # 27 for 3x3x3

    def forward(
        self,
        grid: MultiResHashGrid,
        centers: torch.Tensor,
        query: torch.Tensor,
        conditioner: QueryConditioner,
    ) -> torch.Tensor:
        """Extract and condition sub-cube features.

        Args:
            grid:        MultiResHashGrid module
            centers:     (B, K, 3) sub-cube centers in [0, 1]
            query:       (B, d_model) for conditioning
            conditioner: QueryConditioner module

        Returns:
            conditioned_features: (B, K, 27, D_feat) query-conditioned features
        """
        B, K, _ = centers.shape

        # Expand centers + offsets -> (B, K, 27, 3)
        pts = centers.unsqueeze(2) + self.offsets.view(1, 1, self.n_points, 3)
        pts = pts.clamp(0.0, 1.0)

        # Flatten to (B, K*27, 3) for grid query
        flat_pts = pts.reshape(B, K * self.n_points, 3)
        features, mod_features = grid(flat_pts)  # (B, K*27, D_feat), (B, K*27, D_mod)

        # Apply query conditioning
        features = conditioner(features, mod_features, query)  # (B, K*27, D_feat)

        # Reshape back to (B, K, 27, D_feat)
        D_feat = features.shape[-1]
        return features.reshape(B, K, self.n_points, D_feat)
