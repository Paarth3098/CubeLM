"""
Query Conditioning (Per-Cell Gating + FiLM)
===========================================
Makes hash-grid features input-dependent via two mechanisms:

1. Per-cell gating: each cell's modulation vector dot-products with the
   query to produce an element-wise gate on its own feature.

2. FiLM modulation: global scale+shift derived from the query applied
   to the concatenated multi-scale features.
"""

from typing import Optional

import torch
import torch.nn as nn

from .config import CubeLMv2Config


class QueryConditioner(nn.Module):
    """Spatially-indexed conditional retrieval (not attention).

    WHICH cells are consulted is determined by coordinates (spatial).
    HOW they respond depends on the query (conditional).
    """

    def __init__(self, config: CubeLMv2Config, total_feature_dim: int, total_mod_dim: int):
        super().__init__()
        self.use_per_cell = config.use_per_cell_modulation and total_mod_dim > 0
        self.use_film = config.use_film

        if self.use_per_cell:
            self.query_to_mod = nn.Linear(config.d_model, total_mod_dim)

        if self.use_film:
            self.film_net = nn.Sequential(
                nn.Linear(config.d_model, total_feature_dim * 2),
                nn.SiLU(),
                nn.Linear(total_feature_dim * 2, total_feature_dim * 2),
            )

    def forward(
        self,
        features: torch.Tensor,
        mod_features: Optional[torch.Tensor],
        query: torch.Tensor,
    ) -> torch.Tensor:
        """Condition features on the input query.

        Args:
            features:     (B, N, D_feat) concatenated multi-res features
            mod_features: (B, N, D_mod) per-cell modulation vectors, or None
            query:        (B, d_model) pooled input representation

        Returns:
            conditioned:  (B, N, D_feat)
        """
        # --- Per-cell gating ---
        if self.use_per_cell and mod_features is not None:
            q_mod = self.query_to_mod(query)  # (B, D_mod)
            gate = torch.sigmoid(
                (mod_features * q_mod.unsqueeze(1)).sum(dim=-1, keepdim=True)
            )  # (B, N, 1)
            features = features * gate

        # --- FiLM modulation ---
        if self.use_film:
            film_params = self.film_net(query)  # (B, D_feat * 2)
            gamma, beta = film_params.chunk(2, dim=-1)  # each (B, D_feat)
            features = (1 + gamma.unsqueeze(1)) * features + beta.unsqueeze(1)

        return features
