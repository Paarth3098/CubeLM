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
        # Learned gate: controls how much grid output mixes into the
        # transformer stream.  sigmoid(gate_bias) = mixing ratio.
        # Init gate_bias=0.0 → sigmoid(0)=0.5 → grid has a 50% voice
        # from step 0.  The model can push it toward 0 (ignore grid)
        # or toward 1 (rely on grid).  Gradient flows strongly through
        # the gate to tell the grid WHAT to store.
        self.gate_proj = nn.Linear(config.d_model, config.d_model)
        self._init_weights()

    def _init_weights(self):
        """Init so grid has a meaningful voice from step 0."""
        nn.init.normal_(self.project.weight, std=0.02)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.zeros_(self.gate_proj.bias)  # sigmoid(0) = 0.5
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
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]], float]:
        """Apply chunked retrieval.

        Args:
            x: (B, S, d_model) from early transformer layers.

        Returns:
            out:          (B, S, d_model) — augmented token representations.
            coords:       list of detached (B, n_lookups, 3) for logging.
            live_coords:  list of live (B, n_lookups, 3) for diversity loss.
            mean_gate:    average gate value across chunks (0–1).
        """
        B, S, D = x.shape
        N = self.N
        n_chunks = S // N

        if n_chunks < 2:
            return x, None, None, 0.5

        out = x.clone()
        all_coords: List[torch.Tensor] = []
        live_coords: List[torch.Tensor] = []
        gate_vals: List[float] = []

        for i in range(n_chunks - 1):
            # 1. Pool chunk i
            chunk_repr = x[:, i * N : (i + 1) * N, :].mean(dim=1)  # (B, D)

            # 2. Predict coordinates
            raw = self.coord_net(chunk_repr)  # (B, n_lookups * 3)
            coords = torch.sigmoid(raw).reshape(B, self.n_lookups, 3)

            # 3. Look up grid
            feat, _ = self.grid(coords)  # (B, n_lookups, feat_dim)

            # 4. Average lookups → project to d_model
            feat = feat.mean(dim=1)  # (B, feat_dim)
            grid_feat = self.project(feat)  # (B, d_model)

            # 5. Additive gating: grid adds on top, never attenuates transformer.
            #    Transformer signal always flows at full strength.
            #    gate → 0 means "grid adds nothing" (harmless).
            #    No negative feedback loop — transformer has no incentive
            #    to kill gate since its own signal isn't competing.
            gate = torch.sigmoid(self.gate_proj(chunk_repr))    # (B, D)
            out[:, (i + 1) * N : (i + 2) * N, :] += (
                gate.unsqueeze(1) * grid_feat.unsqueeze(1)
            )

            all_coords.append(coords.detach())
            live_coords.append(coords)  # keep graph for diversity loss
            gate_vals.append(gate.mean().item())

        mean_gate = sum(gate_vals) / len(gate_vals) if gate_vals else 0.5
        return out, all_coords, live_coords, mean_gate
