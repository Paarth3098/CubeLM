"""
CubeLM: Multi-Resolution Hash Cube Memory with Query-Conditional Cells
======================================================================

Combines two techniques for an expressive external knowledge store
that is NOT just more transformer layers:

1. Multi-Resolution Hash Encoding (Instant-NGP style):
   - L resolution levels with spatial hashing for bounded memory
   - Trilinear interpolation for differentiable coordinate access
   - Coarse levels capture abstract knowledge, fine levels capture specifics
   - A conceptually huge grid stored in compact hash tables

2. Per-Cell Query Conditioning + FiLM Modulation:
   - Each hash entry stores a modulation vector alongside its feature
   - At retrieval time, the modulation vector gates the feature based on
     the input query — so the same cell returns different outputs for
     different inputs
   - A global FiLM layer (scale + shift from query) further conditions
     the concatenated multi-scale features
   - This is spatially-indexed conditional retrieval, not attention:
     WHICH cells are consulted is determined by coordinates (spatial),
     HOW they respond depends on the query (conditional)

Usage:
    from cubelm import CubeLMConfig, CubeLMModule

    config = CubeLMConfig(d_model=1024)
    cube = CubeLMModule(config).to(device)

    # pooled: (B, d_model) from early transformer blocks
    cube_tokens, cube_k_values, cube_mask = cube(pooled)
    # cube_tokens: (B, K_max, d_model) prefix tokens for late blocks
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Large primes for spatial hashing (from Instant-NGP / Müller et al. 2022)
HASH_PRIMES = (1, 2654435761, 805459861)


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class CubeLMConfig:
    """Configuration for the multi-resolution hash cube memory."""

    # Multi-resolution hash grid
    n_levels: int = 8                # Number of resolution levels
    base_resolution: int = 4         # Coarsest grid resolution
    max_resolution: int = 128        # Finest grid resolution
    log2_hashmap_size: int = 18      # Hash table size per level (2^18 = 262,144)
    d_feature: int = 4               # Feature dim per level (total = n_levels * d_feature)

    # Query conditioning
    d_model: int = 1024              # Model / query dimension
    use_per_cell_modulation: bool = True   # Per-entry gating (Option 4)
    modulation_rank: int = 16        # Dim of per-cell modulation vectors
    use_film: bool = True            # Global FiLM conditioning on top

    # Sub-cube extraction
    subcube_size: int = 3            # 3 → 3×3×3 = 27 sample points
    subcube_spacing: float = 0.0     # 0.0 = auto (1 / max_resolution)

    # Dynamic K
    K_max: int = 8                   # Max sub-cubes to retrieve
    K_min: int = 1                   # Min sub-cubes to retrieve
    use_dynamic_k: bool = True

    # Pooling
    token_mode: str = 'pooled'       # 'pooled' (K tokens) or 'all' (K*27 tokens)


# ============================================================================
# Multi-Resolution Hash Grid  (Option 1)
# ============================================================================


class HashLevel(nn.Module):
    """Single resolution level: hash table + trilinear interpolation."""

    def __init__(self, resolution: int, hashmap_size: int, d_feature: int, modulation_rank: int = 0):
        super().__init__()
        self.resolution = resolution
        self.hashmap_size = hashmap_size

        self.table = nn.Embedding(hashmap_size, d_feature)
        nn.init.uniform_(self.table.weight, -1e-4, 1e-4)

        self.has_mod = modulation_rank > 0
        if self.has_mod:
            self.mod_table = nn.Embedding(hashmap_size, modulation_rank)
            nn.init.uniform_(self.mod_table.weight, -1e-4, 1e-4)

    # noinspection PyMethodMayBeStatic
    def _hash(self, coords_int: torch.Tensor) -> torch.Tensor:
        """Spatial hash: (x*P1) XOR (y*P2) XOR (z*P3) mod T."""
        x, y, z = coords_int[..., 0], coords_int[..., 1], coords_int[..., 2]
        h = torch.bitwise_xor(
            x * HASH_PRIMES[0],
            torch.bitwise_xor(y * HASH_PRIMES[1], z * HASH_PRIMES[2]),
        )
        return h.abs() % self.hashmap_size

    def forward(self, coords: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Trilinear lookup at this resolution.

        Args:
            coords: (..., 3) in [0, 1]

        Returns:
            features:     (..., d_feature)
            mod_features: (..., modulation_rank) or None
        """
        R = self.resolution
        scaled = coords * (R - 1)

        floor_c = scaled.floor().long().clamp(0, R - 2)
        frac = scaled - floor_c.float()

        # 8 corner offsets for trilinear interpolation
        offsets = torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
             [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=torch.long, device=coords.device,
        )  # (8, 3)

        corners = floor_c.unsqueeze(-2) + offsets  # (..., 8, 3)
        corners = corners.clamp(0, R - 1)

        indices = self._hash(corners)  # (..., 8)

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
    """Stack of L resolution levels — the core spatial memory.

    Each level captures knowledge at a different spatial scale.
    Features from all levels are concatenated into a single vector.
    """

    def __init__(self, config: CubeLMConfig):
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


# ============================================================================
# Query Conditioning  (Option 4 + FiLM)
# ============================================================================


class QueryConditioner(nn.Module):
    """Makes hash-grid features input-dependent via two mechanisms:

    1. Per-cell gating  — each cell's modulation vector dot-products with the
       query to produce an element-wise gate on its own feature.
       (spatially-indexed conditional retrieval, not attention)

    2. FiLM modulation — a global scale+shift derived from the query is
       applied to the concatenated multi-scale features.
    """

    def __init__(self, config: CubeLMConfig, total_feature_dim: int, total_mod_dim: int):
        super().__init__()
        self.use_per_cell = config.use_per_cell_modulation and total_mod_dim > 0
        self.use_film = config.use_film

        if self.use_per_cell:
            # Project query down to mod_rank, then dot with per-cell vectors
            self.query_to_mod = nn.Linear(config.d_model, total_mod_dim)

        if self.use_film:
            # FiLM: query → (gamma, beta) for feature-wise affine transform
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
            # Project query to modulation space
            q_mod = self.query_to_mod(query)  # (B, D_mod)
            # Per-sample, per-point gating via dot product
            gate = torch.sigmoid(
                (mod_features * q_mod.unsqueeze(1)).sum(dim=-1, keepdim=True)
            )  # (B, N, 1)
            features = features * gate

        # --- FiLM modulation ---
        if self.use_film:
            film_params = self.film_net(query)  # (B, D_feat * 2)
            gamma, beta = film_params.chunk(2, dim=-1)  # each (B, D_feat)
            # Affine transform: gamma * features + beta
            features = (1 + gamma.unsqueeze(1)) * features + beta.unsqueeze(1)

        return features


# ============================================================================
# Controller, Extractor, Pooling, Injector
# ============================================================================


class CubeLMController(nn.Module):
    """Predicts sub-cube center coordinates and dynamic K from pooled input."""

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
        """
        Args:
            pooled: (B, d_model)

        Returns:
            centers:  (B, K_max, 3) in [0, 1]
            k_values: (B,) integer K per sample
        """
        B = pooled.shape[0]

        # Sigmoid → [0, 1], with slight margin to keep sub-cubes in-bounds
        raw = self.coord_net(pooled).view(B, self.K_max, 3)
        centers = torch.sigmoid(raw) * 0.9 + 0.05  # → [0.05, 0.95]

        if self.use_dynamic_k:
            k_logits = self.k_predictor(pooled).squeeze(-1)
            k_cont = torch.sigmoid(k_logits) * (self.K_max - self.K_min) + self.K_min
            k_values = torch.clamp(torch.round(k_cont).long(), self.K_min, self.K_max)
        else:
            k_values = torch.full((B,), self.K_max, dtype=torch.long, device=pooled.device)

        return centers, k_values


class SubCubeExtractor(nn.Module):
    """Samples a 3×3×3 neighborhood around each predicted center from the hash grid."""

    def __init__(self, config: CubeLMConfig):
        super().__init__()
        half = config.subcube_size // 2
        # Spacing in [0,1] coordinates — default: one cell at finest resolution
        spacing = config.subcube_spacing
        if spacing <= 0.0:
            spacing = 1.0 / max(config.max_resolution - 1, 1)
        self.spacing = spacing

        # Pre-compute offsets
        offsets = []
        for dx in range(-half, half + 1):
            for dy in range(-half, half + 1):
                for dz in range(-half, half + 1):
                    offsets.append([dx * spacing, dy * spacing, dz * spacing])
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))
        self.n_points = len(offsets)  # 27 for 3×3×3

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

        # Expand centers + offsets → (B, K, 27, 3)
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


class CubeLMPooling(nn.Module):
    """Compresses 27 conditioned features per sub-cube into 1 token."""

    def __init__(self, d_input: int, d_model: int, n_points: int = 27):
        super().__init__()
        # Learned query for attention pooling
        self.query = nn.Parameter(torch.randn(1, 1, d_input) * 0.02)
        self.key_proj = nn.Linear(d_input, d_input)
        self.value_proj = nn.Linear(d_input, d_input)
        self.out_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.scale = d_input ** 0.5

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Args:
            patches: (B, K, 27, D_feat)

        Returns:
            tokens: (B, K, d_model)
        """
        B, K, N, D = patches.shape
        flat = patches.reshape(B * K, N, D)

        q = self.query.expand(B * K, 1, D)
        k = self.key_proj(flat)
        v = self.value_proj(flat)

        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.scale, dim=-1)
        pooled = torch.matmul(attn, v).squeeze(1)  # (B*K, D)

        return self.out_proj(pooled).reshape(B, K, -1)


class CubeLMInjector(nn.Module):
    """Masks out invalid sub-cube positions based on dynamic K."""

    def forward(self, tokens: torch.Tensor, k_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens:   (B, K_max, d_model) or (B, K_max*27, d_model) for 'all' mode
            k_values: (B,)

        Returns:
            masked_tokens: same shape, invalid positions zeroed
            mask:          (B, N_tokens) boolean
        """
        B, N, _ = tokens.shape
        mask = torch.arange(N, device=k_values.device).unsqueeze(0) < k_values.unsqueeze(1)
        tokens = tokens * mask.unsqueeze(-1).float()
        return tokens, mask


# ============================================================================
# Top-Level Module
# ============================================================================


class CubeLMModule(nn.Module):
    """Complete cube memory pipeline: controller → extract → condition → pool → inject.

    Drop-in replacement for the flat CubeMemory in SphereLMModel.

    Forward signature:
        pooled (B, d_model) → cube_tokens (B, K_max, d_model), k_values (B,), mask (B, K_max)
    """

    def __init__(self, config: CubeLMConfig):
        super().__init__()
        self.config = config

        # Core: multi-resolution hash grid
        self.grid = MultiResHashGrid(config)

        # Query conditioning
        self.conditioner = QueryConditioner(
            config,
            total_feature_dim=self.grid.total_feature_dim,
            total_mod_dim=self.grid.total_mod_dim,
        )

        # Controller: predicts where to look + how many
        self.controller = CubeLMController(config)

        # Extractor: samples 3×3×3 neighborhoods
        self.extractor = SubCubeExtractor(config)

        # Pooling: 27 features → 1 token (or keep all)
        self.token_mode = config.token_mode
        if config.token_mode == 'pooled':
            self.pooling = CubeLMPooling(
                d_input=self.grid.total_feature_dim,
                d_model=config.d_model,
                n_points=self.extractor.n_points,
            )
        else:
            self.all_proj = nn.Linear(self.grid.total_feature_dim, config.d_model)

        # Injector: dynamic K masking
        self.injector = CubeLMInjector()

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pooled: (B, d_model) from early transformer blocks

        Returns:
            cube_tokens: (B, N_tokens, d_model)  where N_tokens = K_max or K_max*27
            k_values:    (B,) predicted K per sample
            mask:        (B, N_tokens) boolean validity mask
        """
        # 1. Predict sub-cube centers and K
        centers, k_values = self.controller(pooled)  # (B, K_max, 3), (B,)

        # 2. Extract + condition 3×3×3 sub-cubes from hash grid
        patches = self.extractor(self.grid, centers, pooled, self.conditioner)
        # patches: (B, K_max, 27, D_feat)

        # 3. Pool or flatten
        if self.token_mode == 'pooled':
            tokens = self.pooling(patches)  # (B, K_max, d_model)
            cube_tokens, mask = self.injector(tokens, k_values)
        else:
            B, K, N, D = patches.shape
            flat = patches.reshape(B, K * N, D)
            tokens = self.all_proj(flat)  # (B, K_max*27, d_model)
            expanded_k = k_values * N
            cube_tokens, mask = self.injector(tokens, expanded_k)

        return cube_tokens, k_values, mask

    @property
    def prefix_token_count(self) -> int:
        """Number of prefix tokens this module adds (for position ID offsets)."""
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
