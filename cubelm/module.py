"""
CubeLM v2 Module (Top-Level Orchestrator)
==========================================
Wires together: hash grid (or typed memory) + conditioner + iterative controller
+ extractor + pooling + injector into a single forward call.

The module builds an ``extract_fn`` closure that captures its grid, conditioner,
extractor, and pooling, then hands it to IterativeController.forward().
This keeps one retrieval loop (in the controller) with zero duplication.

Returns a CubeResult dataclass with all outputs needed by SphereLMModel
and the training loop (tokens, masks, centers for topo loss, type weights
for diversity loss, per-type features for specialization loss).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import CubeLMv2Config
from .hash_grid import MultiResHashGrid
from .conditioner import QueryConditioner
from .extractor import SubCubeExtractor
from .pooling import CubeLMPooling, CubeLMInjector
from .iterative_controller import IterativeController
from .memory_types import TypedMemoryGrid, LightweightTypedMemory


@dataclass
class CubeResult:
    """All outputs from a CubeLMv2Module forward pass."""
    tokens: torch.Tensor              # (B, K_max, d_model)
    k_values: torch.Tensor            # (B,)
    mask: torch.Tensor                # (B, K_max)
    all_centers: torch.Tensor         # (B, K_max, 3) for topological loss
    type_weights: Optional[torch.Tensor] = None       # (B, n_types) for diversity loss
    per_type_features: Optional[List[torch.Tensor]] = None  # for specialization loss


class CubeLMv2Module(nn.Module):
    """Complete CubeLM v2 pipeline.

    pooled (B, d_model)
      -> IterativeController.forward(pooled, extract_fn)
        -> at each step: predict centers -> extract_fn(centers, ctx) -> GRU update
      -> CubeLMInjector (dynamic K masking)
      -> CubeResult

    The module owns the *what* (grid, conditioner, pooling).
    The controller owns the *when* (loop, GRU, K prediction).
    They meet via ``extract_fn``.
    """

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        self.config = config

        # ── Memory grid ──
        if config.use_memory_types:
            if config.memory_type_mode == 'full':
                self.grid = TypedMemoryGrid(config)
            else:
                self.grid = LightweightTypedMemory(config)
            total_feature_dim = self.grid.total_feature_dim
            total_mod_dim = self.grid.total_mod_dim
        else:
            self.grid = MultiResHashGrid(config)
            total_feature_dim = self.grid.total_feature_dim
            total_mod_dim = self.grid.total_mod_dim

        # ── Query conditioner ──
        self.conditioner = QueryConditioner(config, total_feature_dim, total_mod_dim)

        # ── Extractor ──
        self.extractor = SubCubeExtractor(config)

        # ── Pooling ──
        self.token_mode = config.token_mode
        if config.token_mode == 'pooled':
            self.pooling = CubeLMPooling(
                d_input=total_feature_dim,
                d_model=config.d_model,
                n_points=self.extractor.n_points,
            )
        else:
            self.all_proj = nn.Linear(total_feature_dim, config.d_model)

        # ── Controller (iterative or single-shot) ──
        self.controller = IterativeController(config)

        # ── Injector ──
        self.injector = CubeLMInjector()

    # ------------------------------------------------------------------
    # Extraction helpers (captured by the extract_fn closure)
    # ------------------------------------------------------------------

    def _extract_patches(
        self,
        centers: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
        """Extract conditioned patches from typed or plain grid.

        Returns:
            patches:           (B, K, 27, D_feat)
            type_weights:      (B, n_types) or None
            per_type_features: list of tensors or None
        """
        B, K, _ = centers.shape

        if self.config.use_memory_types:
            pts = centers.unsqueeze(2) + self.extractor.offsets.view(1, 1, self.extractor.n_points, 3)
            pts = pts.clamp(0.0, 1.0)
            flat_pts = pts.reshape(B, K * self.extractor.n_points, 3)

            features, mod_features, type_weights, per_type_features = self.grid(flat_pts, query)
            features = self.conditioner(features, mod_features, query)

            D_feat = features.shape[-1]
            patches = features.reshape(B, K, self.extractor.n_points, D_feat)
            return patches, type_weights, per_type_features
        else:
            patches = self.extractor(self.grid, centers, query, self.conditioner)
            return patches, None, None

    def _pool_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Pool (B, K, 27, D_feat) patches into (B, K_out, d_model) tokens."""
        if self.token_mode == 'pooled':
            return self.pooling(patches)  # (B, K, d_model)
        else:
            B, K, N, D = patches.shape
            return self.all_proj(patches.reshape(B, K * N, D))  # (B, K*N, d_model)

    def _make_extract_fn(self):
        """Build the extract_fn closure that the controller loop will call.

        Returns a callable with signature:
            (centers: (B,K,3), context: (B,d)) -> (tokens: (B,K,d), extras: dict)
        """

        def extract_fn(
            centers: torch.Tensor,
            context: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            patches, type_weights, per_type_features = self._extract_patches(centers, context)
            tokens = self._pool_patches(patches)
            extras: Dict[str, Any] = {}
            if type_weights is not None:
                extras['type_weights'] = type_weights
            if per_type_features is not None:
                extras['per_type_features'] = per_type_features
            return tokens, extras

        return extract_fn

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, pooled: torch.Tensor) -> CubeResult:
        """
        Args:
            pooled: (B, d_model) from early transformer blocks

        Returns:
            CubeResult with all outputs for training and inference
        """
        extract_fn = self._make_extract_fn()

        if self.config.use_iterative_retrieval:
            result = self.controller(pooled, extract_fn)
        else:
            # Single-shot: run one step through the same extract_fn
            result = self._forward_single_shot(pooled, extract_fn)

        # Apply dynamic K masking
        cube_tokens, mask = self.injector(result.all_tokens, result.k_values)

        # Collect type info from step extras (use last step's values)
        last_type_weights = None
        last_per_type_features = None
        for extras in result.step_extras:
            if 'type_weights' in extras:
                last_type_weights = extras['type_weights']
            if 'per_type_features' in extras:
                last_per_type_features = extras['per_type_features']

        return CubeResult(
            tokens=cube_tokens,
            k_values=result.k_values,
            mask=mask,
            all_centers=result.all_centers,
            type_weights=last_type_weights,
            per_type_features=last_per_type_features,
        )

    def _forward_single_shot(self, pooled, extract_fn):
        """Single-shot retrieval (v1 behavior, for backward compat / ablation).

        Reuses the same extract_fn without the iterative loop.
        Returns an IterativeResult for uniform downstream handling.
        """
        from .iterative_controller import IterativeResult

        centers = self.controller.predict_centers(pooled)
        tokens, extras = extract_fn(centers, pooled)
        k_values = self.controller.predict_k(pooled)

        return IterativeResult(
            all_tokens=tokens,
            all_centers=centers,
            k_values=k_values,
            final_context=pooled,
            step_extras=[extras],
        )

    @property
    def prefix_token_count(self) -> int:
        """Number of prefix tokens this module adds (for position ID offsets)."""
        if self.token_mode == 'pooled':
            return self.config.K_max
        return self.config.K_max * (self.config.subcube_size ** 3)

    def grid_params(self):
        """Hash table parameters (for separate optimizer group with lower LR)."""
        if self.config.use_memory_types:
            if hasattr(self.grid, 'grids'):
                for grid in self.grid.grids:
                    yield from grid.parameters()
            elif hasattr(self.grid, 'shared_grid'):
                yield from self.grid.shared_grid.parameters()
        else:
            yield from self.grid.parameters()

    def controller_params(self):
        """Controller + router parameters (normal LR)."""
        yield from self.controller.coord_net.parameters()
        if self.controller.use_dynamic_k:
            yield from self.controller.k_predictor.parameters()
        yield from self.conditioner.parameters()
        if self.config.use_memory_types and hasattr(self.grid, 'router'):
            yield from self.grid.router.parameters()
        if self.config.use_memory_types and hasattr(self.grid, 'type_projections'):
            yield from self.grid.type_projections.parameters()

    def gru_params(self):
        """GRU context update parameters (slightly lower LR for stability)."""
        yield from self.controller.context_gru.parameters()

    def extra_repr(self) -> str:
        cfg = self.config
        parts = [
            f'iterative={cfg.use_iterative_retrieval}(steps={cfg.n_retrieval_steps}, K/step={cfg.K_per_step})',
            f'K=[{cfg.K_min},{cfg.K_max}]',
            f'typed_memory={cfg.use_memory_types}({cfg.memory_type_mode})',
            f'topo_loss={cfg.use_topological_loss}',
        ]
        return ', '.join(parts)
