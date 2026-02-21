"""
Iterative Controller with GRU Context Update
=============================================
Multi-step coordinate prediction that mimics associative memory chaining:
  "calculus" -> retrieves "derivatives" -> triggers "chain rule"

Each retrieval step:
  1. Predict K_per_step centers from current context
  2. Extract + condition features via a caller-supplied extract_fn
  3. Pool retrieved features into a summary
  4. Update context via GRU(old_context, summary)

The GRU learns WHAT to keep vs discard from old context when merging
with newly retrieved information. Weight-shared coord_net across steps
means different outputs come from different contexts, not different weights.

The controller owns the retrieval loop. Callers inject their extraction
strategy (plain grid or typed memory) via the extract_fn callback,
keeping a single loop with zero duplication.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import CubeLMv2Config


# Type alias for the extraction callback.
# Signature: (centers: (B,K,3), context: (B,d_model)) -> (tokens: (B,K,d_model), extras: dict)
#   extras can carry anything the caller needs back (type_weights, per_type_features, etc.)
ExtractFn = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Dict[str, Any]]]


@dataclass
class IterativeResult:
    """Structured output from the iterative retrieval loop."""
    all_tokens: torch.Tensor           # (B, K_total, d_model)
    all_centers: torch.Tensor          # (B, K_total, 3)
    k_values: torch.Tensor             # (B,)
    final_context: torch.Tensor        # (B, d_model)
    step_extras: List[Dict[str, Any]] = field(default_factory=list)


class IterativeController(nn.Module):
    """Multi-step coordinate prediction with GRU-based context update.

    Replaces the single-shot CubeLMController from v1.
    Produces K_per_step centers at each of n_retrieval_steps steps,
    yielding K_total = K_per_step * n_retrieval_steps total tokens.

    The retrieval loop lives here. Callers supply an ``extract_fn``
    that maps (centers, context) -> (tokens, extras_dict) so the
    same loop supports plain grids, typed memory, or any future variant.
    """

    def __init__(self, config: CubeLMv2Config):
        super().__init__()
        self.n_steps = config.n_retrieval_steps
        self.K_per_step = config.K_per_step
        self.K_min = config.K_min
        self.K_max = config.K_max
        self.use_dynamic_k = config.use_dynamic_k
        self.d_model = config.d_model

        hidden = config.d_model * 2

        # Shared coord_net across all steps (same network, different context input)
        self.coord_net = nn.Sequential(
            nn.Linear(config.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, config.K_per_step * 3),
        )

        # GRU cell: merges old context with retrieved summary
        # GRU over LSTM: fewer params, sufficient for 2-4 steps
        self.context_gru = nn.GRUCell(config.d_model, config.d_model)

        # Dynamic K predictor: predicts total K across all steps
        # Applied to FINAL context (after all retrieval steps) so it
        # has full information about what was retrieved
        if config.use_dynamic_k:
            self.k_predictor = nn.Sequential(
                nn.Linear(config.d_model, hidden // 2),
                nn.SiLU(),
                nn.Linear(hidden // 2, 1),
            )

    def predict_centers(self, context: torch.Tensor) -> torch.Tensor:
        """Predict K_per_step 3D centers from context.

        Args:
            context: (B, d_model)

        Returns:
            centers: (B, K_per_step, 3) in [0.05, 0.95]
        """
        B = context.shape[0]
        raw = self.coord_net(context).view(B, self.K_per_step, 3)
        # Sigmoid with margin to keep sub-cubes in-bounds
        return torch.sigmoid(raw) * 0.9 + 0.05

    def predict_k(self, context: torch.Tensor) -> torch.Tensor:
        """Predict dynamic K from final context.

        Args:
            context: (B, d_model)

        Returns:
            k_values: (B,) integer K per sample
        """
        B = context.shape[0]
        if self.use_dynamic_k:
            k_logits = self.k_predictor(context).squeeze(-1)
            k_cont = torch.sigmoid(k_logits) * (self.K_max - self.K_min) + self.K_min
            return torch.clamp(torch.round(k_cont).long(), self.K_min, self.K_max)
        else:
            return torch.full((B,), self.K_max, dtype=torch.long, device=context.device)

    def forward(
        self,
        pooled: torch.Tensor,
        extract_fn: ExtractFn,
    ) -> IterativeResult:
        """Run the iterative retrieval loop.

        Args:
            pooled:     (B, d_model) from early transformer blocks.
            extract_fn: Callable (centers, context) -> (tokens, extras_dict).
                        ``tokens`` must be (B, K_per_step, d_model).
                        ``extras_dict`` can carry anything (type_weights, etc.)
                        and will be collected in ``step_extras``.

        Returns:
            IterativeResult with concatenated tokens, centers, k_values,
            final context, and per-step extras.
        """
        context = pooled  # (B, d_model)
        all_centers: List[torch.Tensor] = []
        all_tokens: List[torch.Tensor] = []
        step_extras: List[Dict[str, Any]] = []

        for step in range(self.n_steps):
            # 1. Predict centers from current context
            centers = self.predict_centers(context)  # (B, K_per_step, 3)

            # 2. Extract + condition + pool via caller-supplied function
            tokens, extras = extract_fn(centers, context)
            # tokens: (B, K_per_step, d_model)

            all_centers.append(centers)
            all_tokens.append(tokens)
            step_extras.append(extras)

            # 3. Update context with what we just retrieved
            summary = tokens.mean(dim=1)  # (B, d_model)
            context = self.context_gru(summary, context)  # (B, d_model)

        # Concatenate across all steps
        all_tokens_cat = torch.cat(all_tokens, dim=1)    # (B, K_total, d_model)
        all_centers_cat = torch.cat(all_centers, dim=1)   # (B, K_total, 3)

        # Predict dynamic K from final (fully-informed) context
        k_values = self.predict_k(context)  # (B,)

        return IterativeResult(
            all_tokens=all_tokens_cat,
            all_centers=all_centers_cat,
            k_values=k_values,
            final_context=context,
            step_extras=step_extras,
        )
