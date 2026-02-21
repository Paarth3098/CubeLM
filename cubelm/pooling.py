"""
Pooling and Injection
=====================
CubeLMPooling:  compresses 27 conditioned features per sub-cube into 1 token.
CubeLMInjector: masks out invalid sub-cube positions based on dynamic K.
"""

from typing import Tuple

import torch
import torch.nn as nn


class CubeLMPooling(nn.Module):
    """Compresses 27 conditioned features per sub-cube into 1 token via attention pooling."""

    def __init__(self, d_input: int, d_model: int, n_points: int = 27):
        super().__init__()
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
            tokens:   (B, K_max, d_model) or (B, K_max*27, d_model)
            k_values: (B,)

        Returns:
            masked_tokens: same shape, invalid positions zeroed
            mask:          (B, N_tokens) boolean
        """
        B, N, _ = tokens.shape
        mask = torch.arange(N, device=k_values.device).unsqueeze(0) < k_values.unsqueeze(1)
        tokens = tokens * mask.unsqueeze(-1).float()
        return tokens, mask
