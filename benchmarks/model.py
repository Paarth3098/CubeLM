"""
Shared model definition for benchmarks.

TinySphereLM: a minimal transformer + CubeLM v2 module.
Small enough to train on an 8GB RTX 3060 Ti, big enough
to show whether the architecture features work.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as ckpt_fn

from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with MHA + FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=dropout,
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        normed = self.ln1(x)
        x = x + self.attn(normed, normed, normed, attn_mask=attn_mask, need_weights=False, is_causal=False)[0]
        x = x + self.ff(self.ln2(x))
        return x


class SequencePooling(nn.Module):
    """Learned attention pooling: compresses (B, S, d_model) → (B, d_model).

    A single learned query cross-attends over the full sequence to produce
    a content-aware summary vector. This replaces naive mean pooling which
    destroys positional structure and dilutes content signal.

    The query learns "what is this sequence about?" — optimized specifically
    for CubeLM's memory retrieval needs via the gradient path from late layers.
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ln = nn.LayerNorm(d_model)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.value_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = d_model ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, S, d_model) — output from early transformer layers

        Returns:
            pooled: (B, d_model) — content-aware sequence summary
        """
        B, S, D = x.shape
        x_normed = self.ln(x)

        q = self.query.expand(B, 1, D)           # (B, 1, D)
        k = self.key_proj(x_normed)               # (B, S, D)
        v = self.value_proj(x_normed)             # (B, S, D)

        # Scaled dot-product attention: query attends over all positions
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, 1, S)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        pooled = torch.matmul(attn, v).squeeze(1)  # (B, D)
        return self.out_proj(pooled)


class BenchmarkLM(nn.Module):
    """Minimal transformer + optional CubeLM v2 for benchmarking.

    Architecture (with cube):
      embed -> n_early layers -> pool -> CubeLM v2 -> prepend tokens
      -> n_late layers -> head

    Architecture (vanilla, cube_config=None):
      embed -> (n_early + n_late) layers -> head
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_early: int,
        n_late: int,
        cube_config: CubeLMv2Config = None,
        dropout: float = 0.0,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.has_cube = cube_config is not None
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(4096, d_model)  # max seq len
        self.early = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_early)]
        )
        self.late = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_late)]
        )
        self.cube = CubeLMv2Module(cube_config) if self.has_cube else None
        self.seq_pool = SequencePooling(d_model, dropout) if self.has_cube else None
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        self._init_weights()

    @staticmethod
    def _causal_mask(size: int, device: torch.device) -> torch.Tensor:
        """Standard causal mask: upper triangle = -inf."""
        return torch.triu(
            torch.full((size, size), float('-inf'), device=device),
            diagonal=1,
        )

    @staticmethod
    def _prefix_causal_mask(prefix_len: int, total_len: int, device: torch.device) -> torch.Tensor:
        """Prefix-causal mask: prefix tokens are fully visible, rest is causal.

        Used for late layers where cube tokens are prepended.
        - Columns 0..prefix_len-1: always visible (no masking)
        - Columns prefix_len..total_len-1: causal masking among themselves
        """
        mask = torch.zeros(total_len, total_len, device=device)
        # Causal mask for the non-prefix part
        seq_len = total_len - prefix_len
        causal_part = torch.triu(
            torch.full((seq_len, seq_len), float('-inf'), device=device),
            diagonal=1,
        )
        # Bottom-right block: original tokens attending to original tokens (causal)
        mask[prefix_len:, prefix_len:] = causal_part
        return mask

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor):
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.embed(input_ids) + self.pos_embed(pos))

        # Causal mask for early layers
        causal_mask = self._causal_mask(S, x.device)

        for block in self.early:
            if self.activation_checkpointing and self.training:
                x = ckpt_fn(block, x, causal_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask=causal_mask)

        if self.has_cube:
            pooled = self.seq_pool(x)
            cube_result = self.cube(pooled)
            cube_tokens = cube_result.tokens
            x = torch.cat([cube_tokens, x], dim=1)
            # Prefix-causal mask: cube tokens fully visible, rest causal
            K_max = cube_tokens.shape[1]
            late_mask = self._prefix_causal_mask(K_max, K_max + S, x.device)
        else:
            cube_result = None
            late_mask = causal_mask  # same mask for late layers

        for block in self.late:
            if self.activation_checkpointing and self.training:
                x = ckpt_fn(block, x, late_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask=late_mask)

        if self.has_cube:
            x = x[:, K_max:, :]

        logits = self.head(self.ln_f(x))
        return logits, cube_result

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run early layers and return pooled representation."""
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos_embed(pos)
        causal_mask = self._causal_mask(S, x.device)
        for block in self.early:
            x = block(x, attn_mask=causal_mask)
        if self.seq_pool is not None:
            return self.seq_pool(x)
        return x.mean(dim=1)  # fallback for vanilla models

    def vram_estimate(self) -> dict:
        """Quick VRAM estimate for params + Adam optimizer state."""
        param_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        return {
            "param_bytes": param_bytes,
            "param_mb": param_bytes / 1e6,
            "adam_bytes": param_bytes * 2,
            "total_params": self.param_count(),
        }

    @property
    def is_vanilla(self) -> bool:
        return not self.has_cube
