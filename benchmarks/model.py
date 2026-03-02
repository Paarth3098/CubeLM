"""Shared model definition for benchmarks.

TinySphereLM: a minimal transformer + CubeLM v2 module.
Small enough to train on an 8GB RTX 3060 Ti, big enough
to show whether the architecture features work.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as ckpt_fn
from typing import List, Optional

from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult
from cubelm.v3 import CubeLMv3Config, CubeLMv3Module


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
    """Learned attention pooling: compresses (B, S, d_model) -> (B, d_model).

    A single learned query cross-attends over the full sequence to produce
    a content-aware summary vector. This replaces naive mean pooling which
    destroys positional structure and dilutes content signal.

    The query learns "what is this sequence about?" -- optimized specifically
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
            x: (B, S, d_model) -- output from early transformer layers

        Returns:
            pooled: (B, d_model) -- content-aware sequence summary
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

    Architecture (with cube, causal segments):
      embed -> n_early layers (causal)
      -> split into N segments
      -> for each segment s > 0: pool(segments 0..s-1) -> CubeLM -> cube_tokens_s
      -> prepend [cube_1 | cube_2 | ... | cube_{N-1}] to sequence
      -> n_late layers (causal segment mask)
      -> strip cube tokens -> head

    Architecture (vanilla, cube_config=None):
      embed -> (n_early + n_late) layers (causal) -> head
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_early: int,
        n_late: int,
        cube_config: CubeLMv2Config = None,
        cube_v3_config: CubeLMv3Config = None,
        dropout: float = 0.0,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.has_cube = cube_config is not None
        self.has_cube_v3 = cube_v3_config is not None
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(4096, d_model)  # max seq len
        self.early = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_early)]
        )
        self.late = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_late)]
        )
        self.cube = CubeLMv2Module(cube_config) if self.has_cube else None
        self.cube_v3 = CubeLMv3Module(cube_v3_config) if self.has_cube_v3 else None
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
    def _causal_segment_mask(
        n_seg: int,
        seg_size: int,
        K: int,
        S: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Build attention mask for causal segments.

        Layout: [cube_0 | cube_1 | ... | cube_{n-2} | tok_0 | tok_1 | ... | tok_{S-1}]

        There are (n_seg - 1) cube groups. Cube group g is derived from
        pooling segments 0..g. Each cube group has K tokens.

        Visibility rules:
          - cube_g sees: cube_0..g + original tokens from segments 0..g
          - original pos in segment s sees: cube_0..s-1 + causal original tokens
          - segment 0 sees NO cube tokens (zero leakage guarantee)

        Args:
            n_seg: number of causal segments (must be >= 2)
            seg_size: tokens per segment (S // n_seg)
            K: cube tokens per group (K_max from CubeLM)
            S: total sequence length
            device: torch device
        """
        n_cube_groups = n_seg - 1
        total_cube = n_cube_groups * K
        total = total_cube + S

        # Start fully masked
        mask = torch.full((total, total), float('-inf'), device=device)

        # 1. Cube-to-cube: cube_g sees cube groups 0..g
        for g in range(n_cube_groups):
            row_start = g * K
            row_end = (g + 1) * K
            col_end = (g + 1) * K  # all groups up to and including g
            mask[row_start:row_end, :col_end] = 0.0

        # 2. Cube-to-original: cube_g sees original tokens from segments 0..g
        for g in range(n_cube_groups):
            row_start = g * K
            row_end = (g + 1) * K
            # Segments 0..g end at (g+1)*seg_size (clamped to S)
            orig_end = min((g + 1) * seg_size, S)
            mask[row_start:row_end, total_cube:total_cube + orig_end] = 0.0

        # 3. Original-to-cube: segment s (s >= 1) sees cube groups 0..s-1
        for s in range(1, n_seg):
            seg_orig_start = s * seg_size
            seg_orig_end = min((s + 1) * seg_size, S) if s < n_seg - 1 else S
            row_start = total_cube + seg_orig_start
            row_end = total_cube + seg_orig_end
            # Cube groups 0..s-1 = first s*K cube columns
            cube_col_end = s * K
            mask[row_start:row_end, :cube_col_end] = 0.0

        # 4. Original-to-original: standard causal mask
        causal = torch.triu(
            torch.full((S, S), float('-inf'), device=device),
            diagonal=1,
        )
        mask[total_cube:, total_cube:] = causal

        return mask

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def _merge_cube_results(self, cube_results: List[CubeResult]) -> CubeResult:
        """Merge CubeResults from multiple causal segments into one.

        Tokens and centers are concatenated across segments.
        k_values are summed. Type info uses the last segment (richest context).
        """
        if len(cube_results) == 1:
            return cube_results[0]

        return CubeResult(
            tokens=torch.cat([cr.tokens for cr in cube_results], dim=1),
            k_values=sum(cr.k_values for cr in cube_results),
            mask=torch.cat([cr.mask for cr in cube_results], dim=1),
            all_centers=torch.cat([cr.all_centers for cr in cube_results], dim=1),
            type_weights=cube_results[-1].type_weights,
            per_type_features=cube_results[-1].per_type_features,
        )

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

        # ── CubeLM v3: chunked retrieval (gated fusion) ──
        v3_coords = None
        v3_live_coords = None
        v3_gate = 0.5
        if self.has_cube_v3:
            x, v3_coords, v3_live_coords, v3_gate = self.cube_v3(x)

        if self.has_cube:
            n_seg = self.cube.config.n_causal_segments
            seg_size = S // n_seg
            n_cube_groups = n_seg - 1  # segment 0 gets no cube tokens

            # Run CubeLM for each segment (except the first)
            cube_results = []
            cube_token_list = []
            for g in range(n_cube_groups):
                # Pool from segments 0..g (positions 0 to (g+1)*seg_size)
                boundary = (g + 1) * seg_size
                prev_x = x[:, :boundary, :]
                pooled_g = self.seq_pool(prev_x)
                cr = self.cube(pooled_g)
                cube_results.append(cr)
                cube_token_list.append(cr.tokens)  # (B, K_max, d_model)

            # Concatenate all cube tokens and prepend to sequence
            all_cube = torch.cat(cube_token_list, dim=1)  # (B, total_cube, d_model)
            total_cube = all_cube.shape[1]
            K = cube_token_list[0].shape[1]  # K_max per group

            x = torch.cat([all_cube, x], dim=1)  # (B, total_cube + S, d_model)

            # Build causal segment mask
            late_mask = self._causal_segment_mask(
                n_seg=n_seg,
                seg_size=seg_size,
                K=K,
                S=S,
                device=x.device,
            )

            # Merge cube results for the trainer
            cube_result = self._merge_cube_results(cube_results)
        else:
            cube_result = None
            total_cube = 0
            late_mask = causal_mask

        for block in self.late:
            if self.activation_checkpointing and self.training:
                x = ckpt_fn(block, x, late_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask=late_mask)

        if self.has_cube:
            x = x[:, total_cube:, :]  # strip cube tokens

        logits = self.head(self.ln_f(x))
        return logits, cube_result, v3_coords, v3_live_coords, v3_gate

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run early layers and return pooled representation.

        Pools from the FULL sequence. This is used for topological loss
        (a regularization objective), not for predictions, so full-sequence
        pooling is correct here -- we want the topology to reflect the
        overall content, not a causal subset.
        """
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
        return not self.has_cube and not self.has_cube_v3
