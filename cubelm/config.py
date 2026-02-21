"""
CubeLM v2 Configuration
=======================
Extends v1 config with iterative retrieval, topological loss, and memory types.
"""

from dataclasses import dataclass


@dataclass
class CubeLMv2Config:
    """Configuration for CubeLM v2 with iterative retrieval + typed memory."""

    # ── Multi-resolution hash grid (inherited from v1) ──
    d_model: int = 1024
    n_levels: int = 8
    base_resolution: int = 4
    max_resolution: int = 128
    log2_hashmap_size: int = 18       # 2^18 = 262,144 entries per level
    d_feature: int = 4                # per-level feature dim (total = n_levels * d_feature)

    # ── Query conditioning ──
    use_per_cell_modulation: bool = True
    modulation_rank: int = 16
    use_film: bool = True

    # ── Sub-cube extraction ──
    subcube_size: int = 3             # 3 → 3×3×3 = 27 sample points
    subcube_spacing: float = 0.0      # 0.0 = auto (1 / max_resolution)

    # ── Pooling ──
    token_mode: str = 'pooled'        # 'pooled' (K tokens) or 'all' (K*27 tokens)

    # ── Iterative Retrieval (NEW) ──
    use_iterative_retrieval: bool = True
    n_retrieval_steps: int = 3        # retrieve-think cycles
    K_per_step: int = 3               # centers predicted per step
    use_dynamic_k: bool = True
    K_min: int = 1

    # ── Causal Segments ──
    n_causal_segments: int = 4        # segments for causal memory (min 2 when cube enabled)

    # ── Topological Loss (NEW) ──
    use_topological_loss: bool = True
    topo_loss_weight: float = 0.01
    topo_warmup_steps: int = 1000
    topo_rampup_steps: int = 4000     # linear ramp from 0 → full weight

    # ── Memory Types (NEW) ──
    use_memory_types: bool = True
    n_memory_types: int = 3           # semantic, procedural, episodic
    memory_type_mode: str = 'lightweight'  # 'full' (separate grids) or 'lightweight' (shared + proj)
    type_diversity_weight: float = 0.005
    type_specialization_weight: float = 0.005

    @property
    def K_max(self) -> int:
        """Total max tokens = K_per_step * n_retrieval_steps."""
        if self.use_iterative_retrieval:
            return self.K_per_step * self.n_retrieval_steps
        return self.K_per_step
