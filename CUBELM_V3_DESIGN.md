# CubeLM v3 — Chunked Hash Grid Retrieval

## Status: PROPOSED (not yet implemented)
## Date: 2026-02-21

---

## Motivation: Why v2 Failed

CubeLM v2 showed **zero measurable improvement** over baseline in controlled experiments at 285M params, seq_len=512, 50K steps on Pile/SlimPajama.

### Evidence of failure:
- Training losses between baseline (k=1, ignoring cube) and lean (k=5, using cube) were **identical to 3 decimal places** at every step
- Lean's PPL was actually **slightly worse** than baseline at every eval checkpoint
- Dynamic K in lean eventually **collapsed to 1.0** (same as baseline), confirming the model learned cube tokens were useless
- The ~6-11% "improvement over vanilla" was entirely attributable to **extra transformer layers** (12 vs vanilla's different config), not cube tokens

### Root causes identified:
1. **10-stage processing pipeline destroyed information**: pooling → coord_net → subcube extraction → per-cell gating → FiLM → attention pooling → projection → iterative GRU → K masking → prepend
2. **5 cube tokens = 1% of sequence**: easily ignored by attention, leading to K collapse
3. **Gradient path 10+ transforms deep** to hash grid entries: grid learned too slowly
4. **50M sparse params accessed at 0.1%/step** vs 50M dense transformer params used 100%/step

---

## v3 Design: Chunked Retrieval

### Core idea
Every N tokens, pool the chunk, look up the hash grid once, and **add the retrieved features directly to the next N tokens' representations**. No special tokens, no conditioning, no iterative refinement.

### Architecture

```
Input: tokens [0, 1, 2, ..., S-1], chunk_size = N

embed → early_layers → x (B, S, d_model)

Chunk 0: tokens [0..N-1]      → pool → coord → grid → features₀
Chunk 1: tokens [N..2N-1]     += features₀ (augmented)
                                → pool → coord → grid → features₁
Chunk 2: tokens [2N..3N-1]    += features₁ (augmented)
                                → pool → coord → grid → features₂
...
Chunk K: tokens [KN..(K+1)N-1] += features_{K-1}

x (augmented) → late_layers → head → logits
```

### Implementation

```python
class CubeLMv3(nn.Module):
    """Chunked hash grid retrieval. Every N tokens, retrieve once,
    augment the next N tokens. That's it."""
    
    def __init__(self, d_model, grid_config, chunk_size=64):
        super().__init__()
        self.N = chunk_size
        self.coord_net = nn.Linear(d_model, 3)
        self.grid = MultiResHashGrid(grid_config)
        self.project = nn.Linear(self.grid.total_feature_dim, d_model)
    
    def forward(self, x):
        # x: (B, S, d_model) from early layers
        B, S, D = x.shape
        N = self.N
        n_chunks = S // N
        
        out = x.clone()
        
        for i in range(n_chunks - 1):
            # Pool chunk i into a single vector
            chunk_repr = x[:, i*N:(i+1)*N, :].mean(dim=1)  # (B, d_model)
            
            # Single coord → single lookup → single feature
            coord = torch.sigmoid(self.coord_net(chunk_repr))  # (B, 3)
            feat, _ = self.grid(coord.unsqueeze(1))             # (B, 1, 64)
            bias = self.project(feat).squeeze(1)                # (B, d_model)
            
            # Broadcast to ALL tokens in chunk i+1
            out[:, (i+1)*N:(i+2)*N, :] += bias.unsqueeze(1)
        
        return out
```

### Why this fixes v2's problems

| v2 Problem | v3 Solution |
|---|---|
| 5 cube tokens = 1% of sequence, easily ignored | Every token in chunk directly augmented, can't be ignored |
| 10-stage processing destroys information | 3 stages: coord → lookup → project |
| Gradient path 10+ transforms deep | 3 transforms to grid entries |
| Complex segment masking required | Naturally causal (chunk i augments chunk i+1) |
| Dynamic K collapses to 1 | No K — augmentation is always active |
| 500+ lines of code | ~30 lines |
| 1 retrieval per sequence | S/N - 1 retrievals (7 with N=64, S=512) |

### Chunk size tradeoffs

| N | Retrievals (S=512) | Query quality | Responsiveness | Notes |
|---|---|---|---|---|
| 32 | 15 | Noisier (fewer tokens) | High | May be too granular |
| 64 | 7 | Good balance | Good | **Recommended starting point** |
| 128 | 3 | Rich context | Lower | Similar to v2's segment approach |
| 256 | 1 | Very rich | Minimal | Essentially v2 but simpler |

### What the grid learns in v3

The grid becomes a **next-chunk prior**: "given this context chunk, what features help predict the next chunk?"

- "the derivative of x² involves" → coord → grid stores features biased toward calculus continuations
- "once upon a time in a" → coord → grid stores features biased toward narrative continuations

### Gradient path comparison

```
v2:  LM loss → logits → ln → 6 late layers → cube token → pooling → FiLM → gating → grid
     (10+ hops, 1 retrieval, grid barely learns)

v3:  LM loss → logits → ln → 6 late layers → augmented token → project → grid  
     (3 hops, 7 retrievals per step, grid gets 7× more gradient signal)
```

---

## Experiment Plan

### Config (same compute budget as v2)
- **Model**: 6 early + 6 late transformer layers, d_model=1024
- **Grid**: 8 levels, 2^18 entries, d_feature=8 (same 50M hash params)
- **Chunk size**: N=64 (start here, sweep later)
- **Training**: 50K steps, batch=4, grad_accum=8, seq_len=512, bfloat16
- **Baselines**: vanilla (same layers, no grid), v2 lean (for direct comparison)

### What to measure
1. PPL vs vanilla — does v3 beat a same-layer-count vanilla?
2. PPL vs v2 lean — does simplification help?
3. Grid gradient norms — are grid entries actually learning?
4. Coord diversity — do different chunks map to different grid regions?

### Success criteria
- v3 PPL < vanilla PPL at same layer count and param budget
- Training loss should NOT match vanilla to 3 decimals (unlike v2 which matched baseline)
- Grid gradient norms should be significantly higher than v2

---

## Key Lesson from v2

> The transformer is already the best feature processor we have.
> Don't build a mini-neural-network inside the retrieval path that
> competes with the transformer. Just fetch raw features and let
> the transformer handle the rest.

The hash grid's job is **storage and retrieval**. The transformer's job is **processing**. v2 confused these roles. v3 respects the separation.
