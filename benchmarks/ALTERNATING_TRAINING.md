# Alternating Block Training for CubeLM v3

## The Problem

The grid and transformer are co-dependent:
- The **grid** needs meaningful hidden states (from trained early layers) to learn useful features.
- The **transformer** needs meaningful grid features to learn to use them.
- Neither can learn in isolation (Phase 1 proved this: grid got zero useful signal from random frozen layers).
- Training both simultaneously lets the transformer learn to ignore the grid (v2 baseline/lean proved this: the grid contribution starts near-zero and stays irrelevant).

## The Idea: Alternating Optimization

Alternate who trains in short blocks:

```
Steps   0 -  49:  Transformer trains, cube frozen
Steps  50 -  99:  Cube trains, transformer frozen
Steps 100 - 149:  Transformer trains, cube frozen
Steps 150 - 199:  Cube trains, transformer frozen
...
```

**Block size: 50 steps** (one full alternation = 100 steps).

## Why This Works (in theory)

### Round 1 (steps 0-99)
1. **Transformer phase (0-49):** Transformer learns basic language modeling.
   Grid is frozen at random init, contributing near-zero signal.
   Transformer learns to handle the (small, random) grid bias.

2. **Cube phase (50-99):** Grid trains against a *partially trained* transformer.
   Unlike the failed Phase 1, the early layers now produce *meaningful* hidden states.
   The grid receives useful gradients because:
   - Early layers output structured representations (not random noise)
   - Late layers have learned some token prediction (gradient signal is informative)
   - Project layer can grow to pass meaningful features

### Round 2 (steps 100-199)
3. **Transformer phase (100-149):** Transformer now sees *updated* grid features.
   The grid has learned something in round 1, so its output is no longer near-zero.
   The transformer must account for this changed input — it can't just ignore it.

4. **Cube phase (150-199):** Grid refines against an improved transformer.
   Better hidden states → better coordinates → better grid lookups → better features.

### The Feedback Loop
```
Transformer learns → produces better hidden states
                   → Grid gets better inputs
                   → Grid learns better features
                   → Transformer sees useful grid output
                   → Transformer learns to USE the grid
                   → produces even better hidden states
                   → ...
```

Each block builds on what the OTHER component learned in the previous block.
This is **block coordinate descent** — a well-known optimization technique
(used in EM algorithms, matrix factorization, GAN training, etc.).

## Why Previous Approaches Failed

| Approach | Problem |
|---|---|
| Phase 1 (grid only, 2000 steps) | Grid trains against random frozen layers → zero useful signal |
| No phases (everything from step 0) | Transformer learns to ignore near-zero grid → grid stays irrelevant |
| Alternating (50-step blocks) | Short blocks force mutual adaptation. Neither can ignore the other. |

## Key Design Decisions

- **Block size = 50 steps:** Short enough that neither component runs away.
  Too long → transformer learns to ignore grid. Too short → neither learns anything.
  50 steps × 32 effective batch = 1,600 examples per block. Enough to shift weights.

- **Transformer trains FIRST:** The grid needs meaningful inputs.
  Starting with the transformer gives it 50 steps to learn basic token patterns
  before the grid ever tries to contribute.

- **LR groups still apply:** Grid at 0.3× LR, no weight decay.
  The alternating schedule controls WHO trains. The LR groups control HOW FAST.

## Implementation

```python
def _get_alternating_phase(step: int, block_size: int = 50) -> str:
    """Return 'transformer' or 'cube' based on current step."""
    cycle_pos = step % (2 * block_size)
    if cycle_pos < block_size:
        return 'transformer'
    return 'cube'
```

When phase = 'transformer':
- Freeze: cube_v3 (grid + coord_net + project) EXCEPT gate_proj
- Train: everything else (embed, early, late, ln_f, head) + gate_proj

When phase = 'cube':
- Freeze: everything else
- Train: cube_v3 (grid + coord_net + project + gate_proj)

The gate_proj is ALWAYS trainable — it's the bridge between the two
components. During T blocks the transformer can learn to close/open
the gate (reject garbage grid output). During C blocks the cube can
adjust its signal strength.
