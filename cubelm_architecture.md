# CubeLM Architecture

> Multi-Resolution Hash Cube Memory with Query-Conditional Cells

---

## 1. High-Level Overview

```
                        SphereLM Model
 ============================================================

  Input Tokens                          Output Logits
  (B, T)                                (B, T, vocab)
     |                                       ^
     v                                       |
 +----------+                          +----------+
 | Token    |                          | LM Head  |
 | Embed    |                          +----------+
 +----------+                                ^
     |                                       |
     v                                       |
 +==================+             +==================+
 ||  EARLY BLOCKS  ||             ||  LATE BLOCKS   ||
 ||  (8 layers)    ||             ||  (16 layers)   ||
 +==================+             +==================+
           |                               ^
           v                               |
       pool(mean)              +-----------+-----------+
           |                   |           |           |
     +-----+-----+     +------+--+  +-----+----+ +---+---+
     |           |      | Sphere  |  |  Cube    | | Input |
     v           v      | Tokens  |  |  Tokens  | | Tokens|
  Sphere     CubeLM     | (B,16,d)|  | (B,8,d)  | | (B,T,d)|
  Path       Module     +---------+  +----------+ +-------+
                            CONCATENATED PREFIX
```

The CubeLM Module runs **in parallel** with the existing Sphere path.
Both consume the same pooled representation from the early blocks.

---

## 2. CubeLM Module — Internal Pipeline

```
 pooled representation
 (B, 1024)
     |
     |  +------------------+
     +->| CubeLMController |---> centers (B, 8, 3)   coordinates in [0,1]^3
     |  |                  |---> k_values (B,)        e.g. [3, 5, 7, 2]
     |  +------------------+
     |
     |  +------------------+     +--------------------+
     +->| SubCubeExtractor |---->| MultiResHashGrid   |
     |  |                  |     |                    |
     |  | For each center, |     | 8 resolution levels|
     |  | sample 27 points |     | with hash tables   |
     |  | in 3x3x3 grid   |     +--------------------+
     |  +------------------+            |
     |         |                        v
     |         |              features (B, K*27, 32)
     |         |              mod_vecs (B, K*27, 128)
     |         |                        |
     |  +------v-----------+            |
     +->| QueryConditioner |<-----------+
        |                  |
        | 1. Per-cell gate |  gate = sigmoid(mod_vec . query)
        | 2. FiLM scale+shift| feat = gamma * feat + beta
        +------------------+
                |
                v
        patches (B, K, 27, 32)
                |
        +-------v--------+
        | CubeLMPooling  |  attention-pool 27 -> 1
        +----------------+
                |
                v
        tokens (B, K_max, 1024)
                |
        +-------v--------+
        | CubeLMInjector |  mask by dynamic K
        +----------------+
                |
                v
        cube_tokens (B, K_max, 1024)   +   mask (B, K_max)
```

---

## 3. Multi-Resolution Hash Grid — The Core Memory

### 3.1 Why Multi-Resolution?

A single 128^3 grid = 2,097,152 cells. Stored naively at 128 dims each = **1 billion params**.

Instead: 8 resolution levels, each backed by a **hash table** of 2^18 = 262,144 entries.
Total storage: 8 levels x 262,144 entries x 4 dims = **~8.4M params** for features
that behave like a grid with billions of effective cells.

```
  Level 1       Level 2        Level 3        ...     Level 8
  Res: 4        Res: 7         Res: 13                Res: 128
  +-+-+-+-+     +--+--+--+     +---+---+--            Very fine
  | | | | |     |  |  |  |     |   |   |              grid
  +-+-+-+-+     +--+--+--+     +---+---+--
  | | | | |     |  |  |  |     |   |   |
  +-+-+-+-+     +--+--+--+     +---+---+--
  Coarse:       Medium:        Finer:
  abstract      regional       specific
  patterns      features       details

  Each level hashes coordinates into its own table:

     3D coord (x,y,z)
          |
          v
     scale to level resolution
          |
          v
     floor/ceil -> 8 corners
          |
          v
     hash each corner: (x*P1) XOR (y*P2) XOR (z*P3) mod T
          |
          v
     lookup 8 feature vectors from hash table
          |
          v
     trilinear interpolation -> 1 feature vector (d_feature dims)

  All 8 levels concatenated: 8 x 4 = 32-dim feature per point
```

### 3.2 Hash Function

```
  Primes: P1 = 1, P2 = 2654435761, P3 = 805459861

  hash(x, y, z) = abs( (x * P1) XOR (y * P2) XOR (z * P3) ) mod T

  Example:
    corner (5, 12, 3) at Level 4 (T = 262,144):
    h = abs( (5*1) XOR (12*2654435761) XOR (3*805459861) ) mod 262144
    h = abs( 5 XOR 31853229132 XOR 2416379583 ) mod 262144
    h -> some index in [0, 262143]
    -> lookup table[h] -> feature vector [f1, f2, f3, f4]
```

### 3.3 Trilinear Interpolation

```
  For a continuous coordinate scaled to level resolution:

  Point P = (2.3, 5.7, 1.1) at a level with resolution 8

  Floor: (2, 5, 1)    Frac: (0.3, 0.7, 0.1)

  8 corners of the voxel:           Trilinear weights:
  c000 = (2,5,1) ──────────────── w000 = 0.7 * 0.3 * 0.9 = 0.189
  c001 = (2,5,2) ──────────────── w001 = 0.7 * 0.3 * 0.1 = 0.021
  c010 = (2,6,1) ──────────────── w010 = 0.7 * 0.7 * 0.9 = 0.441
  c011 = (2,6,2) ──────────────── w011 = 0.7 * 0.7 * 0.1 = 0.049
  c100 = (3,5,1) ──────────────── w100 = 0.3 * 0.3 * 0.9 = 0.081
  c101 = (3,5,2) ──────────────── w101 = 0.3 * 0.3 * 0.1 = 0.009
  c110 = (3,6,1) ──────────────── w110 = 0.3 * 0.7 * 0.9 = 0.189
  c111 = (3,6,2) ──────────────── w111 = 0.3 * 0.7 * 0.1 = 0.021
                                                      sum = 1.000 (always)

  Hash each corner -> lookup feature -> weighted sum:
  feature = w000*table[h(2,5,1)] + w001*table[h(2,5,2)] + ... + w111*table[h(3,6,2)]

  Gradients flow through:
    - The weights (fractional parts) -> back to coordinate predictor
    - The table entries -> learned parameters
```

---

## 4. Query Conditioning — Making the Memory Input-Dependent

### 4.1 Per-Cell Gating

Each hash entry stores **two** vectors:
- `feature` (4 dims) — the actual knowledge
- `mod_vector` (16 dims) — controls how this cell responds to different queries

```
  hash_table:
  +-------+-------------------------------------------+
  | index | feature (4d)      | mod_vector (16d)      |
  +-------+-------------------------------------------+
  |   0   | [0.12, -0.3, ...]  | [0.8, -0.1, 0.5, ...] |
  |   1   | [-0.05, 0.7, ...] | [0.2, 0.9, -0.3, ...] |
  |  ...  |        ...        |          ...           |
  +-------+-------------------------------------------+

  At retrieval time:

  1. Interpolate both feature and mod_vector at the query coordinate
  2. Project the input query to mod space:  q_mod = W_mod @ pooled   (1024 -> 128)
  3. Gate = sigmoid( dot(mod_vector, q_mod) )                        scalar in [0,1]
  4. Output = feature * gate

  Effect: the SAME cell returns different effective features
  depending on what the model is currently processing.

  Example:
    Cell at position (0.5, 0.5, 0.5) stores knowledge about "syntax".
    - When processing a math problem:  gate = 0.1  (low, suppress syntax)
    - When processing an essay:        gate = 0.9  (high, surface syntax)
```

### 4.2 FiLM Modulation (Feature-wise Linear Modulation)

After concatenating all levels, a global affine transform conditioned on the query:

```
  features: (B, N, 32)      <-- from hash grid (8 levels x 4 dims)
  query:    (B, 1024)        <-- pooled input

  film_net(query) -> gamma (B, 32), beta (B, 32)

  output = (1 + gamma) * features + beta

  This is NOT attention. It is a conditional affine transform.
  Same family as Batch Norm / Layer Norm but conditioned on input.

  Intuition: the query "tunes the radio dial" — it doesn't pick which
  stations exist, but it adjusts the volume and offset of each frequency
  band (resolution level) based on what the input needs.
```

### 4.3 Both Together

```
  Raw hash features ──> Per-cell gating ──> FiLM modulation ──> Final features
                        (local, per-cell)   (global, per-level)

  Per-cell:  "Should THIS specific cell contribute to THIS input?"
  FiLM:     "How should the model rebalance coarse vs fine features for THIS input?"
```

---

## 5. Sub-Cube Extraction — The 3x3x3 Neighborhood

### 5.1 Sampling Pattern

The controller predicts K center coordinates. Around each center, we sample
a 3x3x3 grid of 27 points:

```
  Center predicted: (0.45, 0.60, 0.30) in [0,1]^3

  Spacing = 1/(max_resolution - 1) = 1/127 = 0.00787

  27 sample points (center + offsets):

  Layer z = -1 (front)     Layer z = 0 (middle)     Layer z = +1 (back)
  +-----+-----+-----+     +-----+-----+-----+     +-----+-----+-----+
  |-.008|-.008|-.008|     |-.008|-.008|-.008|     |-.008|-.008|-.008|
  |-.008| +0  |+.008|     |-.008| +0  |+.008|     |-.008| +0  |+.008|
  | +0  | +0  | +0  |     | +0  | +0  | +0  |     | +0  | +0  | +0  |
  +-----+-----+-----+     +-----+-----+-----+     +-----+-----+-----+
  |-.008| +0  |+.008|     |-.008| +0  |+.008|     |-.008| +0  |+.008|
  | +0  | +0  | +0  |     | +0  |CENTER| +0  |     | +0  | +0  | +0  |
  +-----+-----+-----+     +-----+-----+-----+     +-----+-----+-----+
  |-.008|+.008|+.008|     |-.008|+.008|+.008|     |-.008|+.008|+.008|
  | +0  | +0  | +0  |     | +0  | +0  | +0  |     | +0  | +0  | +0  |
  +-----+-----+-----+     +-----+-----+-----+     +-----+-----+-----+

  Each of the 27 points is queried through all 8 hash levels:
  27 points x 8 levels x (4 feat + 16 mod) = 27 points x 32 feat dims
```

### 5.2 Why 3x3x3 and Not Just a Single Point?

```
  Single point:  Reads exactly one location. No local context.
                 If the controller is slightly off, you miss the knowledge.

  3x3x3 patch:  Reads a LOCAL NEIGHBORHOOD. Captures spatial relationships
                 between nearby cells. Robust to small coordinate errors.
                 The 27 embeddings are then pooled via attention into 1 token.

                 Think of it as: the controller says "look around HERE"
                 and the sub-cube captures everything in that region.
```

---

## 6. Pooling — 27 Features to 1 Token

```
  patches: (B, K, 27, 32)    <-- 27 conditioned features per sub-cube

  For each sub-cube:
  +----------------------------------------------------------+
  |  Learned query vector  q  (1, 32)                        |
  |                                                          |
  |  27 features -> Key projection -> K  (27, 32)            |
  |  27 features -> Value projection -> V  (27, 32)          |
  |                                                          |
  |  attention = softmax( q @ K^T / sqrt(32) )    (1, 27)    |
  |  pooled = attention @ V                       (1, 32)    |
  |                                                          |
  |  token = MLP(pooled)                          (1, 1024)  |
  +----------------------------------------------------------+

  Result: (B, K, 1024)  -- one d_model token per sub-cube

  The attention weights learn which of the 27 positions matter most.
  Center cells might get high weight, or edge cells for boundary patterns.
```

---

## 7. Full Worked Example

### Setup

```
  Config:
    d_model = 1024,  n_levels = 8,  base_res = 4,  max_res = 128
    log2_hashmap_size = 18,  d_feature = 4,  modulation_rank = 16
    K_max = 8,  K_min = 1,  subcube_size = 3

  Input: batch of 2 sequences, each 512 tokens
```

### Step-by-Step Trace

```
  STEP 1: Early Blocks
  =====================
  input_ids: (2, 512)
       |
       v
  Token Embed -> (2, 512, 1024)
       |
       v
  8 early transformer layers
       |
       v
  x: (2, 512, 1024)
       |
       v
  pooled = x.mean(dim=1) -> (2, 1024)


  STEP 2: CubeLMController
  =========================
  pooled: (2, 1024)
       |
       +-- coord_net: Linear(1024, 2048) -> SiLU -> Linear(2048, 24)
       |   raw: (2, 8, 3)
       |   centers = sigmoid(raw) * 0.9 + 0.05
       |
       |   Sample 1 centers:  [(0.23, 0.81, 0.45), (0.67, 0.12, 0.90),
       |                       (0.55, 0.55, 0.33), (0.91, 0.44, 0.71), ...]
       |   Sample 2 centers:  [(0.11, 0.38, 0.62), (0.78, 0.95, 0.15), ...]
       |
       +-- k_predictor: Linear(1024, 1024) -> SiLU -> Linear(1024, 1)
           k_values: [5, 3]
           (Sample 1 uses 5 sub-cubes, Sample 2 uses 3)


  STEP 3: SubCubeExtractor
  =========================
  For each of the 8 centers per sample, generate 27 points:

  Center (0.23, 0.81, 0.45):
    27 offsets x spacing(0.00787):
    (0.222, 0.802, 0.442), (0.222, 0.802, 0.450), (0.222, 0.802, 0.458),
    (0.222, 0.810, 0.442), (0.222, 0.810, 0.450), ...
    ...                     (0.238, 0.818, 0.458)

  Total points: (2, 8*27, 3) = (2, 216, 3)


  STEP 4: MultiResHashGrid
  =========================
  Query all 216 points across 8 resolution levels:

  Point (0.222, 0.802, 0.442):

    Level 1 (res=4):
      scaled = (0.67, 2.41, 1.33)
      floor = (0, 2, 1), frac = (0.67, 0.41, 0.33)
      8 corners -> hash -> lookup -> trilinear interp
      -> feature_L1: [0.003, -0.001, 0.002, 0.001]
      -> mod_L1:     [0.01, -0.02, 0.03, ...]  (16 dims)

    Level 2 (res=7):
      scaled = (1.33, 4.81, 2.65)
      ... same process at higher resolution ...
      -> feature_L2: [-0.002, 0.004, 0.001, -0.003]
      -> mod_L2:     [0.05, 0.01, -0.04, ...]

    ... Levels 3-8 ...

    Concatenated:
      feature = [f_L1 | f_L2 | ... | f_L8] = 32 dims
      mod     = [m_L1 | m_L2 | ... | m_L8] = 128 dims

  Output: features (2, 216, 32), mod_features (2, 216, 128)


  STEP 5: QueryConditioner
  =========================

  Per-cell gating:
    q_mod = W_mod @ pooled                         (2, 128)
    gate = sigmoid( sum(mod_features * q_mod) )    (2, 216, 1)

    Example gate values for Sample 1:
      Point 0: gate = 0.73   (cell is relevant to this input)
      Point 1: gate = 0.12   (cell not very relevant)
      Point 2: gate = 0.89   (highly relevant)
      ...

    features = features * gate                     (2, 216, 32)

  FiLM modulation:
    film_net(pooled) -> gamma (2, 32), beta (2, 32)
    features = (1 + gamma) * features + beta       (2, 216, 32)

    Effect: Level 1-2 features (coarse) scaled down for this input,
            Level 7-8 features (fine) scaled up -> model wants detail.


  STEP 6: Reshape + Pool
  ========================
  features: (2, 216, 32) -> reshape -> (2, 8, 27, 32)

  For each sub-cube (27 features -> 1 token):
    learned_query attends over 27 positions
    -> pooled: (2, 8, 32)
    -> MLP: (2, 8, 1024)

  tokens: (2, 8, 1024)


  STEP 7: Inject with Dynamic K Masking
  =======================================
  k_values: [5, 3]

  mask:  Sample 1: [T, T, T, T, T, F, F, F]  (5 valid)
         Sample 2: [T, T, T, F, F, F, F, F]  (3 valid)

  cube_tokens: (2, 8, 1024)  with positions 5-7 zeroed for Sample 1
                               and positions 3-7 zeroed for Sample 2


  STEP 8: Concatenate & Late Blocks
  ===================================
  final_input = [ sphere_tokens  |  cube_tokens  |  input_tokens ]
                  (2, 16, 1024)    (2, 8, 1024)    (2, 512, 1024)
                = (2, 536, 1024)

  Combined attention mask accounts for:
    - sphere dynamic K masking
    - cube dynamic K masking
    - original token attention mask
    - causal mask

  16 late transformer layers process the full sequence
       |
       v
  Take only the last 512 positions (input tokens)
       |
       v
  LM Head -> logits (2, 512, 50432)
```

---

## 8. Parameter Budget

### Default Config (d_model=1024, 8 levels, 2^18 hash tables)

```
  Component                              Params         % of 300M model
  -----------------------------------------------------------------------
  Hash tables (features):
    8 levels x 262,144 x 4              = 8,388,608     2.80%

  Hash tables (modulation vectors):
    8 levels x 262,144 x 16             = 33,554,432    11.18%

  QueryConditioner:
    query_to_mod: 1024 -> 128           = 131,200       0.04%
    film_net: 1024 -> 64 -> 64          = 69,760        0.02%

  CubeLMController:
    coord_net: 1024 -> 2048 -> 24       = 2,148,376     0.72%
    k_predictor: 1024 -> 1024 -> 1      = 1,049,601     0.35%

  CubeLMPooling:
    key_proj, value_proj: 32 -> 32      = 2,112         <0.01%
    out_proj: 32 -> 1024 -> 1024        = 1,082,368     0.36%

  -----------------------------------------------------------------------
  TOTAL CubeLM                          ~ 46.4M         ~15.5%
  -----------------------------------------------------------------------

  Note: The modulation vectors dominate. To reduce overhead:
    - Set modulation_rank = 8  (halves mod table to ~16.8M)
    - Set log2_hashmap_size = 16 (quarter-size tables, ~3M total)
    - Or disable per-cell modulation entirely (use_per_cell_modulation=False)

  Lightweight config example:
    n_levels=4, log2_hashmap_size=16, d_feature=8, modulation_rank=0
    Total: ~2.1M hash params + ~3.2M controller/pooling = ~5.3M (1.8%)
```

---

## 9. What Makes This NOT Just More Transformer Layers

```
  +---------------------------+---------------------------+
  |   Transformer Layers      |   CubeLM Hash Memory      |
  +---------------------------+---------------------------+
  | Dynamic routing:          | Spatial routing:           |
  | every token attends to    | coordinates determine     |
  | every other token (O(n^2))| WHICH cells to read       |
  +---------------------------+---------------------------+
  | Content-based:            | Position-based:            |
  | Q*K similarity picks what | Controller learns WHERE   |
  | to attend to              | to look in 3D space       |
  +---------------------------+---------------------------+
  | Computed fresh each layer:| Persistent learned memory: |
  | K,V only exist during     | hash tables are params    |
  | that forward pass         | that persist across inputs |
  +---------------------------+---------------------------+
  | Scales O(n^2) with seq:   | Scales O(1) per lookup:   |
  | longer sequences = more   | memory size independent   |
  | compute                   | of sequence length        |
  +---------------------------+---------------------------+
  | Each layer ~8M params:    | Entire memory ~5-46M:     |
  | 16 layers = 128M params   | replaces many layers      |
  | all doing the same thing  | with structured storage   |
  +---------------------------+---------------------------+

  The key insight: transformers spend enormous parameter budgets
  re-computing knowledge from scratch every forward pass.
  CubeLM stores knowledge PERSISTENTLY in a spatially-structured
  memory and retrieves it cheaply via learned coordinates.
```

---

## 10. Integration — How to Swap Into SphereLMModel

```python
from cubelm import CubeLMConfig, CubeLMModule

# In SphereLMModel.__init__:
cube_config = CubeLMConfig(
    d_model=config.d_model,
    n_levels=8,
    K_max=8,
)
self.cube = CubeLMModule(cube_config)

# In SphereLMModel.forward:
pooled = x.mean(dim=1)

# Sphere path (existing)
sphere_tokens, sphere_mask = ...

# Cube path (new)
cube_tokens, cube_k, cube_mask = self.cube(pooled)

# Combine
x = cat([sphere_tokens, cube_tokens, x], dim=1)
mask = cat([sphere_mask, cube_mask, orig_mask], dim=1)

# Late blocks process everything together
```

---

## 11. Config Presets

```
  Tiny (for debugging):
    n_levels=2, base_res=4, max_res=16, log2_hashmap=14, d_feat=4, mod_rank=0
    Hash params: ~0.5M   Total: ~3.5M

  Small (Kaggle-friendly):
    n_levels=4, base_res=4, max_res=64, log2_hashmap=16, d_feat=4, mod_rank=8
    Hash params: ~3.1M   Total: ~6.3M

  Default (balanced):
    n_levels=8, base_res=4, max_res=128, log2_hashmap=18, d_feat=4, mod_rank=16
    Hash params: ~42M    Total: ~46M

  Large (maximum capacity):
    n_levels=16, base_res=4, max_res=512, log2_hashmap=20, d_feat=8, mod_rank=32
    Hash params: ~805M   Total: ~810M
```
