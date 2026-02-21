# CubeLM v2: Implementation Plan

> Iterative Retrieval · Topological Loss · Memory Types
>
> Goal: Close the gap between CubeLM and human memory retrieval.

---

## Table of Contents

1. [Current State](#1-current-state)
2. [Feature 1: Iterative Retrieval](#2-feature-1-iterative-retrieval)
3. [Feature 2: Topological Loss](#3-feature-2-topological-loss)
4. [Feature 3: Memory Types](#4-feature-3-memory-types)
5. [File Structure](#5-file-structure)
6. [Config Changes](#6-config-changes)
7. [Integration Into SphereLMModel](#7-integration-into-spherelmmodel)
8. [Training Changes](#8-training-changes)
9. [Testing & Validation Plan](#9-testing--validation-plan)
10. [Parameter Budget](#10-parameter-budget)
11. [Implementation Order](#11-implementation-order)

---

## 1. Current State

### Current Pipeline (cubelm.py)

```
pooled (B, d_model)
  → CubeLMController          predicts ALL K centers in ONE shot
  → SubCubeExtractor           samples 3×3×3 around each center
  → MultiResHashGrid           hash lookup across 8 resolution levels
  → QueryConditioner            per-cell gate + FiLM
  → CubeLMPooling               27 → 1 attention pooling
  → CubeLMInjector              dynamic K masking
  → cube_tokens (B, K_max, d_model)
```

### What's Missing

| Gap | Human Memory | CubeLM Today |
|-----|-------------|-------------|
| Associative chaining | Retrieve → think → retrieve more | Single-shot retrieval |
| Semantic topology | Similar concepts cluster | Arbitrary 3D coordinates |
| Memory types | Episodic / semantic / procedural | All entries are identical type |

---

## 2. Feature 1: Iterative Retrieval

### 2.1 Concept

Humans don't predict all memory lookups upfront. Each retrieval informs
the next: "calculus" → retrieves "derivatives" → triggers "chain rule".

We replace the single-shot controller with a multi-step controller that
updates its context after each retrieval step.

### 2.2 Architecture

```
Step 0: context = pooled                    (B, d_model)

Step 1:
  context → coord_net → centers_1           (B, K_per_step, 3)
  centers_1 → extract from grid → feats_1   (B, K_per_step, D_feat)
  feats_1 → pool → tokens_1                 (B, K_per_step, d_model)
  context = context_update(context, tokens_1.mean(dim=1))
                                             ^
                                             │ GRU cell: merges old context
                                             │ with what we just retrieved
Step 2:
  context → coord_net → centers_2           (B, K_per_step, 3)
  centers_2 → extract from grid → feats_2   NOW INFORMED by step 1
  feats_2 → pool → tokens_2
  context = context_update(context, tokens_2.mean(dim=1))

Step 3: ... (repeat n_retrieval_steps times)

Final:
  all_tokens = cat([tokens_1, tokens_2, tokens_3])  (B, K_total, d_model)
  dynamic K masking across all steps
```

### 2.3 Key Design Decisions

**Q: How many steps?**
- Default: `n_retrieval_steps = 3`
- Configurable. More steps = more associative depth, more compute.
- 3 is a sweet spot: initial retrieval → refinement → final lookup.

**Q: How many centers per step?**
- `K_per_step = K_max // n_retrieval_steps` (e.g., 8 // 3 ≈ 3 per step)
- OR: fixed `K_per_step` with `K_total = K_per_step * n_retrieval_steps`
- Recommend: `K_per_step` as config param, default 3.

**Q: What context update function?**
- GRU cell (gated recurrent unit): lightweight, proven for sequential state.
- Input: old context (B, d_model) + retrieved summary (B, d_model)
- Output: new context (B, d_model)
- Why GRU over LSTM: fewer params, sufficient for 2-4 steps.
- Why not just addition: GRU learns WHAT to keep vs discard from old context.

**Q: Same coord_net across steps or different?**
- SAME coord_net (weight-shared across steps).
- The context changes between steps, so the same network produces
  different coordinates when fed different context.
- Saves parameters. Prevents overfitting per-step.

**Q: Same grid across steps or different?**
- SAME grid. We're querying the same knowledge base.
- Different coordinates = different cells accessed.

### 2.4 New / Modified Classes

```python
# NEW: replaces CubeLMController
class IterativeController(nn.Module):
    """
    Multi-step coordinate prediction with GRU-based context update.
    
    Each step:
      1. Predict K_per_step centers from current context
      2. Extract + condition features from hash grid
      3. Pool retrieved features into summary
      4. Update context via GRU(old_context, summary)
    """
    __init__(self, config):
        self.n_steps = config.n_retrieval_steps        # default 3
        self.K_per_step = config.K_per_step             # default 3
        
        # Shared across steps (same network, different input)
        self.coord_net = nn.Sequential(...)             # context → K_per_step * 3
        self.context_gru = nn.GRUCell(d_model, d_model) # merges context + retrieval
        
        # Dynamic K: predicts total K across all steps
        self.k_predictor = nn.Sequential(...)           # context → 1
    
    forward(self, pooled, grid, extractor, conditioner, pooling):
        context = pooled
        all_centers = []
        all_tokens = []
        
        for step in range(self.n_steps):
            centers = self._predict_centers(context)     # (B, K_per_step, 3)
            patches = extractor(grid, centers, context, conditioner)
            tokens = pooling(patches)                    # (B, K_per_step, d_model)
            
            all_centers.append(centers)
            all_tokens.append(tokens)
            
            # Update context with what we just found
            summary = tokens.mean(dim=1)                 # (B, d_model)
            context = self.context_gru(summary, context)  # (B, d_model)
        
        all_tokens = torch.cat(all_tokens, dim=1)        # (B, K_total, d_model)
        all_centers = torch.cat(all_centers, dim=1)       # (B, K_total, 3)
        k_values = self._predict_k(context)               # (B,)
        
        return all_tokens, all_centers, k_values
```

### 2.5 Gradient Flow

```
Loss
  ↓
Late blocks (decoder)
  ↓
all_tokens (cat of step 1,2,3 tokens)
  ↓  ↓  ↓
  │  │  └── Step 3: coord_net(context_2) → grid → pool
  │  │              context_2 = GRU(context_1, summary_2)
  │  │                           ↑
  │  └───── Step 2: coord_net(context_1) → grid → pool  
  │                 context_1 = GRU(context_0, summary_1)
  │                              ↑
  └──────── Step 1: coord_net(pooled) → grid → pool

Gradients flow BACKWARD through the GRU chain:
  - Step 3 loss → GRU → Step 2 outputs → GRU → Step 1 outputs → pooled
  - This trains the GRU to produce contexts that lead to useful retrievals
  - This trains coord_net to predict useful coordinates at each step
  - The grid tables get gradients from ALL steps
```

### 2.6 Early Termination (Optional, Phase 2)

Idea: Learn when to STOP retrieving. Not all inputs need 3 steps.

```python
# Per-step halt probability
halt_prob = sigmoid(self.halt_net(context))  # scalar in [0,1]
# If halt_prob > threshold, stop iterating
# Use ACT (Adaptive Computation Time) from Graves 2016
```

Skip for v1. Implement if iterative retrieval shows promise.

---

## 3. Feature 2: Topological Loss

### 3.1 Concept

The 3D coordinate space is arbitrary. Nothing forces "math" inputs
to map near other "math" inputs. We add an auxiliary loss that
encourages semantically similar inputs to produce nearby coordinates.

This makes the hash grid behave like a semantic atlas: regions of
the 3D space correspond to regions of meaning.

### 3.2 The Loss Function

```
Topological Loss = "similar inputs should map to nearby coordinates"

Given a batch of B samples:
  embeddings: (B, d_model)      ← pooled representations
  coords:     (B, K_total, 3)   ← predicted centers (from controller)

Step 1: Compute pairwise semantic similarity
  sim_matrix = cosine_similarity(embeddings, embeddings)  → (B, B)
  
Step 2: Compute pairwise coordinate distance
  coord_summary = coords.mean(dim=1)  → (B, 3)  average center per sample
  dist_matrix = cdist(coord_summary, coord_summary)       → (B, B)

Step 3: Soft alignment loss
  # Normalize distances to [0, 1]
  dist_norm = dist_matrix / dist_matrix.max()
  
  # Target: high similarity → low distance, low similarity → high distance
  target = 1 - sim_matrix  # invert: similar = 0, dissimilar = 1
  
  # MSE between normalized distance and inverted similarity
  topo_loss = F.mse_loss(dist_norm, target.detach())
```

### 3.3 Why This Works

```
Before topological loss:
  "machine learning" → (0.23, 0.81, 0.45)
  "deep learning"    → (0.91, 0.12, 0.67)    ← far apart! bad!
  "cooking recipes"  → (0.25, 0.79, 0.44)    ← near ML! nonsense!

After topological loss:
  "machine learning" → (0.23, 0.81, 0.45)
  "deep learning"    → (0.25, 0.79, 0.47)    ← nearby! good!
  "cooking recipes"  → (0.78, 0.15, 0.62)    ← far away! good!
```

### 3.4 Implementation Details

```python
class TopologicalLoss(nn.Module):
    """Encourages semantically similar inputs to map to nearby coordinates."""
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        embeddings: torch.Tensor,   # (B, d_model)
        coords: torch.Tensor,       # (B, K_total, 3)
    ) -> torch.Tensor:
        B = embeddings.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=embeddings.device)
        
        # Semantic similarity: cosine between pooled representations
        emb_norm = F.normalize(embeddings, dim=-1)         # (B, d_model)
        sim_matrix = emb_norm @ emb_norm.T                  # (B, B)
        
        # Coordinate distance: average center per sample
        coord_summary = coords.mean(dim=1)                  # (B, 3)
        dist_matrix = torch.cdist(coord_summary, coord_summary)  # (B, B)
        
        # Normalize distance to [0, 1]
        dist_max = dist_matrix.max().clamp(min=1e-8)
        dist_norm = dist_matrix / dist_max
        
        # Target: similar → close (0), dissimilar → far (1)
        # Detach sim_matrix so we don't backprop into embeddings
        target = (1 - sim_matrix).detach()
        
        # Mask out diagonal (self-similarity is always 1, distance is always 0)
        mask = ~torch.eye(B, dtype=torch.bool, device=embeddings.device)
        
        loss = F.mse_loss(dist_norm[mask], target[mask])
        return loss
```

### 3.5 Hyperparameters

- **Loss weight:** `topo_loss_weight = 0.01` (start small, tune up)
- **Warmup:** Don't apply for first 1000 steps (let model learn basics first)
- **Schedule:** Linear ramp from 0 to `topo_loss_weight` over steps 1000-5000

### 3.6 When to Compute

```python
# In training loop:
loss = lm_loss  # standard language modeling loss

if step > topo_warmup_steps:
    topo_loss = self.topo_criterion(pooled, all_centers)
    loss = loss + topo_loss_weight * topo_loss
```

### 3.7 Validation: How to Check It's Working

```python
# After training, run this diagnostic:
def validate_topology(model, dataset, n_samples=1000):
    coords_by_topic = defaultdict(list)
    
    for text, topic in dataset[:n_samples]:
        pooled = model.encode(text)
        centers, _ = model.cube.controller(pooled)
        coord_mean = centers.mean(dim=1).cpu()
        coords_by_topic[topic].append(coord_mean)
    
    # Compute intra-cluster vs inter-cluster distance
    for topic, coord_list in coords_by_topic.items():
        intra_dist = avg_pairwise_distance(coord_list)
        print(f"{topic}: intra-cluster distance = {intra_dist:.4f}")
    
    # Visualize with t-SNE / scatter plot
    # Similar topics should form clusters in 3D space
```

---

## 4. Feature 3: Memory Types

### 4.1 Concept

Human memory isn't one homogeneous store. It has distinct types:
- **Semantic memory:** Facts, concepts, relationships ("Python uses indentation")
- **Procedural memory:** How-to knowledge, patterns, skills ("debugging steps")
- **Episodic memory:** Specific examples, instances ("that one time the model crashed")

Each type has different structure, different access patterns, different
use cases. CubeLM should learn to ROUTE queries to the right type.

### 4.2 Architecture

```
pooled (B, d_model)
  │
  ├──→ TypeRouter(pooled) → type_weights (B, 3)
  │      softmax over 3 types
  │
  ├──→ SemanticGrid(coords)   → sem_feat   (B, N, D_feat)
  │      Facts, concepts
  │      SHARED hash tables across resolution levels
  │
  ├──→ ProceduralGrid(coords) → proc_feat  (B, N, D_feat)
  │      Patterns, skills
  │      SEPARATE hash tables
  │
  └──→ EpisodicGrid(coords)   → epi_feat   (B, N, D_feat)
         Specific examples
         SEPARATE hash tables
  
  combined = type_weights[:, 0] * sem_feat
           + type_weights[:, 1] * proc_feat
           + type_weights[:, 2] * epi_feat
  
  → QueryConditioner → CubeLMPooling → tokens
```

### 4.3 Key Design Decisions

**Q: 3 separate full grids? That's 3x parameters!**

No. We share structure, separate content:

**Option A: Shared resolution levels, separate hash tables** (RECOMMENDED)
```python
# Each type has its OWN hash tables at each resolution
# But the resolution structure (geometric spacing) is shared
# 3 types × 8 levels × 2^18 entries × 4 dims = ~25M params (features only)
# vs current 8M. Acceptable 3x increase.
```

**Option B: Shared hash tables, separate projection heads**
```python
# Same hash tables for all types
# Different linear projections per type
# Cheaper but less expressive
# 3 × Linear(32, 32) = tiny overhead
# Risk: types collapse to same thing
```

**Option C: Smaller per-type grids**
```python
# Reduce per-type grid: fewer levels or smaller hash tables
# e.g., 4 levels per type instead of 8
# 3 types × 4 levels × 2^16 entries × 4 dims = ~3M params
# Best for parameter-constrained settings
```

**Recommendation: Option A for default, Option C for lightweight.**

**Q: How does the router learn which type to use?**

End-to-end via language modeling loss:
- If the model needs facts → routing to semantic grid helps → lower loss
- If it needs patterns → routing to procedural grid helps → lower loss
- The router learns these associations through gradient descent

Optional: Add a type diversity loss to prevent collapse to one type:
```python
type_entropy = -torch.sum(type_weights * torch.log(type_weights + 1e-8), dim=-1)
type_diversity_loss = -type_entropy.mean()  # maximize entropy = use all types
```

**Q: Does each type need its own conditioner?**

No. Single QueryConditioner applied AFTER type-weighted combination.
The conditioner already handles input-dependent filtering.
Adding per-type conditioners is over-engineering with no clear benefit.

### 4.4 New / Modified Classes

```python
class TypedMemoryGrid(nn.Module):
    """Multi-type memory with learned routing.
    
    Three separate hash grids (semantic, procedural, episodic)
    combined via a learned soft router.
    """
    
    __init__(self, config):
        self.n_types = config.n_memory_types  # default 3
        
        # Separate grids per type
        self.grids = nn.ModuleList([
            MultiResHashGrid(config) for _ in range(self.n_types)
        ])
        
        # Soft router: input → type weights
        self.router = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.SiLU(),
            nn.Linear(config.d_model // 4, self.n_types),
        )
        
        # Expose dims from first grid (all grids have same structure)
        self.total_feature_dim = self.grids[0].total_feature_dim
        self.total_mod_dim = self.grids[0].total_mod_dim
    
    forward(self, coords, query):
        # Route
        type_weights = F.softmax(self.router(query), dim=-1)  # (B, n_types)
        
        # Query each grid
        all_features = []
        all_mods = []
        for grid in self.grids:
            feat, mod = grid(coords)
            all_features.append(feat)
            all_mods.append(mod)
        
        # Weighted combination
        features = sum(
            w.unsqueeze(1).unsqueeze(2) * f
            for w, f in zip(type_weights.unbind(dim=-1), all_features)
        )
        
        mod_features = None
        if all_mods[0] is not None:
            mod_features = sum(
                w.unsqueeze(1).unsqueeze(2) * m
                for w, m in zip(type_weights.unbind(dim=-1), all_mods)
            )
        
        return features, mod_features, type_weights
```

### 4.5 Type Specialization Loss (Optional)

Encourage types to learn DIFFERENT things:

```python
class TypeSpecializationLoss(nn.Module):
    """Penalize grids that store identical information."""
    
    def forward(self, type_features: List[torch.Tensor]) -> torch.Tensor:
        # type_features: list of 3 tensors, each (B, N, D_feat)
        loss = 0.0
        n_pairs = 0
        for i in range(len(type_features)):
            for j in range(i + 1, len(type_features)):
                # Cosine similarity between type i and type j outputs
                fi = F.normalize(type_features[i].mean(dim=1), dim=-1)
                fj = F.normalize(type_features[j].mean(dim=1), dim=-1)
                similarity = (fi * fj).sum(dim=-1).mean()
                loss += similarity  # penalize high similarity
                n_pairs += 1
        return loss / max(n_pairs, 1)
```

### 4.6 Lightweight Variant (Option C)

For parameter-constrained settings:

```python
# Instead of 3 full grids, use 1 shared grid + 3 projection heads
class LightweightTypedMemory(nn.Module):
    def __init__(self, config):
        self.shared_grid = MultiResHashGrid(config)  # single grid
        self.type_projections = nn.ModuleList([
            nn.Linear(total_feat_dim, total_feat_dim)
            for _ in range(config.n_memory_types)
        ])
        self.router = nn.Sequential(...)
    
    def forward(self, coords, query):
        base_feat, base_mod = self.shared_grid(coords)
        type_weights = F.softmax(self.router(query), dim=-1)
        
        features = sum(
            w.unsqueeze(1).unsqueeze(2) * proj(base_feat)
            for w, proj in zip(type_weights.unbind(-1), self.type_projections)
        )
        return features, base_mod, type_weights
```

This adds only ~3K params per type instead of ~14M.

---

## 5. File Structure

Current `cubelm.py` is ~500 lines. Adding all three features would push it
well past 600. Split into a package:

```
spherelm/
├── spherelm_training.py          # existing (untouched for now)
├── cubelm/                        # NEW package
│   ├── __init__.py                # public API: CubeLMv2Module, CubeLMv2Config
│   ├── config.py                  # CubeLMv2Config dataclass (~60 lines)
│   ├── hash_grid.py               # HashLevel, MultiResHashGrid (from cubelm.py, ~150 lines)
│   ├── conditioner.py             # QueryConditioner (from cubelm.py, ~80 lines)
│   ├── memory_types.py            # TypedMemoryGrid, TypeRouter (~120 lines)
│   ├── iterative_controller.py    # IterativeController, GRU context update (~150 lines)
│   ├── extractor.py               # SubCubeExtractor (from cubelm.py, ~60 lines)
│   ├── pooling.py                 # CubeLMPooling, CubeLMInjector (from cubelm.py, ~80 lines)
│   ├── losses.py                  # TopologicalLoss, TypeSpecializationLoss (~80 lines)
│   └── module.py                  # CubeLMv2Module top-level orchestrator (~120 lines)
├── cubelm.py                      # OLD — keep for backward compat, import from cubelm/
└── IMPLEMENTATION_PLAN.md         # this file
```

Every file stays under 200 lines. Clean, composable, testable.

---

## 6. Config Changes

```python
@dataclass
class CubeLMv2Config:
    """Configuration for CubeLM v2 with iterative retrieval + typed memory."""
    
    # ── Inherited from v1 ──
    d_model: int = 1024
    n_levels: int = 8
    base_resolution: int = 4
    max_resolution: int = 128
    log2_hashmap_size: int = 18
    d_feature: int = 4
    use_per_cell_modulation: bool = True
    modulation_rank: int = 16
    use_film: bool = True
    subcube_size: int = 3
    subcube_spacing: float = 0.0
    token_mode: str = 'pooled'
    
    # ── NEW: Iterative Retrieval ──
    use_iterative_retrieval: bool = True
    n_retrieval_steps: int = 3         # number of retrieve-think cycles
    K_per_step: int = 3                # centers predicted per step
    # K_total = K_per_step * n_retrieval_steps = 9 (replaces K_max)
    use_dynamic_k: bool = True
    K_min: int = 1
    
    # ── NEW: Topological Loss ──
    use_topological_loss: bool = True
    topo_loss_weight: float = 0.01
    topo_warmup_steps: int = 1000      # don't apply before this step
    topo_rampup_steps: int = 4000      # linear ramp to full weight
    
    # ── NEW: Memory Types ──
    use_memory_types: bool = True
    n_memory_types: int = 3            # semantic, procedural, episodic
    memory_type_mode: str = 'full'     # 'full' (separate grids) or 'lightweight' (shared + proj)
    type_diversity_weight: float = 0.005  # penalize type collapse
    type_specialization_weight: float = 0.005  # penalize identical type outputs
    
    @property
    def K_max(self) -> int:
        """Total max tokens = K_per_step * n_retrieval_steps."""
        if self.use_iterative_retrieval:
            return self.K_per_step * self.n_retrieval_steps
        return self.K_per_step  # fallback: single-shot
```

---

## 7. Integration Into SphereLMModel

### 7.1 Changes to SphereLMModel.__init__

```python
# Replace:
self.cube_memory = CubeMemory(...)
self.cube_controller = CubeController(...)
self.cube_extractor = CubeExtractor(...)
self.cube_pooling = CubePooling(...)
self.cube_injector = CubeInjector(...)

# With:
from cubelm import CubeLMv2Config, CubeLMv2Module
cube_config = CubeLMv2Config(
    d_model=config.d_model,
    use_iterative_retrieval=True,
    use_topological_loss=True,
    use_memory_types=True,
)
self.cube = CubeLMv2Module(cube_config)
```

### 7.2 Changes to SphereLMModel.forward

```python
# Replace:
cube_centers, cube_k_values = self.cube_controller(pooled)
cube_patches = self.cube_extractor(self.cube_memory, cube_centers)
cube_tokens = self.cube_pooling(cube_patches)
cube_inputs, cube_mask = self.cube_injector(cube_tokens, cube_k_values)

# With:
cube_result = self.cube(pooled)
# cube_result contains:
#   .tokens      (B, K_max, d_model)
#   .k_values    (B,)
#   .mask        (B, K_max)
#   .all_centers (B, K_max, 3)       ← for topological loss
#   .type_weights (B, n_types)       ← for type diversity loss
#   .per_type_features List[Tensor]  ← for type specialization loss

cube_inputs = cube_result.tokens
cube_mask = cube_result.mask
cube_k_values = cube_result.k_values
```

### 7.3 Changes to Training Loop

```python
# After computing lm_loss:
auxiliary_losses = {}

# Topological loss
if cube_config.use_topological_loss and step > cube_config.topo_warmup_steps:
    ramp = min(1.0, (step - topo_warmup) / topo_rampup)
    topo_loss = topo_criterion(pooled, cube_result.all_centers)
    auxiliary_losses['topo'] = ramp * cube_config.topo_loss_weight * topo_loss

# Type diversity loss
if cube_config.use_memory_types:
    type_entropy = -(cube_result.type_weights * 
                     torch.log(cube_result.type_weights + 1e-8)).sum(-1).mean()
    auxiliary_losses['type_div'] = -cube_config.type_diversity_weight * type_entropy

# Type specialization loss
if cube_config.use_memory_types and cube_result.per_type_features is not None:
    spec_loss = type_spec_criterion(cube_result.per_type_features)
    auxiliary_losses['type_spec'] = cube_config.type_specialization_weight * spec_loss

# Total loss
total_loss = lm_loss + sum(auxiliary_losses.values())
```

---

## 8. Training Changes

### 8.1 Loss Schedule

```
Step 0-1000:     LM loss only (let model stabilize)
Step 1000-5000:  LM loss + topological loss (linear ramp 0 → 0.01)
Step 5000+:      LM loss + topological loss (full weight)
                        + type diversity loss (full weight)
                        + type specialization loss (full weight)
```

### 8.2 Logging (New Metrics)

```python
# Log every log_every steps:
metrics = {
    'loss/lm': lm_loss.item(),
    'loss/topo': topo_loss.item() if computed else 0,
    'loss/type_div': type_div_loss.item() if computed else 0,
    'loss/type_spec': type_spec_loss.item() if computed else 0,
    
    # Iterative retrieval diagnostics
    'cube/avg_k': cube_k_values.float().mean().item(),
    'cube/k_std': cube_k_values.float().std().item(),
    
    # Topology diagnostics
    'cube/coord_spread': cube_result.all_centers.std(dim=0).mean().item(),
    
    # Type routing diagnostics
    'cube/type_semantic': cube_result.type_weights[:, 0].mean().item(),
    'cube/type_procedural': cube_result.type_weights[:, 1].mean().item(),
    'cube/type_episodic': cube_result.type_weights[:, 2].mean().item(),
    'cube/type_entropy': type_entropy.item(),
}
```

### 8.3 Optimizer Groups

```python
# Separate learning rates for different components:
param_groups = [
    # Hash tables: lower LR (persistent memory, shouldn't change fast)
    {'params': cube.grid_params(), 'lr': base_lr * 0.1, 'weight_decay': 0.0},
    
    # Controller + Router: normal LR
    {'params': cube.controller_params(), 'lr': base_lr, 'weight_decay': 0.01},
    
    # GRU context update: slightly lower LR (stability)
    {'params': cube.gru_params(), 'lr': base_lr * 0.5, 'weight_decay': 0.01},
    
    # Rest of model: normal
    {'params': non_cube_params, 'lr': base_lr, 'weight_decay': 0.1},
]
```

---

## 9. Testing & Validation Plan

### 9.1 Unit Tests

```python
# test_iterative_controller.py
def test_iterative_shapes():
    """Output shapes are correct for n_steps=3, K_per_step=3."""

def test_context_changes_across_steps():
    """Context vector is different after each GRU update."""

def test_different_coords_per_step():
    """Same input produces different coords at each step (because context updates)."""

def test_gradient_flows_through_gru():
    """Gradients from step 3 reach step 1 parameters."""

# test_topological_loss.py
def test_topo_loss_zero_for_identical_inputs():
    """Identical inputs → same coords → distance 0 → loss 0."""

def test_topo_loss_penalizes_far_similar():
    """Similar embeddings with far coordinates → high loss."""

def test_topo_loss_rewards_near_similar():
    """Similar embeddings with near coordinates → low loss."""

# test_memory_types.py
def test_router_sums_to_one():
    """Type weights sum to 1 for each sample."""

def test_full_vs_lightweight_output_shapes():
    """Both modes produce same output shape."""

def test_type_specialization_loss():
    """Loss is high when types produce identical outputs."""
```

### 9.2 Integration Tests

```python
def test_cubelm_v2_forward_pass():
    """Full pipeline: pooled → tokens with all features enabled."""

def test_cubelm_v2_backward_pass():
    """Loss.backward() works, all params get gradients."""

def test_cubelm_v2_in_spherelm():
    """Drop-in replacement in SphereLMModel produces valid logits."""
```

### 9.3 Empirical Validation

```python
# After training for 10K steps, check:

def validate_iterative_retrieval():
    """Do later steps retrieve DIFFERENT regions than earlier steps?"""
    # Measure: avg distance between step 1 coords and step 3 coords
    # Expected: > 0 (they should be different)
    # If ≈ 0: GRU isn't doing anything, steps are redundant

def validate_topology():
    """Do similar inputs map to nearby coordinates?"""
    # Compute: avg intra-cluster distance vs inter-cluster distance
    # Expected: intra < inter (clusters are tight, well-separated)
    # If intra ≈ inter: topological loss isn't working

def validate_memory_types():
    """Does the router use all types?"""
    # Compute: entropy of type_weights across a test set
    # Expected: entropy > 0 (model uses multiple types)
    # If entropy ≈ 0: model collapsed to one type
    
    """Do different input types route differently?"""
    # Compute: avg type_weights for code vs prose vs math
    # Expected: code → high procedural, prose → high semantic
    # If all same: routing isn't meaningful
```

---

## 10. Parameter Budget

### 10.1 v1 (Current CubeLM)

```
Component                              Params
─────────────────────────────────────────────────
Hash tables (feat):   8 × 2^18 × 4  =  8.4M
Hash tables (mod):    8 × 2^18 × 16 = 33.6M
QueryConditioner                     =  0.2M
CubeLMController                     =  3.2M
CubeLMPooling                        =  1.1M
─────────────────────────────────────────────────
TOTAL v1                             ≈ 46.5M
```

### 10.2 v2 Additions

```
Component                              Params      Notes
─────────────────────────────────────────────────────────────────
Iterative Retrieval:
  GRUCell(1024, 1024)                =  6.3M      3 gates × 2 × 1024²
  (coord_net is SHARED, no extra)    =  0.0M      reused from v1

Topological Loss:
  TopologicalLoss                    =  0.0M      no learned params!

Memory Types (full mode):
  3 × MultiResHashGrid               = 126.0M     3 × 42M (feat+mod)
  TypeRouter MLP                     =  0.3M
  
Memory Types (lightweight mode):
  1 × MultiResHashGrid (shared)      =  42.0M     same as v1
  3 × Linear(32, 32)                 =  0.003M    tiny projections
  TypeRouter MLP                     =  0.3M
─────────────────────────────────────────────────────────────────

TOTAL v2 (full types):     46.5 - 42 + 126 + 6.3 + 0.3 ≈ 137M
TOTAL v2 (lightweight):    46.5 + 6.3 + 0.3 + 0.003     ≈  53M
TOTAL v2 (no types):       46.5 + 6.3                   ≈  53M
```

### 10.3 Recommendation

Start with **lightweight memory types** to validate the concept:
- Total overhead: ~6.6M params (GRU + router + type projections)
- That's ~2.2% of a 300M model. Acceptable.
- If it works, upgrade to full separate grids.

---

## 11. Implementation Order

### Phase 1: Refactor (Day 1)

```
1. Create cubelm/ package
2. Move existing code into submodules (hash_grid.py, conditioner.py, etc.)
3. Verify old CubeLMModule still works via cubelm/__init__.py
4. Add backward-compat import in cubelm.py
5. Commit: "refactor: split cubelm.py into package"
```

### Phase 2: Iterative Retrieval (Day 2-3)

```
1. Implement IterativeController in iterative_controller.py
2. Unit tests for shape, gradient flow, context divergence
3. Wire into CubeLMv2Module
4. Integration test: forward + backward pass
5. Commit: "feat: iterative retrieval with GRU context"
```

### Phase 3: Topological Loss (Day 3)

```
1. Implement TopologicalLoss in losses.py
2. Unit tests for edge cases (B=1, identical inputs, etc.)
3. Wire into training loop with warmup/ramp schedule
4. Add logging metrics
5. Commit: "feat: topological loss for semantic coordinate structure"
```

### Phase 4: Memory Types (Day 4-5)

```
1. Implement TypedMemoryGrid (full + lightweight) in memory_types.py
2. Implement TypeSpecializationLoss in losses.py
3. Unit tests for routing, output shapes, loss computation
4. Wire into CubeLMv2Module
5. Integration test: all three features together
6. Commit: "feat: typed memory grids with learned routing"
```

### Phase 5: Integration & Training (Day 5-6)

```
1. Update SphereLMModel to use CubeLMv2Module
2. Update training loop with auxiliary losses
3. Update optimizer groups
4. Update logging
5. Full forward+backward test with SphereLMModel
6. Commit: "feat: integrate CubeLM v2 into SphereLM training"
```

### Phase 6: Validation (Day 7+)

```
1. Train for 10K steps
2. Run topology validation
3. Run iterative retrieval diagnostics
4. Run memory type routing analysis
5. Compare to v1 baseline (same compute budget)
6. Document results
7. Commit: "docs: v2 validation results"
```

---

## Summary

| Feature | What It Adds | Params | Complexity |
|---------|-------------|--------|------------|
| Iterative Retrieval | Associative chaining via GRU | +6.3M | Medium |
| Topological Loss | Semantic coordinate structure | +0 | Low |
| Memory Types (lightweight) | Semantic/procedural/episodic routing | +0.3M | Medium |
| **Total** | | **+6.6M** | |

The beauty: **topological loss is free** (no parameters), **iterative retrieval
is one GRU cell**, and **lightweight memory types are just 3 tiny projections
+ a router**. Total overhead: ~6.6M params on a 300M model = **2.2%**.

That's a small price for closing the three biggest gaps between CubeLM and
human memory retrieval. 🧠
