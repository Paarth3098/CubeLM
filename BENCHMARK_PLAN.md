# CubeLM v2: Benchmark Plan

> What to measure, why, and how — sized for an 8GB RTX 3060 Ti.

---

## Overview

We have **three novel features** to validate. Each needs its own
evidence that it contributes value, plus we need overall LM quality
benchmarks to make sure we didn't break anything.

```
┌─────────────────────────────────────────────────────────────┐
│                    BENCHMARK LAYERS                         │
├─────────────────────────────────────────────────────────────┤
│  Layer 1: Ablation Study (does each feature help?)          │
│  Layer 2: Architecture Diagnostics (is it working right?)   │
│  Layer 3: Standard LM Benchmarks (overall quality)          │
│  Layer 4: Memory-Specific Tasks (where CubeLM shines)       │
│  Layer 5: Efficiency Benchmarks (cost of the features)      │
└─────────────────────────────────────────────────────────────┘
```

---

## Layer 1: Ablation Study (Most Important)

### Why

This is the single most important benchmark. If you can't show that
each feature improves over the baseline, the feature shouldn't exist.

### What to Run

Train **5 model variants** on the same data, same hyperparameters,
same compute budget. Only toggle the features:

| Variant | Iterative | Topo Loss | Types | Purpose |
|---------|-----------|-----------|-------|---------|
| A: Baseline (v1) | ❌ | ❌ | ❌ | What we had before |
| B: +Iterative | ✅ | ❌ | ❌ | Does GRU chaining help? |
| C: +Topo | ❌ | ✅ | ❌ | Does coord structure help? |
| D: +Types | ❌ | ❌ | ✅ | Does routing help? |
| E: Full v2 | ✅ | ✅ | ✅ | Everything together |

### What to Measure

- **Validation perplexity** (primary metric)
- **Convergence speed** (steps to reach perplexity X)
- **Final loss** at fixed step count

### Expected Outcomes

```
If working correctly:
  E (full) < B ≈ C ≈ D < A (baseline)

If a feature hurts:
  variant with feature > A (baseline)  →  remove it!

If features don't stack:
  E ≈ best individual  →  features are redundant
```

### 3060 Ti Config

```python
# Ablation config: fits 8GB with room to spare
# ~15M total params (4-layer transformer + CubeLM)
ABLATION_CONFIG = dict(
    d_model=256,
    n_layers=4,        # 2 early + 2 late
    n_heads=4,
    vocab_size=32000,  # use a real tokenizer
    seq_len=256,
    batch_size=8,
    gradient_accumulation=4,  # effective batch = 32
    total_steps=10_000,
    eval_every=500,
    # CubeLM
    n_levels=4,
    log2_hashmap_size=14,
    K_per_step=3,
    n_retrieval_steps=3,
    memory_type_mode='lightweight',
)
# Estimated time per variant: ~2-3 hours on 3060 Ti
# Total ablation: ~12-15 hours (run overnight)
```

### Dataset for Ablation

- **WikiText-103** (small, standard, well-understood)
- OR **TinyStories** (good for small models, shows memory effects)
- OR a subset of **The Pile** (first 100M tokens)

---

## Layer 2: Architecture Diagnostics

### 2.1 Iterative Retrieval Diagnostics

**Q: Does each step retrieve DIFFERENT information?**

```python
def benchmark_step_diversity(model, dataloader, n_batches=100):
    """Measure how much coordinates diverge across retrieval steps."""
    step_coord_distances = []  # L2 between step i and step i+1 coords
    step_token_similarities = []  # cosine sim between step i and step i+1 tokens

    for batch in dataloader[:n_batches]:
        result = model.cube(pooled)
        K = config.K_per_step

        for i in range(config.n_retrieval_steps - 1):
            c_i = result.all_centers[:, i*K:(i+1)*K, :]
            c_next = result.all_centers[:, (i+1)*K:(i+2)*K, :]
            step_coord_distances.append(
                (c_i - c_next).norm(dim=-1).mean().item()
            )

            t_i = result.tokens[:, i*K:(i+1)*K, :]
            t_next = result.tokens[:, (i+1)*K:(i+2)*K, :]
            cos_sim = F.cosine_similarity(
                t_i.mean(dim=1), t_next.mean(dim=1), dim=-1
            ).mean().item()
            step_token_similarities.append(cos_sim)

    print(f"Avg step-to-step coord distance: {mean(step_coord_distances):.4f}")
    print(f"Avg step-to-step token cosine sim: {mean(step_token_similarities):.4f}")

    # PASS: coord_distance > 0.05 AND token_sim < 0.95
    # FAIL: coord_distance ≈ 0 (steps are redundant)
    # FAIL: token_sim ≈ 1.0 (steps retrieve the same thing)
```

**Q: Does the GRU actually change its mind?**

```python
def benchmark_gru_utilization(model, dataloader, n_batches=100):
    """Measure how much the GRU gate values vary across steps."""
    # Hook into GRU to capture gate activations
    gate_values = []

    def hook(module, input, output):
        # GRUCell: output = new_hidden
        # We can measure how different output is from input[1] (old hidden)
        new_h, old_h = output, input[1]
        change = (new_h - old_h).abs().mean().item()
        gate_values.append(change)

    handle = model.cube.controller.context_gru.register_forward_hook(hook)
    for batch in dataloader[:n_batches]:
        model.cube(batch['pooled'])
    handle.remove()

    print(f"Avg GRU context change per step: {mean(gate_values):.4f}")
    # PASS: > 0.01 (GRU is actively updating)
    # FAIL: ≈ 0 (GRU is pass-through, not learning)
```

### 2.2 Topological Loss Diagnostics

**Q: Do similar inputs cluster in coordinate space?**

```python
def benchmark_topology(model, labeled_dataset, n_samples=1000):
    """Measure intra-cluster vs inter-cluster coordinate distance.

    Uses a labeled dataset (e.g., topic-labeled text) to check if
    same-topic inputs map to nearby coordinates.
    """
    coords_by_label = defaultdict(list)

    for text, label in labeled_dataset[:n_samples]:
        pooled = model.encode(text)
        result = model.cube(pooled)
        coord_mean = result.all_centers.mean(dim=1).cpu()  # (3,)
        coords_by_label[label].append(coord_mean)

    # Intra-cluster: avg distance between same-label samples
    intra_dists = []
    for label, coords in coords_by_label.items():
        if len(coords) < 2:
            continue
        stacked = torch.stack(coords)
        dists = torch.cdist(stacked, stacked)
        mask = ~torch.eye(len(coords), dtype=torch.bool)
        intra_dists.append(dists[mask].mean().item())

    # Inter-cluster: avg distance between different-label samples
    labels = list(coords_by_label.keys())
    inter_dists = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            ci = torch.stack(coords_by_label[labels[i]])
            cj = torch.stack(coords_by_label[labels[j]])
            inter_dists.append(torch.cdist(ci, cj).mean().item())

    ratio = mean(inter_dists) / (mean(intra_dists) + 1e-8)
    print(f"Intra-cluster distance: {mean(intra_dists):.4f}")
    print(f"Inter-cluster distance: {mean(inter_dists):.4f}")
    print(f"Separation ratio: {ratio:.2f}x")

    # PASS: ratio > 1.5 (clusters are well-separated)
    # MARGINAL: ratio 1.0 - 1.5 (some structure)
    # FAIL: ratio ≈ 1.0 (no topological structure)
```

**Datasets for topology testing:**
- **AG News** (4 categories: World, Sports, Business, Sci/Tech)
- **20 Newsgroups** (20 topic categories)
- **DBpedia** (14 ontology classes)

### 2.3 Memory Type Diagnostics

**Q: Does the router use all types, or collapse to one?**

```python
def benchmark_type_routing(model, dataloader, n_batches=200):
    """Measure routing distribution and per-input-type routing patterns."""
    all_weights = []

    for batch in dataloader[:n_batches]:
        result = model.cube(batch['pooled'])
        if result.type_weights is not None:
            all_weights.append(result.type_weights.detach().cpu())

    weights = torch.cat(all_weights, dim=0)  # (N, 3)

    # Overall distribution
    avg = weights.mean(dim=0)
    entropy = -(avg * torch.log(avg + 1e-8)).sum().item()
    max_entropy = math.log(weights.shape[1])  # ln(3) ≈ 1.099

    print(f"Avg type weights: {avg.tolist()}")
    print(f"  Semantic:   {avg[0]:.3f}")
    print(f"  Procedural: {avg[1]:.3f}")
    print(f"  Episodic:   {avg[2]:.3f}")
    print(f"Entropy: {entropy:.3f} / {max_entropy:.3f}")
    print(f"Utilization: {entropy/max_entropy*100:.1f}%")

    # PASS: utilization > 60% (all types used)
    # MARGINAL: 30-60% (some types underused)
    # FAIL: < 30% (collapsed to one type)
```

**Q: Do different input categories route differently?**

```python
def benchmark_type_routing_by_category(model, labeled_dataset):
    """Check if code routes more to procedural, prose to semantic, etc."""
    weights_by_label = defaultdict(list)

    for text, label in labeled_dataset:
        pooled = model.encode(text)
        result = model.cube(pooled)
        if result.type_weights is not None:
            weights_by_label[label].append(
                result.type_weights.detach().cpu().squeeze()
            )

    for label in sorted(weights_by_label):
        avg = torch.stack(weights_by_label[label]).mean(dim=0)
        dominant = ['semantic', 'procedural', 'episodic'][avg.argmax()]
        print(f"  {label:20s} → sem={avg[0]:.3f}  proc={avg[1]:.3f}  "
              f"epi={avg[2]:.3f}  (dominant: {dominant})")

    # IDEAL: code → procedural, facts → semantic, examples → episodic
    # ACCEPTABLE: any consistent differentiation
    # FAIL: all categories route identically
```

**Datasets for type routing:**
- **Mixed corpus:** combine code (CodeSearchNet), prose (WikiText),
  QA pairs (SQuAD) — each should route differently
- **The Stack** subsets for procedural
- **Wikipedia** for semantic

---

## Layer 3: Standard LM Benchmarks

### 3.1 Perplexity (Primary)

| Dataset | Why | 3060 Ti Feasible? |
|---------|-----|-------------------|
| WikiText-2 | Standard, small | ✅ trivial |
| WikiText-103 | Standard, medium | ✅ easy |
| LAMBADA | Tests long-range prediction | ✅ easy |
| Penn Treebank | Classic baseline | ✅ trivial |

```python
def benchmark_perplexity(model, tokenizer, dataset, seq_len=256):
    """Standard perplexity on a test set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            logits, _ = model(batch['input_ids'])
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab_size),
                batch['input_ids'][:, 1:].reshape(-1),
                reduction='sum',
            )
            total_loss += loss.item()
            total_tokens += batch['input_ids'][:, 1:].numel()

    ppl = math.exp(total_loss / total_tokens)
    print(f"Perplexity: {ppl:.2f}")
    return ppl
```

### 3.2 Downstream Tasks (If Model Is Big Enough)

These only make sense if training a 300M+ model. For the 15M
ablation model, perplexity is sufficient.

| Task | What It Tests | Relevant To |
|------|--------------|-------------|
| HellaSwag | Commonsense reasoning | Memory retrieval |
| ARC-Easy | Science QA | Factual memory |
| PIQA | Physical intuition | Procedural memory |
| WinoGrande | Coreference | Contextual memory |

Use **lm-evaluation-harness** for standardized evaluation:
```bash
pip install lm-eval
lm_eval --model hf --model_args pretrained=./checkpoint \
    --tasks hellaswag,arc_easy,piqa,winogrande \
    --batch_size 4
```

---

## Layer 4: Memory-Specific Tasks

These are the benchmarks where CubeLM *should* shine vs a vanilla
transformer. If it doesn't win here, the architecture isn't working.

### 4.1 Few-Shot In-Context Learning

**Why:** Memory-augmented models should be better at learning from
examples in context. The cube stores patterns from training that
help generalize from few examples.

```python
def benchmark_few_shot(model, task_dataset, k_shots=[0, 1, 5, 10]):
    """Measure accuracy improvement with more in-context examples."""
    for k in k_shots:
        correct = 0
        total = 0
        for example in task_dataset:
            prompt = build_few_shot_prompt(example, k=k)
            prediction = model.generate(prompt)
            if prediction == example['answer']:
                correct += 1
            total += 1
        print(f"  {k}-shot accuracy: {correct/total:.3f}")

    # CubeLM should show steeper improvement with k
    # because iterative retrieval chains relevant memories
```

### 4.2 Knowledge Probing (LAMA)

**Why:** Tests whether the hash grid actually stores factual knowledge
that can be retrieved via coordinate lookup.

```
"The capital of France is ___"  →  should retrieve from semantic memory
"To sort a list in Python, use ___"  →  should retrieve from procedural
```

| Probe | What It Tests |
|-------|---------------|
| LAMA-TREx | Factual relations (born-in, capital-of) |
| LAMA-Google-RE | Google relation extraction |
| LAMA-SQuAD | Question answering facts |

### 4.3 Long-Range Dependency

**Why:** Iterative retrieval should help with tasks where early
context informs later predictions. Step 1 retrieves the topic,
step 2 retrieves relevant details, step 3 retrieves specific facts.

```python
def benchmark_long_range(model, dataset, context_lengths=[64, 128, 256, 512]):
    """Perplexity as a function of how far back the model needs to look."""
    for ctx_len in context_lengths:
        ppl = compute_perplexity(model, dataset, seq_len=ctx_len)
        print(f"  ctx={ctx_len}: ppl={ppl:.2f}")

    # CubeLM should degrade less with longer context
    # because the cube memory supplements the context window
```

### 4.4 Retrieval Probing (Custom)

**Why:** Directly tests whether the model retrieves useful coordinates.
Inject known facts into the hash grid, then test if the model can
retrieve them.

```python
def benchmark_retrieval_accuracy(model, fact_pairs):
    """Given (query, expected_coord_region), check if the model
    predicts coordinates in the expected region.

    Only meaningful AFTER topology is validated (Layer 2.2).
    """
    for query, expected_region in fact_pairs:
        pooled = model.encode(query)
        result = model.cube(pooled)
        coord_mean = result.all_centers.mean(dim=1)  # (1, 3)
        distance = (coord_mean - expected_region).norm()
        # Lower = better retrieval
```

---

## Layer 5: Efficiency Benchmarks

### 5.1 Throughput

```python
def benchmark_throughput(model, config, device, n_warmup=10, n_measure=100):
    """Tokens per second for forward pass."""
    model.eval()
    input_ids = torch.randint(0, 32000, (config.batch_size, config.seq_len), device=device)

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            model(input_ids)
    torch.cuda.synchronize()

    # Measure
    start = time.perf_counter()
    for _ in range(n_measure):
        with torch.no_grad():
            model(input_ids)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    total_tokens = config.batch_size * config.seq_len * n_measure
    tokens_per_sec = total_tokens / elapsed
    print(f"Throughput: {tokens_per_sec:.0f} tokens/sec")
    print(f"Latency: {elapsed/n_measure*1000:.1f} ms/batch")

    # Compare: v1 vs v2 to measure overhead of iterative retrieval
```

### 5.2 Memory Usage

```python
def benchmark_vram(model, config, device):
    """Actual GPU memory consumption."""
    torch.cuda.reset_peak_memory_stats(device)
    input_ids = torch.randint(0, 32000, (config.batch_size, config.seq_len), device=device)

    # Forward + backward
    logits, result = model(input_ids)
    loss = logits.sum()
    loss.backward()

    peak_mb = torch.cuda.max_memory_allocated(device) / 1e6
    print(f"Peak VRAM: {peak_mb:.0f} MB / 8192 MB")
    print(f"Utilization: {peak_mb/8192*100:.1f}%")
```

### 5.3 Overhead of Each Feature

| Metric | Baseline | +Iter | +Topo | +Types | Full |
|--------|----------|-------|-------|--------|------|
| Forward ms/batch | ? | ? | ? | ? | ? |
| Backward ms/batch | ? | ? | ? | ? | ? |
| Peak VRAM (MB) | ? | ? | ? | ? | ? |
| Params (M) | ? | ? | ? | ? | ? |

Topological loss should add ~0 overhead (only computed during training).
Iterative retrieval should be ~3x the single-shot forward (3 steps).
Types should add minimal overhead (lightweight mode).

---

## Execution Plan for 3060 Ti

### Phase 1: Quick Diagnostics (1-2 hours)

```bash
# Already done: unit tests + mini training
pytest tests/ -v

# Run architecture diagnostics on the mini-trained model
python benchmarks/run_diagnostics.py --checkpoint mini_train_checkpoint.pt
```

### Phase 2: Ablation Study (overnight, ~15 hours)

```bash
# Train 5 variants on WikiText-103 or TinyStories
for variant in baseline iterative topo types full; do
    python benchmarks/train_ablation.py --variant $variant \
        --steps 10000 --eval-every 500 \
        --dataset wikitext-103 \
        --save-dir checkpoints/ablation/$variant
done

# Compare results
python benchmarks/compare_ablations.py --dir checkpoints/ablation/
```

### Phase 3: Standard Benchmarks (2-3 hours)

```bash
# Perplexity on standard datasets
python benchmarks/eval_perplexity.py --checkpoint checkpoints/ablation/full \
    --datasets wikitext2,lambada,ptb

# Throughput + VRAM
python benchmarks/eval_efficiency.py --checkpoint checkpoints/ablation/full
```

### Phase 4: Memory-Specific Tasks (3-4 hours)

```bash
# Topology validation (needs labeled data)
python benchmarks/eval_topology.py --checkpoint checkpoints/ablation/full \
    --dataset ag_news

# Type routing analysis
python benchmarks/eval_type_routing.py --checkpoint checkpoints/ablation/full \
    --datasets wikitext,code,qa

# Long-range dependency
python benchmarks/eval_long_range.py --checkpoint checkpoints/ablation/full
```

---

## Success Criteria

### Must-Pass (Architecture is valid)

| Benchmark | Criterion |
|-----------|-----------|
| Ablation: Full v2 vs Baseline | Perplexity improves ≥ 2% |
| Step diversity | Coord distance > 0.05 between steps |
| Topology ratio | Inter/intra cluster > 1.3x |
| Type utilization | Entropy > 50% of max |
| Throughput overhead | < 3x slower than baseline |

### Nice-to-Have (Architecture is compelling)

| Benchmark | Criterion |
|-----------|-----------|
| Each feature individually helps | Each variant < baseline |
| Features stack | Full < best individual |
| Type routing is meaningful | Different categories route differently |
| Long-range improves | Perplexity gap narrows with longer context |
| VRAM fits 8GB | Peak < 7GB with batch=4, seq=256 |

### Red Flags (Something is wrong)

| Signal | Likely Cause |
|--------|--------------|
| Full v2 worse than baseline | Features conflicting or LR too high |
| Steps produce identical coords | GRU not learning, LR too low |
| Type entropy → 0 | Diversity loss weight too low |
| Topo ratio ≈ 1.0 | Topo loss weight too low or warmup too long |
| > 5x throughput overhead | Too many retrieval steps |

---

## Datasets Summary

| Dataset | Size | Use For | 3060 Ti? |
|---------|------|---------|----------|
| WikiText-2 | 2M tokens | Quick perplexity | ✅ |
| WikiText-103 | 103M tokens | Ablation training | ✅ |
| TinyStories | 470M tokens | Small model training | ✅ |
| AG News | 120K samples | Topology validation | ✅ |
| 20 Newsgroups | 18K samples | Topology validation | ✅ |
| LAMBADA | 10K samples | Long-range prediction | ✅ |
| CodeSearchNet | 2M functions | Type routing (code) | ✅ subset |
| SQuAD | 100K QA pairs | Type routing (episodic) | ✅ |
| LAMA | 50K probes | Knowledge probing | ✅ |

All datasets fit comfortably in RAM + VRAM on the 3060 Ti.
