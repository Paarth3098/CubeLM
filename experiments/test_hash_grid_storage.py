"""
Experiment #5: Can a hash grid's spatial structure store language embeddings?

Test:
1. Load pre-trained GloVe-style embeddings (or create meaningful ones from SVD of co-occurrence)
2. PCA the embeddings down to 3D → each word gets a meaningful 3D coordinate
3. Store the full embeddings in a multi-resolution hash grid at those coordinates
4. Query the grid back and measure reconstruction quality
5. Compare: meaningful PCA coords vs random coords vs shuffled coords

If meaningful coords reconstruct better → spatial structure helps for language.
If no difference → hash grid spatial structure is useless for language.
"""

import sys
import os
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import cosine as cosine_dist

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cubelm.hash_grid import MultiResHashGrid
from cubelm.config import CubeLMv2Config

np.random.seed(42)
torch.manual_seed(42)

print("=" * 70)
print("  EXPERIMENT #5: Hash Grid Spatial Structure for Language")
print("=" * 70)

# ─── Step 1: Create meaningful word embeddings ───
print("\n📚 Step 1: Building word embeddings from 20 Newsgroups...")

# Use 20 newsgroups → TF-IDF → SVD to get word embeddings
# This gives us real semantic structure without downloading GloVe
categories = ['sci.med', 'sci.space', 'rec.sport.baseball', 'rec.autos',
              'comp.graphics', 'talk.politics.misc', 'soc.religion.christian']
newsgroups = fetch_20newsgroups(subset='train', categories=categories,
                                remove=('headers', 'footers', 'signatures'))

vectorizer = TfidfVectorizer(max_features=10000, min_df=5, max_df=0.8, 
                              stop_words='english')
tfidf = vectorizer.fit_transform(newsgroups.data)

# SVD on term-document matrix → word embeddings (300-dim)
EMBED_DIM = 300
svd = TruncatedSVD(n_components=EMBED_DIM, random_state=42)
doc_embeddings = svd.fit_transform(tfidf)

# Word embeddings = V^T (right singular vectors scaled by singular values)
word_embeddings = svd.components_.T * svd.singular_values_  # (10000, 300)
vocab = vectorizer.get_feature_names_out()

print(f"  Vocabulary size: {len(vocab)}")
print(f"  Embedding dim: {EMBED_DIM}")
print(f"  Sample words: {list(vocab[:10])}")

# Verify semantic structure exists
def find_nearest(word, embeddings, vocab, top_k=5):
    if word not in vocab:
        return []
    idx = list(vocab).index(word)
    vec = embeddings[idx]
    # Cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    vec_normed = vec / (np.linalg.norm(vec) + 1e-8)
    sims = normed @ vec_normed
    top_indices = np.argsort(-sims)[:top_k+1]
    return [(vocab[i], sims[i]) for i in top_indices if vocab[i] != word][:top_k]

print("\n  Semantic structure check:")
for test_word in ['space', 'medical', 'baseball', 'computer', 'god']:
    if test_word in vocab:
        neighbors = find_nearest(test_word, word_embeddings, vocab)
        neighbor_str = ', '.join([f"{w}({s:.2f})" for w, s in neighbors[:3]])
        print(f"    '{test_word}' → {neighbor_str}")

# ─── Step 2: PCA to 3D ───
print("\n📐 Step 2: PCA embedding space → 3D coordinates...")

pca = PCA(n_components=3, random_state=42)
coords_3d = pca.fit_transform(word_embeddings)  # (10000, 3)
variance_explained = pca.explained_variance_ratio_.sum()
print(f"  Variance explained by 3D: {variance_explained:.1%}")

# Normalize to [0, 1]
coords_min = coords_3d.min(axis=0)
coords_max = coords_3d.max(axis=0)
coords_3d_norm = (coords_3d - coords_min) / (coords_max - coords_min + 1e-8)

# Also create random coordinates for comparison
coords_random = np.random.rand(len(vocab), 3).astype(np.float32)

# And shuffled coordinates (same distribution, broken word-coord mapping)
shuffle_idx = np.random.permutation(len(vocab))
coords_shuffled = coords_3d_norm[shuffle_idx]

print(f"  Coord ranges: [{coords_3d_norm.min():.3f}, {coords_3d_norm.max():.3f}]")

# ─── Step 3: Store embeddings in hash grid ───
print("\n💾 Step 3: Training hash grid to store embeddings...")

# Create a hash grid config similar to what CubeLM uses
config = CubeLMv2Config(
    d_model=EMBED_DIM,
    n_levels=8,
    base_resolution=4,
    max_resolution=32,
    log2_hashmap_size=16,  # 2^16 = 65536 entries per level
    d_feature=8,
    modulation_rank=0,  # no modulation for simplicity
    use_per_cell_modulation=False,
    use_film=False,
)

def train_grid_to_store(grid, projection, coords, embeddings, n_steps=2000, lr=1e-3):
    """Train grid to reconstruct embeddings at given coordinates."""
    optimizer = torch.optim.Adam(
        list(grid.parameters()) + list(projection.parameters()), lr=lr
    )
    
    coords_t = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)  # (1, N, 3)
    targets = torch.tensor(embeddings, dtype=torch.float32)  # (N, 300)
    
    # Normalize targets
    target_norms = targets.norm(dim=1, keepdim=True).clamp(min=1e-8)
    targets_normed = targets / target_norms
    
    N = len(embeddings)
    batch_size = 512
    losses = []
    
    for step in range(n_steps):
        # Random batch
        idx = np.random.choice(N, batch_size, replace=False)
        batch_coords = coords_t[:, idx, :]  # (1, batch, 3)
        batch_targets = targets_normed[idx]   # (batch, 300)
        
        features, _ = grid(batch_coords)      # (1, batch, 64)
        reconstructed = projection(features.squeeze(0))  # (batch, 300)
        
        # Cosine similarity loss
        recon_normed = reconstructed / (reconstructed.norm(dim=1, keepdim=True).clamp(min=1e-8))
        loss = 1.0 - (recon_normed * batch_targets).sum(dim=1).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (step + 1) % 500 == 0:
            avg_loss = np.mean(losses[-100:])
            avg_sim = 1.0 - avg_loss
            print(f"    Step {step+1:4d} | Loss: {avg_loss:.4f} | Avg cosine sim: {avg_sim:.4f}")
    
    return losses

def evaluate_reconstruction(grid, projection, coords, embeddings, vocab_list):
    """Evaluate reconstruction quality."""
    coords_t = torch.tensor(coords, dtype=torch.float32).unsqueeze(0)
    targets = torch.tensor(embeddings, dtype=torch.float32)
    target_norms = targets.norm(dim=1, keepdim=True).clamp(min=1e-8)
    targets_normed = targets / target_norms
    
    with torch.no_grad():
        features, _ = grid(coords_t)
        reconstructed = projection(features.squeeze(0))
        recon_normed = reconstructed / (reconstructed.norm(dim=1, keepdim=True).clamp(min=1e-8))
        
        # Per-word cosine similarity
        sims = (recon_normed * targets_normed).sum(dim=1)
    
    sims_np = sims.numpy()
    
    result = {
        'mean_sim': sims_np.mean(),
        'median_sim': np.median(sims_np),
        'std_sim': sims_np.std(),
        'min_sim': sims_np.min(),
        'max_sim': sims_np.max(),
        'pct_above_0.5': (sims_np > 0.5).mean(),
        'pct_above_0.8': (sims_np > 0.8).mean(),
    }
    
    # Check semantic preservation: do nearest neighbors survive reconstruction?
    reconstructed_np = reconstructed.numpy()
    neighbor_preserved = 0
    n_test = min(200, len(vocab_list))
    test_indices = np.random.choice(len(vocab_list), n_test, replace=False)
    
    for idx in test_indices:
        # Original nearest neighbor
        orig_vec = embeddings[idx]
        orig_sims = (embeddings @ orig_vec) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(orig_vec) + 1e-8)
        orig_nn = np.argsort(-orig_sims)[1]  # skip self
        
        # Reconstructed nearest neighbor
        recon_vec = reconstructed_np[idx]
        recon_sims = (reconstructed_np @ recon_vec) / (np.linalg.norm(reconstructed_np, axis=1) * np.linalg.norm(recon_vec) + 1e-8)
        recon_nn = np.argsort(-recon_sims)[1]
        
        if orig_nn == recon_nn:
            neighbor_preserved += 1
    
    result['neighbor_preservation'] = neighbor_preserved / n_test
    
    return result

# ─── Run 3 experiments ───

total_feature_dim = config.n_levels * config.d_feature  # 8 * 8 = 64

print("\n🔬 Experiment A: MEANINGFUL coordinates (PCA)")
grid_meaningful = MultiResHashGrid(config)
proj_meaningful = nn.Linear(total_feature_dim, EMBED_DIM)
train_grid_to_store(grid_meaningful, proj_meaningful, coords_3d_norm, word_embeddings)

print("\n🔬 Experiment B: RANDOM coordinates")
grid_random = MultiResHashGrid(config)
proj_random = nn.Linear(total_feature_dim, EMBED_DIM)
train_grid_to_store(grid_random, proj_random, coords_random, word_embeddings)

print("\n🔬 Experiment C: SHUFFLED coordinates (same distribution, wrong mapping)")
grid_shuffled = MultiResHashGrid(config)
proj_shuffled = nn.Linear(total_feature_dim, EMBED_DIM)
train_grid_to_store(grid_shuffled, proj_shuffled, coords_shuffled, word_embeddings)

# ─── Step 4: Evaluate ───
print("\n" + "=" * 70)
print("  RESULTS")
print("=" * 70)

results = {}
for name, grid, proj, coords in [
    ("A: PCA (meaningful)", grid_meaningful, proj_meaningful, coords_3d_norm),
    ("B: Random coords", grid_random, proj_random, coords_random),
    ("C: Shuffled coords", grid_shuffled, proj_shuffled, coords_shuffled),
]:
    r = evaluate_reconstruction(grid, proj, coords, word_embeddings, vocab)
    results[name] = r
    print(f"\n  {name}:")
    print(f"    Mean cosine similarity:    {r['mean_sim']:.4f}")
    print(f"    Median cosine similarity:  {r['median_sim']:.4f}")
    print(f"    Std:                       {r['std_sim']:.4f}")
    print(f"    % words with sim > 0.5:    {r['pct_above_0.5']:.1%}")
    print(f"    % words with sim > 0.8:    {r['pct_above_0.8']:.1%}")
    print(f"    Neighbor preservation:     {r['neighbor_preservation']:.1%}")

# ─── Step 5: Verdict ───
print("\n" + "=" * 70)
print("  VERDICT")
print("=" * 70)

pca_sim = results["A: PCA (meaningful)"]['mean_sim']
rand_sim = results["B: Random coords"]['mean_sim']
shuf_sim = results["C: Shuffled coords"]['mean_sim']

pca_nn = results["A: PCA (meaningful)"]['neighbor_preservation']
rand_nn = results["B: Random coords"]['neighbor_preservation']
shuf_nn = results["C: Shuffled coords"]['neighbor_preservation']

print(f"\n  Mean cosine similarity:")
print(f"    PCA coords:      {pca_sim:.4f}")
print(f"    Random coords:   {rand_sim:.4f}")
print(f"    Shuffled coords: {shuf_sim:.4f}")
print(f"    PCA advantage:   {(pca_sim - rand_sim):.4f} ({(pca_sim-rand_sim)/rand_sim*100:+.1f}%)")

print(f"\n  Nearest neighbor preservation:")
print(f"    PCA coords:      {pca_nn:.1%}")
print(f"    Random coords:   {rand_nn:.1%}")
print(f"    Shuffled coords: {shuf_nn:.1%}")

if pca_sim > rand_sim + 0.05:
    print("\n  ✅ POSITIVE: Meaningful coordinates significantly help hash grid storage.")
    print("     Spatial structure IS useful for language embeddings.")
elif pca_sim > rand_sim + 0.01:
    print("\n  🟡 MARGINAL: Small advantage for meaningful coordinates.")
    print("     Spatial structure helps slightly but hash grid is robust to coord choice.")
else:
    print("\n  ❌ NEGATIVE: No meaningful advantage from PCA coordinates.")
    print("     Hash grid doesn't benefit from spatial structure for language.")

print("\n" + "=" * 70)
