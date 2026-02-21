"""
Auxiliary Losses for CubeLM v2
==============================
TopologicalLoss:        encourages semantically similar inputs to map to nearby 3D coordinates
TypeSpecializationLoss: penalizes memory types that store identical information
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologicalLoss(nn.Module):
    """Encourages semantically similar inputs to map to nearby coordinates.

    Makes the hash grid behave like a semantic atlas: regions of the
    3D coordinate space correspond to regions of meaning.

    Given a batch of B samples:
      1. Compute pairwise cosine similarity of pooled embeddings  -> (B, B)
      2. Compute pairwise L2 distance of average coordinates      -> (B, B)
      3. MSE between normalized distance and inverted similarity

    The sim_matrix is detached so we don't backprop into the embeddings --
    only the coordinate prediction (controller) receives gradients.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        embeddings: torch.Tensor,  # (B, d_model)
        coords: torch.Tensor,      # (B, K_total, 3)
    ) -> torch.Tensor:
        B = embeddings.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=embeddings.device)

        # Semantic similarity: cosine between pooled representations
        emb_norm = F.normalize(embeddings, dim=-1)          # (B, d_model)
        sim_matrix = emb_norm @ emb_norm.T                   # (B, B)

        # Coordinate distance: average center per sample
        coord_summary = coords.mean(dim=1)                   # (B, 3)
        dist_matrix = torch.cdist(coord_summary, coord_summary)  # (B, B)

        # Normalize distance to [0, 1]
        dist_max = dist_matrix.max().clamp(min=1e-8)
        dist_norm = dist_matrix / dist_max

        # Target: similar -> close (0), dissimilar -> far (1)
        # Detach so we don't backprop into embedding network
        target = (1 - sim_matrix).detach()

        # Mask out diagonal (self-similarity = 1, self-distance = 0)
        mask = ~torch.eye(B, dtype=torch.bool, device=embeddings.device)

        loss = F.mse_loss(dist_norm[mask], target[mask])
        return loss


class TypeSpecializationLoss(nn.Module):
    """Penalizes memory type grids that store identical information.

    Computes average cosine similarity between all pairs of memory types.
    High similarity = types collapsed = bad. We minimize this.
    """

    def __init__(self):
        super().__init__()

    def forward(self, type_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            type_features: list of n_types tensors, each (B, N, D_feat)

        Returns:
            loss: scalar, higher when types produce similar outputs
        """
        n_types = len(type_features)
        if n_types < 2:
            return torch.tensor(0.0, device=type_features[0].device)

        loss = torch.tensor(0.0, device=type_features[0].device)
        n_pairs = 0

        for i in range(n_types):
            for j in range(i + 1, n_types):
                # Pool across spatial dims, normalize, measure similarity
                fi = F.normalize(type_features[i].mean(dim=1), dim=-1)  # (B, D_feat)
                fj = F.normalize(type_features[j].mean(dim=1), dim=-1)  # (B, D_feat)
                similarity = (fi * fj).sum(dim=-1).mean()
                loss = loss + similarity
                n_pairs += 1

        return loss / max(n_pairs, 1)
