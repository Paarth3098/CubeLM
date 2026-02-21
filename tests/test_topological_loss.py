"""
Test 2: Topological Loss
========================
Verifies that the loss correctly penalizes semantically similar inputs
with far-apart coordinates, and rewards nearby coordinates.
"""

import pytest
import torch

from cubelm.losses import TopologicalLoss


class TestTopologicalLossEdgeCases:

    def test_batch_size_one_returns_zero(self):
        loss_fn = TopologicalLoss()
        emb = torch.randn(1, 128)
        coords = torch.randn(1, 6, 3)
        loss = loss_fn(emb, coords)
        assert loss.item() == 0.0

    def test_identical_inputs_low_loss(self):
        """Identical embeddings + identical coords -> loss ~ 0."""
        loss_fn = TopologicalLoss()
        emb = torch.randn(1, 128).expand(4, -1)  # 4 identical embeddings
        coords = torch.randn(1, 6, 3).expand(4, -1, -1)  # 4 identical coords
        loss = loss_fn(emb, coords)
        # sim_matrix = all 1s, target = all 0s, dist = all 0s -> loss ~ 0
        assert loss.item() < 0.01


class TestTopologicalLossDirectionality:
    """The loss must have the right gradient direction."""

    def test_penalizes_similar_far_apart(self):
        """Similar embeddings with far-apart coordinates -> high loss."""
        loss_fn = TopologicalLoss()
        torch.manual_seed(42)

        # Similar embeddings (pointing roughly the same direction)
        base = torch.randn(1, 128)
        emb = base + torch.randn(4, 128) * 0.01  # very similar

        # Far-apart coordinates
        coords_far = torch.tensor([
            [[0.1, 0.1, 0.1]] * 6,
            [[0.9, 0.9, 0.9]] * 6,
            [[0.1, 0.9, 0.1]] * 6,
            [[0.9, 0.1, 0.9]] * 6,
        ], dtype=torch.float32)

        # Close coordinates
        coords_near = torch.tensor([
            [[0.5, 0.5, 0.5]] * 6,
            [[0.51, 0.51, 0.51]] * 6,
            [[0.49, 0.49, 0.49]] * 6,
            [[0.50, 0.50, 0.50]] * 6,
        ], dtype=torch.float32)

        loss_far = loss_fn(emb, coords_far)
        loss_near = loss_fn(emb, coords_near)

        assert loss_far > loss_near, (
            f"Similar inputs far apart should have higher loss: "
            f"far={loss_far.item():.4f} vs near={loss_near.item():.4f}"
        )

    def test_no_gradient_into_embeddings(self):
        """Gradients should NOT flow into embeddings (detached in loss)."""
        loss_fn = TopologicalLoss()
        emb = torch.randn(4, 128, requires_grad=True)
        coords = torch.randn(4, 6, 3, requires_grad=True)

        loss = loss_fn(emb, coords)
        loss.backward()

        # Coords should get gradient (that's the point)
        assert coords.grad is not None
        assert coords.grad.abs().sum() > 0

        # Embeddings should NOT get gradient (sim_matrix is detached)
        # Actually emb goes througnormalize which is differentiable,
        # but the target is detached. The dist_norm side doesn't involve emb.
        # So emb.grad should be None or zero.
        if emb.grad is not None:
            assert emb.grad.abs().sum() == 0.0, "Gradient leaked into embeddings"

    def test_gradient_pushes_coords_together(self):
        """For similar (but not identical) embeddings with far coords, loss should be > 0."""
        loss_fn = TopologicalLoss()
        torch.manual_seed(123)

        # Similar but NOT identical embeddings (small noise)
        base = torch.randn(1, 128)
        emb = base + torch.randn(4, 128) * 0.1

        # Far-apart coordinates
        coords = torch.tensor([
            [[0.1, 0.1, 0.1]] * 6,
            [[0.9, 0.9, 0.9]] * 6,
            [[0.1, 0.9, 0.1]] * 6,
            [[0.9, 0.1, 0.9]] * 6,
        ], dtype=torch.float32, requires_grad=True)

        loss = loss_fn(emb, coords)
        loss.backward()

        # Loss should be non-trivial (similar inputs mapped far apart)
        assert loss.item() > 0.01, f"Loss too low: {loss.item()}"
        # Gradient should flow into coords
        assert coords.grad is not None
        assert coords.grad.abs().mean() > 1e-8
