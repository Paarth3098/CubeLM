"""
Test 3: Memory Types
====================
Verifies routing, output shapes, and specialization loss for
both full and lightweight typed memory modes.
"""

import pytest
import torch

from cubelm.config import CubeLMv2Config
from cubelm.memory_types import TypedMemoryGrid, LightweightTypedMemory
from cubelm.losses import TypeSpecializationLoss
from cubelm import CubeLMv2Module

from tests.conftest import TINY_CONFIG


def _make_full_config():
    """Tiny config but with full typed memory."""
    cfg = CubeLMv2Config(
        d_model=128, n_levels=4, base_resolution=4, max_resolution=32,
        log2_hashmap_size=10, d_feature=4, modulation_rank=8,
        use_memory_types=True, n_memory_types=3,
        memory_type_mode='full',
        use_iterative_retrieval=True, n_retrieval_steps=2, K_per_step=2,
    )
    return cfg


class TestRouterWeights:

    def test_weights_sum_to_one(self, device):
        grid = LightweightTypedMemory(TINY_CONFIG).to(device)
        coords = torch.rand(4, 27, 3, device=device)
        query = torch.randn(4, TINY_CONFIG.d_model, device=device)
        _, _, type_weights, _ = grid(coords, query)

        sums = type_weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_weights_shape(self, device):
        grid = LightweightTypedMemory(TINY_CONFIG).to(device)
        coords = torch.rand(4, 27, 3, device=device)
        query = torch.randn(4, TINY_CONFIG.d_model, device=device)
        _, _, type_weights, _ = grid(coords, query)

        assert type_weights.shape == (4, TINY_CONFIG.n_memory_types)

    def test_different_inputs_different_routing(self, device):
        """Different queries should produce different type weights."""
        grid = LightweightTypedMemory(TINY_CONFIG).to(device)
        coords = torch.rand(1, 27, 3, device=device)

        q1 = torch.randn(1, TINY_CONFIG.d_model, device=device)
        q2 = torch.randn(1, TINY_CONFIG.d_model, device=device) * 5  # very different

        _, _, w1, _ = grid(coords, q1)
        _, _, w2, _ = grid(coords, q2)

        diff = (w1 - w2).abs().sum().item()
        assert diff > 1e-4, "Different inputs should route differently"


class TestOutputShapes:

    @pytest.mark.parametrize("mode", ['lightweight', 'full'])
    def test_feature_shape(self, device, mode):
        if mode == 'full':
            cfg = _make_full_config()
        else:
            cfg = TINY_CONFIG

        if mode == 'full':
            grid = TypedMemoryGrid(cfg).to(device)
        else:
            grid = LightweightTypedMemory(cfg).to(device)

        coords = torch.rand(4, 27, 3, device=device)
        query = torch.randn(4, cfg.d_model, device=device)
        features, _, type_weights, per_type = grid(coords, query)

        expected_feat_dim = cfg.n_levels * cfg.d_feature
        assert features.shape == (4, 27, expected_feat_dim)
        assert len(per_type) == cfg.n_memory_types
        for pt in per_type:
            assert pt.shape == (4, 27, expected_feat_dim)

    def test_full_and_lightweight_same_output_shape(self, device):
        """Both modes must produce the same output shape."""
        cfg_full = _make_full_config()
        cfg_light = CubeLMv2Config(
            d_model=128, n_levels=4, base_resolution=4, max_resolution=32,
            log2_hashmap_size=10, d_feature=4, modulation_rank=8,
            use_memory_types=True, n_memory_types=3,
            memory_type_mode='lightweight',
            use_iterative_retrieval=True, n_retrieval_steps=2, K_per_step=2,
        )

        full = TypedMemoryGrid(cfg_full).to(device)
        light = LightweightTypedMemory(cfg_light).to(device)

        coords = torch.rand(4, 27, 3, device=device)
        q = torch.randn(4, 128, device=device)

        f_full, _, _, _ = full(coords, q)
        f_light, _, _, _ = light(coords, q)

        assert f_full.shape == f_light.shape


class TestTypeSpecializationLoss:

    def test_identical_types_high_loss(self):
        """If all types produce identical output, loss should be high."""
        loss_fn = TypeSpecializationLoss()
        feat = torch.randn(4, 27, 16)
        # All 3 types produce the SAME thing
        per_type = [feat, feat, feat]
        loss = loss_fn(per_type)
        # Cosine similarity of identical vectors = 1.0
        assert loss.item() > 0.9

    def test_orthogonal_types_low_loss(self):
        """If types produce orthogonal output, loss should be near 0."""
        loss_fn = TypeSpecializationLoss()
        torch.manual_seed(42)
        # Create approximately orthogonal features
        f1 = torch.zeros(4, 27, 16)
        f2 = torch.zeros(4, 27, 16)
        f3 = torch.zeros(4, 27, 16)
        f1[..., :5] = 1.0
        f2[..., 5:10] = 1.0
        f3[..., 10:15] = 1.0
        per_type = [f1, f2, f3]
        loss = loss_fn(per_type)
        assert loss.item() < 0.1

    def test_single_type_returns_zero(self):
        loss_fn = TypeSpecializationLoss()
        feat = torch.randn(4, 27, 16)
        loss = loss_fn([feat])
        assert loss.item() == 0.0
