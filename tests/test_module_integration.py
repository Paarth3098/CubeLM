"""
Test 4: CubeLMv2Module Integration
==================================
End-to-end tests for the full v2 pipeline:
  pooled -> iterative controller -> typed memory -> tokens + losses

Also tests single-shot (v1-compat) mode and parameter group separation.
"""

import pytest
import torch

from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult
from cubelm.losses import TopologicalLoss, TypeSpecializationLoss

from tests.conftest import TINY_CONFIG, TINY_CONFIG_VANILLA, BATCH_SIZE


class TestCubeLMv2Forward:

    def test_forward_returns_cube_result(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)

        assert isinstance(result, CubeResult)
        assert result.tokens.shape == (BATCH_SIZE, tiny_config.K_max, tiny_config.d_model)
        assert result.k_values.shape == (BATCH_SIZE,)
        assert result.mask.shape == (BATCH_SIZE, tiny_config.K_max)
        assert result.all_centers.shape == (BATCH_SIZE, tiny_config.K_max, 3)

    def test_type_weights_present_when_typed(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)
        assert result.type_weights is not None
        assert result.type_weights.shape == (BATCH_SIZE, tiny_config.n_memory_types)

    def test_type_weights_none_when_untyped(self, vanilla_config, device):
        module = CubeLMv2Module(vanilla_config).to(device)
        pooled = torch.randn(BATCH_SIZE, vanilla_config.d_model, device=device)
        result = module(pooled)
        assert result.type_weights is None


class TestCubeLMv2Backward:

    def test_backward_no_error(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device, requires_grad=True)
        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()  # should not raise

    def test_all_param_groups_get_gradients(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()

        for name, group_fn in [
            ('grid', module.grid_params),
            ('controller', module.controller_params),
            ('gru', module.gru_params),
        ]:
            has_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in group_fn()
            )
            assert has_grad, f"Param group '{name}' got no gradients"


class TestCubeLMv2WithLosses:
    """Test the full training-loop loss computation."""

    def test_topo_loss_backward(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        topo_loss_fn = TopologicalLoss()

        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)

        # Simulate LM loss + topo loss
        lm_loss = result.tokens.sum()  # fake
        topo_loss = topo_loss_fn(pooled, result.all_centers)
        total = lm_loss + 0.01 * topo_loss
        total.backward()  # should not raise

    def test_type_spec_loss_backward(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        spec_loss_fn = TypeSpecializationLoss()

        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)

        lm_loss = result.tokens.sum()
        if result.per_type_features is not None:
            spec_loss = spec_loss_fn(result.per_type_features)
            total = lm_loss + 0.005 * spec_loss
        else:
            total = lm_loss
        total.backward()  # should not raise

    def test_type_diversity_loss(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(BATCH_SIZE, tiny_config.d_model, device=device)
        result = module(pooled)

        if result.type_weights is not None:
            # Entropy of type weights (maximize = use all types)
            tw = result.type_weights
            entropy = -(tw * torch.log(tw + 1e-8)).sum(-1).mean()
            div_loss = -0.005 * entropy
            total = result.tokens.sum() + div_loss
            total.backward()  # should not raise


class TestSingleShotFallback:
    """v1-compat mode: use_iterative_retrieval=False."""

    def test_single_shot_shapes(self, vanilla_config, device):
        module = CubeLMv2Module(vanilla_config).to(device)
        pooled = torch.randn(BATCH_SIZE, vanilla_config.d_model, device=device)
        result = module(pooled)

        assert result.tokens.shape == (BATCH_SIZE, vanilla_config.K_max, vanilla_config.d_model)
        assert result.all_centers.shape == (BATCH_SIZE, vanilla_config.K_per_step, 3)

    def test_single_shot_backward(self, vanilla_config, device):
        module = CubeLMv2Module(vanilla_config).to(device)
        pooled = torch.randn(BATCH_SIZE, vanilla_config.d_model, device=device, requires_grad=True)
        result = module(pooled)
        result.tokens.sum().backward()
        assert pooled.grad is not None


class TestParameterCount:
    """Sanity check that param counts are in the expected ballpark."""

    def test_lightweight_params_reasonable(self, tiny_config):
        module = CubeLMv2Module(tiny_config)
        total = sum(p.numel() for p in module.parameters())
        # Tiny config with d_model=128, log2_hashmap=12 should be < 2M params
        assert total < 2_000_000, f"Unexpected param count: {total}"

    def test_vanilla_fewer_params(self, tiny_config, vanilla_config):
        v2 = CubeLMv2Module(tiny_config)
        v1 = CubeLMv2Module(vanilla_config)
        p_v2 = sum(p.numel() for p in v2.parameters())
        p_v1 = sum(p.numel() for p in v1.parameters())
        # v2 adds GRU + router + type projections, so should be larger
        assert p_v2 > p_v1, f"v2 ({p_v2}) should have more params than v1 ({p_v1})"
