"""
Test 1: Iterative Controller
============================
Verifies shape correctness, context divergence across steps,
coordinate divergence, and gradient flow through the GRU chain.
"""

import pytest
import torch

from cubelm import CubeLMv2Config, CubeLMv2Module
from cubelm.iterative_controller import IterativeController, IterativeResult
from cubelm.hash_grid import MultiResHashGrid
from cubelm.conditioner import QueryConditioner
from cubelm.extractor import SubCubeExtractor
from cubelm.pooling import CubeLMPooling


class TestIterativeControllerShapes:
    """Output tensor shapes must match config."""

    def test_predict_centers_shape(self, tiny_config, device):
        ctrl = IterativeController(tiny_config).to(device)
        ctx = torch.randn(4, tiny_config.d_model, device=device)
        centers = ctrl.predict_centers(ctx)
        assert centers.shape == (4, tiny_config.K_per_step, 3)

    def test_predict_centers_in_bounds(self, tiny_config, device):
        ctrl = IterativeController(tiny_config).to(device)
        ctx = torch.randn(4, tiny_config.d_model, device=device)
        centers = ctrl.predict_centers(ctx)
        assert centers.min() >= 0.05 - 1e-6
        assert centers.max() <= 0.95 + 1e-6

    def test_predict_k_shape(self, tiny_config, device):
        ctrl = IterativeController(tiny_config).to(device)
        ctx = torch.randn(4, tiny_config.d_model, device=device)
        k = ctrl.predict_k(ctx)
        assert k.shape == (4,)
        assert k.min() >= tiny_config.K_min
        assert k.max() <= tiny_config.K_max

    def test_full_forward_shapes(self, tiny_config, device):
        """IterativeController.forward() produces correct shapes."""
        ctrl = IterativeController(tiny_config).to(device)
        grid = MultiResHashGrid(tiny_config).to(device)
        cond = QueryConditioner(
            tiny_config, grid.total_feature_dim, grid.total_mod_dim
        ).to(device)
        ext = SubCubeExtractor(tiny_config).to(device)
        pool = CubeLMPooling(
            d_input=grid.total_feature_dim,
            d_model=tiny_config.d_model,
            n_points=ext.n_points,
        ).to(device)

        pooled = torch.randn(4, tiny_config.d_model, device=device)

        def extract_fn(centers, context):
            patches = ext(grid, centers, context, cond)
            tokens = pool(patches)
            return tokens, {}

        result = ctrl(pooled, extract_fn)

        K_total = tiny_config.K_per_step * tiny_config.n_retrieval_steps
        assert result.all_tokens.shape == (4, K_total, tiny_config.d_model)
        assert result.all_centers.shape == (4, K_total, 3)
        assert result.k_values.shape == (4,)


class TestContextDivergence:
    """The GRU must produce DIFFERENT contexts at each step."""

    def test_contexts_diverge(self, tiny_config, device):
        """If contexts are identical across steps, the GRU is doing nothing."""
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device)

        # Manually run the loop to capture per-step contexts
        context = pooled
        contexts = [context.detach().clone()]

        for step in range(module.controller.n_steps):
            centers = module.controller.predict_centers(context)
            patches, _, _ = module._extract_patches(centers, context)
            tokens = module._pool_patches(patches)
            summary = tokens.mean(dim=1)
            context = module.controller.context_gru(summary, context)
            contexts.append(context.detach().clone())

        # Each context should differ from the previous one
        for i in range(1, len(contexts)):
            diff = (contexts[i] - contexts[i - 1]).abs().mean().item()
            assert diff > 1e-6, f"Context unchanged between step {i-1} and {i}"


class TestCoordinateDivergence:
    """Same input should produce DIFFERENT coordinates at each step."""

    def test_coords_differ_across_steps(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device)

        context = pooled
        step_centers = []

        for step in range(module.controller.n_steps):
            centers = module.controller.predict_centers(context)
            step_centers.append(centers.detach().clone())
            patches, _, _ = module._extract_patches(centers, context)
            tokens = module._pool_patches(patches)
            summary = tokens.mean(dim=1)
            context = module.controller.context_gru(summary, context)

        # At least step 1 vs step 0 coords should differ
        diff = (step_centers[1] - step_centers[0]).abs().mean().item()
        assert diff > 1e-6, "Step 1 produced identical coords to step 0"


class TestGradientFlow:
    """Gradients must flow from final output back through the GRU chain."""

    def test_gru_gets_gradients(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device, requires_grad=True)

        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()

        # GRU weight must have gradients
        gru_grad = module.controller.context_gru.weight_hh.grad
        assert gru_grad is not None, "GRU weight_hh got no gradient"
        assert gru_grad.abs().sum() > 0, "GRU gradient is all zeros"

    def test_coord_net_gets_gradients(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device, requires_grad=True)

        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()

        coord_grad = module.controller.coord_net[0].weight.grad
        assert coord_grad is not None, "coord_net got no gradient"
        assert coord_grad.abs().sum() > 0, "coord_net gradient is all zeros"

    def test_hash_tables_get_gradients(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device, requires_grad=True)

        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()

        # Check at least one hash table got gradients
        has_grad = False
        for p in module.grid_params():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad, "No hash table received gradients"

    def test_pooled_input_gets_gradients(self, tiny_config, device):
        module = CubeLMv2Module(tiny_config).to(device)
        pooled = torch.randn(4, tiny_config.d_model, device=device, requires_grad=True)

        result = module(pooled)
        loss = result.tokens.sum()
        loss.backward()

        assert pooled.grad is not None, "Input pooled tensor got no gradient"
        assert pooled.grad.abs().sum() > 0, "Input gradient is all zeros"
