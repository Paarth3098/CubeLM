"""
Dynamic K Demo for SphereLM
============================
This script demonstrates how to use and analyze dynamic K selection.
"""

import torch
from spherelm.spherelm_training import SphereLMModel, Config

# Example 1: Enable Dynamic K
print("="*60)
print("EXAMPLE 1: Dynamic K Enabled")
print("="*60)

config = Config()
config.use_dynamic_k = True
config.K_min = 2
config.K_max = 16
config.d_model = 1024
config.n_heads = 16
config.n_layers = 24
config.n_early_layers = 8

model = SphereLMModel(config)
print(f"Model created with Dynamic K")
print(f"  K_min: {config.K_min}")
print(f"  K_max: {config.K_max}")
print(f"  Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

# Test forward pass
batch_size = 4
seq_len = 128
vocab_size = 50432

input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
attention_mask = torch.ones_like(input_ids)

print(f"\nInput shape: {input_ids.shape}")

# Forward pass (returns logits, sphere_k_values, cube_k_values)
with torch.no_grad():
    logits, sphere_k, cube_k = model(input_ids, attention_mask)

print(f"Output shape: {logits.shape}")
print(f"Expected: (batch_size={batch_size}, seq_len={seq_len}, vocab_size={vocab_size})")
if sphere_k is not None:
    print(f"Sphere K values: {sphere_k.tolist()}")
if cube_k is not None:
    print(f"Cube K values: {cube_k.tolist()}")
print("✅ Dynamic K forward pass successful!\n")


# Example 2: Disable Dynamic K (Fixed K)
print("="*60)
print("EXAMPLE 2: Fixed K (Dynamic K Disabled)")
print("="*60)

config_fixed = Config()
config_fixed.use_dynamic_k = False
config_fixed.K = 6  # Fixed K for all samples
config_fixed.d_model = 1024
config_fixed.n_heads = 16
config_fixed.n_layers = 24
config_fixed.n_early_layers = 8

model_fixed = SphereLMModel(config_fixed)
print(f"Model created with Fixed K")
print(f"  K: {config_fixed.K} (all samples)")
print(f"  Total parameters: {sum(p.numel() for p in model_fixed.parameters()) / 1e6:.2f}M")

# Test forward pass
with torch.no_grad():
    logits_fixed, _, _ = model_fixed(input_ids, attention_mask)

print(f"Output shape: {logits_fixed.shape}")
print("✅ Fixed K forward pass successful!\n")


# Example 3: Inspect K Predictor
print("="*60)
print("EXAMPLE 3: Analyzing K Predictor")
print("="*60)

# Access the K predictor
sphere_controller = model.sphere_controller
print(f"K Predictor architecture:")
if hasattr(sphere_controller, 'k_predictor'):
    for name, module in sphere_controller.k_predictor.named_children():
        print(f"  {name}: {module}")

    k_predictor_params = sum(p.numel() for p in sphere_controller.k_predictor.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nK Predictor parameters: {k_predictor_params:,} ({k_predictor_params/total_params*100:.3f}% of total)")
else:
    print("  No K predictor (dynamic K disabled)")


# Example 4: Simulate K distribution across batch
print("\n" + "="*60)
print("EXAMPLE 4: K Distribution Simulation")
print("="*60)

model.eval()
with torch.no_grad():
    # Get early layer output
    x = model.token_embed(input_ids)

    # Run through early blocks (simplified)
    for block in model.early_blocks[:3]:  # Use first 3 blocks for demo
        x = block(x)

    # Pool and predict K
    pooled = x.mean(dim=1)
    all_directions, k_values = sphere_controller(pooled)

    print(f"Predicted K values for batch:")
    for i, k in enumerate(k_values):
        print(f"  Sample {i+1}: K = {k.item()}")

    print(f"\nBatch statistics:")
    print(f"  Mean K: {k_values.float().mean().item():.2f}")
    print(f"  Std K: {k_values.float().std().item():.2f}")
    print(f"  Min K: {k_values.min().item()}")
    print(f"  Max K: {k_values.max().item()}")


# Example 5: Compare parameter counts
print("\n" + "="*60)
print("EXAMPLE 5: Parameter Count Comparison")
print("="*60)

dynamic_params = sum(p.numel() for p in model.parameters())
fixed_params = sum(p.numel() for p in model_fixed.parameters())
overhead = dynamic_params - fixed_params

print(f"Dynamic K model: {dynamic_params/1e6:.3f}M parameters")
print(f"Fixed K model:   {fixed_params/1e6:.3f}M parameters")
print(f"Overhead:        {overhead:,} parameters ({overhead/fixed_params*100:.3f}%)")
print(f"\n✅ Dynamic K adds only ~{overhead/1e6:.3f}M parameters (K predictor MLP)")


# Example 6: Configuration presets
print("\n" + "="*60)
print("EXAMPLE 6: Recommended Configurations")
print("="*60)

configs = {
    "Conservative": {"K_min": 4, "K_max": 8, "use_dynamic_k": True},
    "Balanced": {"K_min": 2, "K_max": 16, "use_dynamic_k": True},
    "Aggressive": {"K_min": 1, "K_max": 32, "use_dynamic_k": True},
    "Fixed (Baseline)": {"K": 6, "use_dynamic_k": False},
}

for name, cfg in configs.items():
    print(f"\n{name}:")
    for key, value in cfg.items():
        print(f"  {key}: {value}")


print("\n" + "="*60)
print("✅ All dynamic K examples completed successfully!")
print("="*60)
