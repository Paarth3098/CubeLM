"""
CubeLM v2: Multi-Resolution Hash Cube Memory with Iterative Retrieval
=====================================================================

A 3D spatial knowledge store that mimics human associative memory:
  - Multi-resolution hash encoding (Instant-NGP style) for scalable storage
  - Iterative retrieval with GRU context updates (retrieve -> think -> retrieve more)
  - Topological loss to cluster semantically similar inputs in coordinate space
  - Typed memory (semantic / procedural / episodic) with learned soft routing
  - Per-cell query conditioning + FiLM modulation for input-dependent retrieval

Usage:
    from cubelm import CubeLMv2Config, CubeLMv2Module, CubeResult

    config = CubeLMv2Config(d_model=1024)
    cube = CubeLMv2Module(config).to(device)

    result = cube(pooled)  # pooled: (B, d_model) from early transformer blocks
    # result.tokens:      (B, K_max, d_model)  prefix tokens for late blocks
    # result.k_values:    (B,)                  dynamic K per sample
    # result.mask:        (B, K_max)            validity mask
    # result.all_centers: (B, K_max, 3)         for topological loss
    # result.type_weights:(B, 3)                for type diversity loss
"""

# ── Public API ──
from .config import CubeLMv2Config
from .module import CubeLMv2Module, CubeResult
from .losses import TopologicalLoss, TypeSpecializationLoss
from .v3 import CubeLMv3Config, CubeLMv3Module

# ── For direct submodule access ──
from .hash_grid import HashLevel, MultiResHashGrid
from .conditioner import QueryConditioner
from .extractor import SubCubeExtractor
from .pooling import CubeLMPooling, CubeLMInjector
from .iterative_controller import IterativeController, IterativeResult, ExtractFn
from .memory_types import TypedMemoryGrid, LightweightTypedMemory

__all__ = [
    # Primary
    'CubeLMv2Config',
    'CubeLMv2Module',
    'CubeResult',
    # v3
    'CubeLMv3Config',
    'CubeLMv3Module',
    # Losses
    'TopologicalLoss',
    'TypeSpecializationLoss',
    # Submodules
    'HashLevel',
    'MultiResHashGrid',
    'QueryConditioner',
    'SubCubeExtractor',
    'CubeLMPooling',
    'CubeLMInjector',
    'IterativeController',
    'IterativeResult',
    'ExtractFn',
    'TypedMemoryGrid',
    'LightweightTypedMemory',
]
