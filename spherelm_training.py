"""
SphereLM Language Model Training Script
========================================
A PyTorch-based training framework for SphereLM, a spherical attention-based language model.

This script is optimized for:
- Multi-GPU training (Distributed Data Parallel)
- Kaggle GPU environment (T4 x2)
- Streaming and local datasets
- Checkpoint management and resumable training
- Exponential Moving Average (EMA) weight updates
- Mixed precision training (bf16/fp16/fp32)
- Activation checkpointing for memory efficiency

Usage:
    python spherelm_training.py
"""

import glob
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.distributed import destroy_process_group, init_process_group
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, IterableDataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

# Environment variables for performance
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Better debugging for multi-GPU
# Prevent HF caching to /kaggle/working (use /tmp instead)
os.environ['HF_DATASETS_OFFLINE'] = '0'  # Enable streaming mode
os.environ['HF_DATASETS_CACHE'] = '/tmp/hf_cache'  # Use ephemeral storage
os.environ['HF_HOME'] = '/tmp/hf_home'  # Hugging Face home directory
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Kaggle-specific settings - Use streaming-compatible dataset
DEFAULT_DATASET = 'monology/pile-uncopyrighted'  # Supports streaming, Kaggle-friendly


# ============================================================================
# Configuration Classes
# ============================================================================


@dataclass
class Config:
    """Hyper-parameters for SphereLM architecture, data, and optimization."""

    model_name: str = 'spherelm_300m'
    # Model
    d_model: int = 1024
    n_heads: int = 16
    d_ff: int = 4096
    n_layers: int = 24
    n_early_layers: int = 8
    K: int = 6  # Max number of sphere tokens
    K_min: int = 1  # Minimum number of sphere tokens
    K_max: int = 16  # Maximum number of sphere tokens
    use_dynamic_k: bool = True  # Enable dynamic K selection
    d_field: int = 128
    sphere_hidden_dim: int = 1024
    max_seq_len: int = 1024
    vocab_size: int = 50432
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    rope_theta: float = 10000.0
    activation_checkpointing: bool = True
    use_rope: bool = True
    # Training
    learning_rate: float = 1.2e-4
    total_steps: int = 100000
    warmup_steps: int = 4000
    micro_batch_size: int = 1
    gradient_accumulation: int = 32
    clip_grad_norm: float = 1.0
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    precision: str = 'bf16'  # one of {"bf16", "fp16", "fp32"}
    # Data
    dataset_name: Optional[str] = 'monology/pile-uncopyrighted'
    dataset_text_field: str = 'text'
    train_split: Optional[str] = 'train'
    val_split: Optional[str] = None
    test_split: Optional[str] = None
    shuffle_buffer: int = 1000  # Reduced for Kaggle memory constraints
    train_num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 4
    persistent_workers: bool = True
    # Checkpointing / logging
    save_path: str = '/kaggle/working/spherelm-300m'
    log_every: int = 50
    save_every: int = 1000
    eval_every: int = 500
    test_every: int = 2000
    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9995
    # Dynamic K enhancements
    k_variance_weight: float = 0.01  # Weight for K variance regularization
    use_k_curriculum: bool = True  # Enable curriculum learning for K
    k_curriculum_target: int = 8  # Target K value at end of curriculum
    k_curriculum_start_step: int = 0  # When to start curriculum (0 = from beginning)
    k_curriculum_end_step: int = 50000  # When to finish curriculum
    # Cube Memory
    use_cube_memory: bool = True  # Enable external cube memory
    cube_grid_size: int = 32  # G — grid resolution per axis (G^3 cells total)
    d_cube: int = 128  # Embedding dim per cube cell
    cube_subcube_size: int = 3  # Extraction window size (3 = 3x3x3 = 27 embeddings)
    cube_K_max: int = 8  # Max number of sub-cubes to pick
    cube_K_min: int = 1  # Min number of sub-cubes to pick
    cube_use_dynamic_k: bool = True  # Dynamic K for cube access
    cube_token_mode: str = 'pooled'  # 'pooled' (K tokens) or 'all' (K*27 tokens)
    cube_k_variance_weight: float = 0.01  # Variance regularization for cube K
    # Bin staging (for huge GPT-NeoX shards)
    bin_stage_pair_size: int = 1
    bin_work_dir: Optional[str] = None
    # Distributed training (disabled by default for simpler single-process training)
    use_ddp: bool = False  # Set to False for Kaggle/Colab, use DataParallel instead
    master_addr: str = 'localhost'
    master_port: str = '12355'


class SphereLM500MConfig(Config):
    """Preset targeting ~500M parameters for 2x15 GB GPUs (Kaggle T4 x2)."""

    def __init__(self):
        super().__init__()
        self.model_name = 'spherelm_500m'
        self.d_model = 1024
        self.n_heads = 16
        self.d_ff = 4096
        self.n_layers = 24
        self.n_early_layers = 12
        self.K = 16
        self.d_field = 256
        self.sphere_hidden_dim = 2048
        self.max_seq_len = 1024
        self.micro_batch_size = 1
        self.gradient_accumulation = 32
        self.precision = 'bf16' if torch.cuda.is_available() else 'fp16'
        self.activation_checkpointing = True
        self.save_path = '/kaggle/working/spherelm-500m'
        self.dataset_name = 'monology/pile-uncopyrighted'
        self.train_split = 'train'
        self.val_split = None
        self.test_split = None
        self.use_ddp = False  # Use DataParallel for Kaggle
        # Cube Memory for 500M preset
        self.use_cube_memory = True
        self.cube_grid_size = 32
        self.d_cube = 256
        self.cube_K_max = 8
        self.cube_K_min = 1
        self.cube_use_dynamic_k = True


PRESET_CONFIGS = {
    'spherelm_300m': Config,
    '300m': Config,
    'spherelm_500m': SphereLM500MConfig,
    '500m': SphereLM500MConfig,
}


def get_config(preset: str = 'spherelm_300m') -> Config:
    """Load a preset configuration or return default."""
    key = (preset or 'spherelm_300m').lower()
    try:
        config_class = PRESET_CONFIGS[key]
        return config_class() if key in ['spherelm_500m', '500m'] else config_class()
    except KeyError as exc:
        raise ValueError(f'Unknown preset: {preset}') from exc


@dataclass
class TrainingArgs:
    seed: int = 42
    project_name: str = 'SphereLM-Kaggle'
    use_wandb: bool = False
    resume_from: Optional[str] = None
    max_eval_batches: Optional[int] = 50
    max_test_batches: Optional[int] = 50
    model_preset: str = 'spherelm_300m'
    local_rank: int = 0
    world_size: int = 1


# ============================================================================
# Utility Functions
# ============================================================================


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def config_hash(config: Config) -> str:
    """Generate a hash of the config for checkpoint validation."""
    payload = json.dumps(asdict(config), sort_keys=True).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:12]


def log_startup(model: torch.nn.Module, config: Config) -> None:
    """Log model architecture info at startup."""
    total = count_parameters(model, trainable_only=False) / 1e6
    trainable = count_parameters(model) / 1e6
    print('========== SphereLM =========')
    print(f'Preset: {config.model_name}')
    print(f'Params: {total:.2f}M total / {trainable:.2f}M trainable')
    print(
        f'd_model={config.d_model} | layers={config.n_layers} | heads={config.n_heads} | '
        f'd_ff={config.d_ff} | max_seq_len={config.max_seq_len} | vocab={config.vocab_size}'
    )
    if getattr(config, 'use_cube_memory', False):
        G = config.cube_grid_size
        cube_cells = G ** 3
        cube_params = cube_cells * config.d_cube / 1e6
        print(
            f'CubeMemory: {G}x{G}x{G} grid ({cube_cells:,} cells) | '
            f'd_cube={config.d_cube} | ~{cube_params:.2f}M grid params | '
            f'sub-cube={config.cube_subcube_size}x{config.cube_subcube_size}x{config.cube_subcube_size} | '
            f'K=[{config.cube_K_min},{config.cube_K_max}] dynamic={config.cube_use_dynamic_k}'
        )
    print('================================')


def setup_ddp(rank: int, world_size: int, config: Config) -> None:
    """Initialize distributed training environment."""
    if world_size == 1:
        return
    os.environ['MASTER_ADDR'] = config.master_addr
    os.environ['MASTER_PORT'] = config.master_port
    init_process_group(backend='nccl', rank=rank, world_size=world_size)


def cleanup_ddp() -> None:
    """Clean up distributed training."""
    try:
        destroy_process_group()
    except Exception:
        pass


# ============================================================================
# Data Loading
# ============================================================================


def load_raw_dataset(path: Path):
    """Load a local text dataset."""
    print(f'Loading local dataset from: {path}')
    data_files = {'train': str(path / '*.txt')}
    return load_dataset('text', data_files=data_files, split='train')


def _text_stream(dataset_path: Optional[str], split: str) -> Iterator[str]:
    """Stream text from either local or Hub dataset."""
    if dataset_path:
        candidate = Path(dataset_path).expanduser().resolve()
        if not candidate.exists():
            raise FileNotFoundError(f"Local dataset path '{dataset_path}' was not found.")
        dataset = load_raw_dataset(candidate)
    else:
        dataset = load_dataset(DEFAULT_DATASET, split=split)
    for example in dataset:
        text = example.get('text')
        if text:
            yield text


class SphereDataset(Dataset):
    """Simple fixed-length dataset (helpful for quick smoke tests)."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        split: str = 'train',
        max_seq_len: int = 256,
        limit_sequences: Optional[int] = None,
        dataset_path: Optional[str] = None,
    ):
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
        self.examples: List[torch.Tensor] = []
        self.attention_masks: List[torch.Tensor] = []
        buffer: List[int] = []
        for text in _text_stream(dataset_path, split):
            enc = tokenizer(text, add_special_tokens=False)['input_ids']
            buffer.extend(enc)
            while len(buffer) >= max_seq_len:
                chunk = buffer[:max_seq_len]
                buffer = buffer[max_seq_len:]
                self.examples.append(torch.tensor(chunk, dtype=torch.long))
                self.attention_masks.append(torch.ones(max_seq_len, dtype=torch.long))
                if limit_sequences and len(self.examples) >= limit_sequences:
                    break
            if limit_sequences and len(self.examples) >= limit_sequences:
                break
        if buffer:
            seq = buffer[:max_seq_len]
            pad_len = max_seq_len - len(seq)
            attention = [1] * len(seq) + [0] * pad_len
            padded = seq + [self.pad_token_id] * pad_len
            self.examples.append(torch.tensor(padded, dtype=torch.long))
            self.attention_masks.append(torch.tensor(attention, dtype=torch.long))
        if not self.examples:
            raise ValueError('No sequences were created. Check the tokenizer or dataset.')

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return {
            'input_ids': self.examples[idx],
            'attention_mask': self.attention_masks[idx],
        }


class StreamingPackedDataset(IterableDataset):
    """Streaming iterable dataset that tokenizes and packs text on the fly."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        dataset_name: str,
        split: str,
        max_seq_len: int = 512,
        text_field: str = 'text',
        shuffle_buffer: int = 10000,
        seed: int = 42,
        append_eos: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.split = split
        self.max_seq_len = max_seq_len
        self.text_field = text_field
        self.shuffle_buffer = shuffle_buffer
        self.base_seed = seed
        self.append_eos = append_eos
        self.current_epoch = 0
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def _stream(self):
        ds = load_dataset(self.dataset_name, split=self.split, streaming=True)
        if self.shuffle_buffer and self.shuffle_buffer > 0:
            ds = ds.shuffle(seed=self.base_seed + self.current_epoch, buffer_size=self.shuffle_buffer)
        return ds

    def __iter__(self):
        buffer: List[int] = []
        for example in self._stream():
            tokenized = example.get('input_ids')
            if tokenized is not None:
                if isinstance(tokenized, torch.Tensor):
                    tokens_list = tokenized.tolist()
                else:
                    tokens_list = list(tokenized)
            else:
                text = example.get(self.text_field)
                if not text:
                    continue
                tokens_list = self.tokenizer.encode(text, add_special_tokens=False)
                if self.append_eos and self.tokenizer.eos_token_id is not None:
                    tokens_list.append(self.tokenizer.eos_token_id)
            buffer.extend(tokens_list)
            while len(buffer) >= self.max_seq_len:
                chunk = buffer[: self.max_seq_len]
                buffer = buffer[self.max_seq_len :]
                input_ids = torch.tensor(chunk, dtype=torch.long)
                attention = torch.ones(self.max_seq_len, dtype=torch.long)
                yield {'input_ids': input_ids, 'attention_mask': attention}


class PythiaBinIterableDataset(IterableDataset):
    """Streams GPT-NeoX-style .bin shards either locally or via staged Hub downloads."""

    def __init__(
        self,
        bin_dir: Optional[str],
        max_seq_len: int,
        seed: int = 42,
        dtype: np.dtype = np.uint16,
        repo_id: Optional[str] = None,
        pair_size: int = 1,
        work_dir: Optional[str] = None,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.dtype = dtype
        self.current_epoch = 0
        self.pair_size = max(1, pair_size)
        self.repo_id = repo_id
        self.work_dir = Path(work_dir) if work_dir else None
        self._hf_download = None
        self._remote_files: List[str] = []

        if repo_id:
            from huggingface_hub import hf_hub_download, list_repo_files

            self._hf_download = hf_hub_download
            self.work_dir = self.work_dir or Path('/kaggle/working/pile_bin_stage')
            self.work_dir.mkdir(parents=True, exist_ok=True)
            files = list_repo_files(repo_id, repo_type='dataset')
            self._remote_files = [f for f in files if f.endswith('.bin')]
            if not self._remote_files:
                raise ValueError(f'No .bin files found in repo {repo_id}.')
            self.bin_dir = self.work_dir
            self.bin_files: List[Path] = []
        else:
            if not bin_dir:
                raise ValueError('bin_dir must be provided when repo_id is None.')
            self.bin_dir = Path(bin_dir).expanduser()
            if not self.bin_dir.exists():
                raise FileNotFoundError(f"Bin directory '{bin_dir}' was not found.")
            self.bin_files = sorted(self.bin_dir.glob('*.bin'))
            if not self.bin_files:
                raise ValueError(f'No .bin files found in {self.bin_dir}.')

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def _yield_from_file(self, path: Path):
        mm = np.memmap(path, mode='r', dtype=self.dtype)
        buffer: List[int] = []
        for token in mm:
            buffer.append(int(token))
            if len(buffer) >= self.max_seq_len:
                chunk = buffer[: self.max_seq_len]
                buffer = buffer[self.max_seq_len :]
                yield {
                    'input_ids': torch.tensor(chunk, dtype=torch.long),
                    'attention_mask': torch.ones(self.max_seq_len, dtype=torch.long),
                }
        buffer.clear()
        del mm

    def _prepare_local_file(self, entry: str) -> Path:
        if not self.repo_id:
            return Path(entry)
        assert self._hf_download is not None and self.work_dir is not None
        local_path = Path(
            self._hf_download(
                repo_id=self.repo_id,
                filename=entry,
                repo_type='dataset',
                cache_dir=str(self.work_dir),
            )
        )
        return local_path

    def __iter__(self):
        rng = random.Random(self.seed + self.current_epoch)
        if self.repo_id:
            ordering = list(self._remote_files)
        else:
            ordering = [str(p) for p in self.bin_files]
        rng.shuffle(ordering)

        for idx in range(0, len(ordering), self.pair_size):
            chunk = ordering[idx : idx + self.pair_size]
            local_paths = [self._prepare_local_file(entry) for entry in chunk]
            try:
                for local_path in local_paths:
                    yield from self._yield_from_file(Path(local_path))
            finally:
                if self.repo_id:
                    for local_path in local_paths:
                        try:
                            Path(local_path).unlink()
                        except FileNotFoundError:
                            pass


class ShardDataset(Dataset):
    """Loads pre-tokenized shard tensors from disk."""

    def __init__(self, shard_dir: str):
        shard_path = Path(shard_dir).expanduser()
        self.files = sorted(glob.glob(str(shard_path / 'shard_*.pt')))
        if not self.files:
            raise ValueError(f'No shard_*.pt files found in {shard_path}')
        tensors = [torch.load(file) for file in self.files]
        self.data = torch.cat(tensors, dim=0)

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


def get_tokenizer(config: Config) -> PreTrainedTokenizerBase:
    """Load appropriate tokenizer based on config."""
    dataset_name = str(config.dataset_name or '').lower()
    use_neox = 'pile-standard-pythia-preshuffled' in dataset_name or config.vocab_size >= 50432
    model_name = 'EleutherAI/gpt-neox-20b' if use_neox else 'gpt2'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_dataloaders(config: Config, tokenizer: PreTrainedTokenizerBase, seed: int, rank: int = 0, world_size: int = 1):
    """Build data loaders with optional distributed sampling."""
    dataset_name = config.dataset_name or DEFAULT_DATASET
    bin_path = Path(dataset_name).expanduser()
    bin_files = sorted(bin_path.glob('*.bin')) if bin_path.exists() and bin_path.is_dir() else []
    using_local_bins = len(bin_files) > 0

    # For Kaggle: ONLY use binary files if they already exist locally
    # Never trigger downloads - always use streaming for HuggingFace datasets
    repo_id = None
    # Removed auto-detection of pile-standard-pythia-preshuffled to prevent downloads

    def build_stream(split: Optional[str], seed_offset: int) -> Optional[StreamingPackedDataset]:
        if not split:
            return None
        return StreamingPackedDataset(
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            split=split,
            max_seq_len=config.max_seq_len,
            text_field=config.dataset_text_field,
            shuffle_buffer=config.shuffle_buffer,
            seed=seed + seed_offset,
        )

    if using_local_bins:
        work_dir = getattr(config, 'bin_work_dir', os.environ.get('SPHERELM_BIN_WORK_DIR', '/kaggle/working/pile_bin_stage'))
        pair_size = getattr(config, 'bin_stage_pair_size', 1)
        train_dataset = PythiaBinIterableDataset(
            bin_dir=str(bin_path) if using_local_bins else None,
            max_seq_len=config.max_seq_len,
            seed=seed,
            repo_id=repo_id,
            pair_size=pair_size,
            work_dir=work_dir,
        )
        val_dataset = None
        test_dataset = None
    else:
        train_dataset = build_stream(config.train_split or 'train', 0)
        if train_dataset is None:
            raise ValueError('train_split must be specified for streaming training.')
        val_dataset = build_stream(config.val_split, 1)
        test_dataset = build_stream(config.test_split, 2)

    # Use DistributedSampler for non-iterable datasets
    from torch.utils.data import DistributedSampler

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.micro_batch_size,
        num_workers=config.train_num_workers if world_size == 1 else 0,
        pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor if world_size == 1 else 2,
        persistent_workers=config.persistent_workers and world_size == 1
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=config.micro_batch_size,
            num_workers=config.train_num_workers if world_size == 1 else 0,
            pin_memory=config.pin_memory,
        )
        if val_dataset is not None
        else None
    )
    test_loader = (
        DataLoader(
            test_dataset,
            batch_size=config.micro_batch_size,
            num_workers=config.train_num_workers if world_size == 1 else 0,
            pin_memory=config.pin_memory,
        )
        if test_dataset is not None
        else None
    )
    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


# ============================================================================
# Model Architecture
# ============================================================================


class FourierFeatures(nn.Module):
    def __init__(self, num_bands: int = 6, max_freq: float = 10.0):
        super().__init__()
        self.num_bands = num_bands
        self.max_freq = max_freq
        self.register_buffer('freq_bands', torch.linspace(1.0, max_freq, num_bands))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, _ = x.shape
        freqs = self.freq_bands.view(1, 1, -1, 1)
        x = x.unsqueeze(2) * freqs
        sin_cos = torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
        return sin_cos.view(B, K, -1)


class ImplicitField(nn.Module):
    def __init__(self, input_dim: int = 3, output_dim: int = 128, hidden_dim: Optional[int] = None):
        super().__init__()
        self.fourier = FourierFeatures()
        feature_dim = input_dim * self.fourier.num_bands * 2
        hidden_dim = hidden_dim or output_dim * 4
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, directions: torch.Tensor) -> torch.Tensor:
        feats = self.fourier(directions)
        return self.net(feats)


class SphereController(nn.Module):
    def __init__(self, controller_dim: int, K_max: int, K_min: int = 1, hidden_dim: Optional[int] = None, use_dynamic_k: bool = True):
        super().__init__()
        self.K_max = K_max
        self.K_min = K_min
        self.use_dynamic_k = use_dynamic_k
        hidden_dim = hidden_dim or controller_dim * 2

        # Main network generates K_max directions
        self.net = nn.Sequential(
            nn.Linear(controller_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, K_max * 3),
        )

        # K predictor: learns how many sphere tokens are needed
        if use_dynamic_k:
            self.k_predictor = nn.Sequential(
                nn.Linear(controller_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

    def forward(self, pooled: torch.Tensor, k_curriculum_bias: Optional[float] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with optional curriculum learning bias.

        Args:
            pooled: (B, d_model) pooled sequence representation
            k_curriculum_bias: Optional bias to add to k_logits for curriculum learning

        Returns:
            all_directions: (B, K_max, 3) normalized sphere directions
            k_values: (B,) predicted K values per sample
        """
        B = pooled.shape[0]

        # Generate all K_max directions
        all_directions = self.net(pooled).view(B, self.K_max, 3)
        all_directions = F.normalize(all_directions, dim=-1)

        # Predict K for each sample in batch
        if self.use_dynamic_k:
            # Predict continuous K value, then clamp and round
            k_logits = self.k_predictor(pooled).squeeze(-1)  # (B,)

            # Apply curriculum bias if provided
            if k_curriculum_bias is not None:
                k_logits = k_logits + k_curriculum_bias

            # Use sigmoid to get value in [0, 1], then scale to [K_min, K_max]
            k_continuous = torch.sigmoid(k_logits) * (self.K_max - self.K_min) + self.K_min
            k_values = torch.round(k_continuous).long()  # (B,)
            k_values = torch.clamp(k_values, self.K_min, self.K_max)
        else:
            # Fixed K for all samples
            k_values = torch.full((B,), self.K_max, dtype=torch.long, device=pooled.device)

        return all_directions, k_values


class SphereInjector(nn.Module):
    def __init__(self, K_max: int):
        super().__init__()
        self.K_max = K_max

    def forward(self, sphere_embeddings: torch.Tensor, k_values: torch.Tensor) -> torch.Tensor:
        """
        Select variable number of sphere tokens per batch sample.

        Args:
            sphere_embeddings: (B, K_max, d_model)
            k_values: (B,) number of tokens to use per sample

        Returns:
            Padded sphere tokens with proper masking (B, K_max, d_model)
        """
        B, K_max, d_model = sphere_embeddings.shape

        # Create mask: True for valid tokens, False for padding
        # Example: if k_values = [3, 5, 2], mask = [[1,1,1,0,0], [1,1,1,1,1], [1,1,0,0,0]]
        mask = torch.arange(K_max, device=k_values.device).unsqueeze(0) < k_values.unsqueeze(1)
        mask = mask.unsqueeze(-1)  # (B, K_max, 1)

        # Zero out invalid positions (optional, for clarity)
        sphere_embeddings = sphere_embeddings * mask.float()

        return sphere_embeddings, mask.squeeze(-1)  # Return embeddings and mask


# ============================================================================
# Cube Memory Architecture
# ============================================================================


class CubeMemory(nn.Module):
    """Learnable 3D embedding grid — the external cube memory.

    Stores a (G, G, G, d_cube) parameter tensor where each cell holds a
    learned embedding vector. Sub-regions are accessed via differentiable
    trilinear interpolation so gradients flow to both the memory contents
    and the coordinate predictor.
    """

    def __init__(self, grid_size: int = 32, d_cube: int = 128):
        super().__init__()
        self.grid_size = grid_size
        self.d_cube = d_cube
        # Learnable 3D grid — scaled init for stable early training
        self.grid = nn.Parameter(torch.randn(grid_size, grid_size, grid_size, d_cube) * 0.02)

    def sample(self, coords: torch.Tensor) -> torch.Tensor:
        """Trilinear interpolation at continuous 3D coordinates.

        Args:
            coords: (B, N, 3) coordinates in [0, G-1] (continuous)

        Returns:
            embeddings: (B, N, d_cube) interpolated embeddings
        """
        B, N, _ = coords.shape
        G = self.grid_size

        # Clamp to valid range
        coords = coords.clamp(0, G - 1)

        # Floor / ceil indices for trilinear interpolation
        c0 = coords.floor().long().clamp(0, G - 2)  # (B, N, 3)
        c1 = c0 + 1  # (B, N, 3)

        # Fractional parts
        frac = coords - c0.float()  # (B, N, 3)
        fx, fy, fz = frac[..., 0], frac[..., 1], frac[..., 2]  # each (B, N)

        # Gather 8 corner embeddings for trilinear interpolation
        def _gather(ix, iy, iz):
            """Gather embeddings at integer grid positions."""
            # ix, iy, iz: (B, N) long tensors
            return self.grid[ix, iy, iz]  # (B, N, d_cube)

        x0, y0, z0 = c0[..., 0], c0[..., 1], c0[..., 2]
        x1, y1, z1 = c1[..., 0], c1[..., 1], c1[..., 2]

        # 8 corners of the interpolation cube
        c000 = _gather(x0, y0, z0)
        c001 = _gather(x0, y0, z1)
        c010 = _gather(x0, y1, z0)
        c011 = _gather(x0, y1, z1)
        c100 = _gather(x1, y0, z0)
        c101 = _gather(x1, y0, z1)
        c110 = _gather(x1, y1, z0)
        c111 = _gather(x1, y1, z1)

        # Trilinear interpolation
        fx = fx.unsqueeze(-1)  # (B, N, 1)
        fy = fy.unsqueeze(-1)
        fz = fz.unsqueeze(-1)

        c00 = c000 * (1 - fz) + c001 * fz
        c01 = c010 * (1 - fz) + c011 * fz
        c10 = c100 * (1 - fz) + c101 * fz
        c11 = c110 * (1 - fz) + c111 * fz

        c0_interp = c00 * (1 - fy) + c01 * fy
        c1_interp = c10 * (1 - fy) + c11 * fy

        result = c0_interp * (1 - fx) + c1_interp * fx  # (B, N, d_cube)
        return result


class CubeController(nn.Module):
    """Predicts which sub-cube centers to access and how many (dynamic K).

    Takes the pooled sequence representation and outputs K_max 3D coordinates
    (centers of 3×3×3 sub-cubes) plus the number of sub-cubes to actually use.
    """

    def __init__(
        self,
        controller_dim: int,
        cube_K_max: int,
        cube_K_min: int = 1,
        grid_size: int = 32,
        hidden_dim: Optional[int] = None,
        use_dynamic_k: bool = True,
    ):
        super().__init__()
        self.cube_K_max = cube_K_max
        self.cube_K_min = cube_K_min
        self.grid_size = grid_size
        self.use_dynamic_k = use_dynamic_k
        hidden_dim = hidden_dim or controller_dim * 2

        # Predicts K_max center coordinates (each 3D)
        self.coord_net = nn.Sequential(
            nn.Linear(controller_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cube_K_max * 3),
        )

        # K predictor for dynamic sub-cube count
        if use_dynamic_k:
            self.k_predictor = nn.Sequential(
                nn.Linear(controller_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict sub-cube centers and K values.

        Args:
            pooled: (B, d_model) pooled sequence representation

        Returns:
            centers: (B, K_max, 3) coordinates in [0, G-1]
            k_values: (B,) number of sub-cubes per sample
        """
        B = pooled.shape[0]
        G = self.grid_size

        # Predict coordinates via sigmoid → scale to [1, G-2] to leave room for 3×3×3 window
        raw_coords = self.coord_net(pooled).view(B, self.cube_K_max, 3)
        # Sigmoid maps to (0,1), scale to [1, G-2] so the 3×3×3 window stays in bounds
        centers = torch.sigmoid(raw_coords) * (G - 3) + 1.0  # (B, K_max, 3)

        # Predict K
        if self.use_dynamic_k:
            k_logits = self.k_predictor(pooled).squeeze(-1)  # (B,)
            k_continuous = torch.sigmoid(k_logits) * (self.cube_K_max - self.cube_K_min) + self.cube_K_min
            k_values = torch.round(k_continuous).long()
            k_values = torch.clamp(k_values, self.cube_K_min, self.cube_K_max)
        else:
            k_values = torch.full((B,), self.cube_K_max, dtype=torch.long, device=pooled.device)

        return centers, k_values


class CubeExtractor(nn.Module):
    """Extracts 3×3×3 sub-cube patches from the CubeMemory via differentiable sampling.

    For each predicted center, generates the 27 offset positions and samples
    the CubeMemory using trilinear interpolation.
    """

    def __init__(self, subcube_size: int = 3):
        super().__init__()
        self.subcube_size = subcube_size
        # Pre-compute 3D offsets: {-1, 0, +1}^3 = 27 offsets for size=3
        half = subcube_size // 2
        offsets = []
        for dx in range(-half, half + 1):
            for dy in range(-half, half + 1):
                for dz in range(-half, half + 1):
                    offsets.append([dx, dy, dz])
        # (27, 3) for subcube_size=3
        self.register_buffer('offsets', torch.tensor(offsets, dtype=torch.float32))
        self.n_points = len(offsets)  # 27 for 3×3×3

    def forward(self, cube_memory: CubeMemory, centers: torch.Tensor) -> torch.Tensor:
        """Extract sub-cube embeddings.

        Args:
            cube_memory: The CubeMemory module
            centers: (B, K, 3) sub-cube center coordinates

        Returns:
            patches: (B, K, 27, d_cube) extracted embeddings
        """
        B, K, _ = centers.shape

        # Expand centers and add offsets: (B, K, 27, 3)
        expanded_centers = centers.unsqueeze(2).expand(B, K, self.n_points, 3)
        offsets = self.offsets.view(1, 1, self.n_points, 3).expand(B, K, self.n_points, 3)
        sample_coords = expanded_centers + offsets  # (B, K, 27, 3)

        # Reshape for CubeMemory.sample: (B, K*27, 3)
        flat_coords = sample_coords.reshape(B, K * self.n_points, 3)
        flat_embeds = cube_memory.sample(flat_coords)  # (B, K*27, d_cube)

        # Reshape back: (B, K, 27, d_cube)
        patches = flat_embeds.reshape(B, K, self.n_points, cube_memory.d_cube)
        return patches


class CubePooling(nn.Module):
    """Compresses 27 embeddings per sub-cube into 1 token via learned attention pooling.

    A learnable query vector attends over the 27 cell embeddings to produce
    a single summary vector, then projects to d_model.
    """

    def __init__(self, d_cube: int, d_model: int, n_points: int = 27):
        super().__init__()
        self.d_cube = d_cube
        self.n_points = n_points

        # Learned query for attention pooling
        self.query = nn.Parameter(torch.randn(1, 1, d_cube) * 0.02)

        # Key/Value projections for the 27 embeddings
        self.key_proj = nn.Linear(d_cube, d_cube)
        self.value_proj = nn.Linear(d_cube, d_cube)

        # Output projection: d_cube → d_model
        self.out_proj = nn.Sequential(
            nn.Linear(d_cube, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Pool each sub-cube's 27 embeddings into 1 token.

        Args:
            patches: (B, K, 27, d_cube) sub-cube embeddings

        Returns:
            tokens: (B, K, d_model) one token per sub-cube
        """
        B, K, N, D = patches.shape

        # Reshape to process all sub-cubes at once: (B*K, 27, d_cube)
        flat = patches.reshape(B * K, N, D)

        # Attention pooling: query attends over the 27 positions
        query = self.query.expand(B * K, 1, D)  # (B*K, 1, d_cube)
        keys = self.key_proj(flat)  # (B*K, 27, d_cube)
        values = self.value_proj(flat)  # (B*K, 27, d_cube)

        # Scaled dot-product attention
        scale = D ** 0.5
        attn_scores = torch.matmul(query, keys.transpose(-2, -1)) / scale  # (B*K, 1, 27)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        pooled = torch.matmul(attn_weights, values).squeeze(1)  # (B*K, d_cube)

        # Project to d_model
        tokens = self.out_proj(pooled)  # (B*K, d_model)
        return tokens.reshape(B, K, -1)  # (B, K, d_model)


class CubeInjector(nn.Module):
    """Masks out invalid sub-cube tokens based on dynamic K values.

    Same pattern as SphereInjector — creates a boolean mask and zeros out
    positions beyond the predicted K for each sample.
    """

    def __init__(self, cube_K_max: int):
        super().__init__()
        self.cube_K_max = cube_K_max

    def forward(self, cube_tokens: torch.Tensor, k_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply dynamic K masking.

        Args:
            cube_tokens: (B, K_max, d_model)
            k_values: (B,) number of valid sub-cubes per sample

        Returns:
            masked_tokens: (B, K_max, d_model) with invalid positions zeroed
            mask: (B, K_max) boolean mask
        """
        B, K_max, d_model = cube_tokens.shape
        mask = torch.arange(K_max, device=k_values.device).unsqueeze(0) < k_values.unsqueeze(1)
        cube_tokens = cube_tokens * mask.unsqueeze(-1).float()
        return cube_tokens, mask


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = torch.stack((-x2, x1), dim=-1)
    return out.reshape(x.shape)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    theta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError('RoPE requires head_dim to be even.')
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device).float() / head_dim))
    freqs = torch.einsum('bt,d->btd', position_ids.float(), inv_freq)
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos()[:, None, :, :]
    sin = emb.sin()[:, None, :, :]
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class CausalMask:
    def __call__(self, seq_len: int, batch_size: int, device: torch.device) -> torch.Tensor:
        base = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
        mask = base.unsqueeze(0).unsqueeze(1)
        if batch_size > 1:
            mask = mask.expand(batch_size, -1, -1, -1).contiguous()
        return mask


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0, resid_dropout: float = 0.0, rope_theta: float = 10000.0):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must divide evenly by n_heads'
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.resid_dropout = nn.Dropout(resid_dropout)
        self.rope_theta = rope_theta

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if position_ids is not None:
            q, k = apply_rope(q, k, position_ids, self.rope_theta)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, T, C)
        out = self.out_proj(out)
        return self.resid_dropout(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, attn_dropout: float = 0.1, resid_dropout: float = 0.1, rope_theta: float = 10000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, attn_dropout, resid_dropout, rope_theta)
        self.ffn = FeedForward(d_model, d_ff, resid_dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = residual + self.attn(x, attn_mask=attn_mask, position_ids=position_ids)
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)
        return x


class SphereLMModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.early_blocks = nn.ModuleList([
            DecoderBlock(
                config.d_model,
                config.n_heads,
                config.d_ff,
                attn_dropout=config.attn_dropout,
                resid_dropout=config.resid_dropout,
                rope_theta=config.rope_theta,
            )
            for _ in range(config.n_early_layers)
        ])
        self.late_blocks = nn.ModuleList([
            DecoderBlock(
                config.d_model,
                config.n_heads,
                config.d_ff,
                attn_dropout=config.attn_dropout,
                resid_dropout=config.resid_dropout,
                rope_theta=config.rope_theta,
            )
            for _ in range(config.n_layers - config.n_early_layers)
        ])
        self.causal_mask = CausalMask()
        self.sphere_controller = SphereController(
            controller_dim=config.d_model,
            K_max=getattr(config, 'K_max', config.K),
            K_min=getattr(config, 'K_min', 1),
            hidden_dim=getattr(config, 'sphere_hidden_dim', config.d_model * 2),
            use_dynamic_k=getattr(config, 'use_dynamic_k', True),
        )
        self.implicit_field = ImplicitField(input_dim=3, output_dim=config.d_field)
        self.prefix_projection = nn.Linear(config.d_field, config.d_model)
        self.sphere_injector = SphereInjector(K_max=getattr(config, 'K_max', config.K))

        # Cube Memory components
        self.use_cube_memory = getattr(config, 'use_cube_memory', False)
        if self.use_cube_memory:
            cube_G = getattr(config, 'cube_grid_size', 32)
            d_cube = getattr(config, 'd_cube', 128)
            cube_K_max = getattr(config, 'cube_K_max', 8)
            cube_K_min = getattr(config, 'cube_K_min', 1)
            cube_subcube_size = getattr(config, 'cube_subcube_size', 3)
            cube_dynamic_k = getattr(config, 'cube_use_dynamic_k', True)
            self.cube_K_max = cube_K_max

            self.cube_memory = CubeMemory(grid_size=cube_G, d_cube=d_cube)
            self.cube_controller = CubeController(
                controller_dim=config.d_model,
                cube_K_max=cube_K_max,
                cube_K_min=cube_K_min,
                grid_size=cube_G,
                hidden_dim=getattr(config, 'sphere_hidden_dim', config.d_model * 2),
                use_dynamic_k=cube_dynamic_k,
            )
            n_points = cube_subcube_size ** 3  # 27 for 3×3×3
            self.cube_extractor = CubeExtractor(subcube_size=cube_subcube_size)
            cube_token_mode = getattr(config, 'cube_token_mode', 'pooled')
            self.cube_token_mode = cube_token_mode
            if cube_token_mode == 'pooled':
                self.cube_pooling = CubePooling(d_cube=d_cube, d_model=config.d_model, n_points=n_points)
            else:
                # 'all' mode: project each of the 27 embeddings individually
                self.cube_all_proj = nn.Linear(d_cube, config.d_model)
            self.cube_injector = CubeInjector(cube_K_max=cube_K_max)
        else:
            self.cube_K_max = 0

        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        k_curriculum_bias: Optional[float] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass with sphere tokens and optional cube memory tokens.

        Args:
            input_ids: (B, T) input token IDs
            attention_mask: (B, T) attention mask
            k_curriculum_bias: Optional bias for curriculum learning on K predictor

        Returns:
            logits: (B, T, vocab_size) output logits
            sphere_k_values: (B,) predicted sphere K values
            cube_k_values: (B,) predicted cube K values (None if cube disabled)
        """
        device = input_ids.device
        B, T = input_ids.shape
        sphere_K_max = getattr(self.config, 'K_max', self.config.K)
        cube_K_max = self.cube_K_max  # 0 if cube disabled

        # Compute actual number of cube prefix tokens (depends on token mode)
        if self.use_cube_memory:
            if hasattr(self, 'cube_token_mode') and self.cube_token_mode != 'pooled':
                cube_prefix_len = cube_K_max * self.cube_extractor.n_points  # K * 27 for 'all' mode
            else:
                cube_prefix_len = cube_K_max  # 1 token per sub-cube for 'pooled' mode
        else:
            cube_prefix_len = 0
        total_prefix = sphere_K_max + cube_prefix_len

        token_embeddings = self.token_embed(input_ids)
        token_positions = torch.arange(total_prefix, total_prefix + T, device=device).unsqueeze(0).expand(B, T)
        x = token_embeddings
        mask = self.causal_mask(T, B, device)
        if attention_mask is not None:
            attn = attention_mask[:, None, None, :].bool()
            mask = mask & attn

        # Early blocks
        for block in self.early_blocks:
            if self.config.activation_checkpointing and self.training:
                x = checkpoint(
                    lambda _x, _mask, _pos: block(_x, attn_mask=_mask, position_ids=_pos),
                    x,
                    mask,
                    token_positions,
                    use_reentrant=False,
                )
            else:
                x = block(x, attn_mask=mask, position_ids=token_positions)

        # ---- Sphere path (existing) ----
        pooled = x.mean(dim=1)
        all_directions, sphere_k_values = self.sphere_controller(pooled, k_curriculum_bias)
        field_vectors = self.implicit_field(all_directions)
        sphere_embeddings = self.prefix_projection(field_vectors)
        sphere_inputs, sphere_mask = self.sphere_injector(sphere_embeddings, sphere_k_values)

        # ---- Cube Memory path (new) ----
        cube_k_values = None
        if self.use_cube_memory:
            cube_centers, cube_k_values = self.cube_controller(pooled)
            cube_patches = self.cube_extractor(self.cube_memory, cube_centers)  # (B, K_cube, 27, d_cube)

            if self.cube_token_mode == 'pooled':
                # Attention-pool 27 embeddings → 1 token per sub-cube
                cube_tokens = self.cube_pooling(cube_patches)  # (B, K_cube, d_model)
            else:
                # 'all' mode: flatten K×27 and project each embedding
                B_c, K_c, N_pts, D_c = cube_patches.shape
                cube_tokens = self.cube_all_proj(cube_patches.reshape(B_c, K_c * N_pts, D_c))

            if self.cube_token_mode == 'pooled':
                cube_inputs, cube_mask = self.cube_injector(cube_tokens, cube_k_values)
            else:
                # For 'all' mode, expand k_values to cover K*27 positions
                expanded_k = cube_k_values * self.cube_extractor.n_points
                cube_inputs, cube_mask = self.cube_injector(cube_tokens, expanded_k)

        # ---- Concatenate all prefix tokens + input tokens ----
        if self.use_cube_memory:
            # Order: [sphere_tokens | cube_tokens | input_tokens]
            x = torch.cat([sphere_inputs, cube_inputs, x], dim=1)
        else:
            x = torch.cat([sphere_inputs, x], dim=1)

        # Create position IDs for combined sequence
        total_len = x.shape[1]
        combined_positions = torch.arange(total_len, device=device).unsqueeze(0).expand(B, total_len)

        # Create combined attention mask
        combined_mask = self.causal_mask(total_len, B, device)
        if attention_mask is not None:
            orig_mask = attention_mask.bool()
        else:
            orig_mask = torch.ones((B, T), dtype=torch.bool, device=device)

        # Build full prefix mask: sphere_mask + cube_mask + orig_mask
        if self.use_cube_memory:
            full_mask = torch.cat([sphere_mask, cube_mask, orig_mask], dim=1)[:, None, None, :]
        else:
            full_mask = torch.cat([sphere_mask, orig_mask], dim=1)[:, None, None, :]
        combined_mask = combined_mask & full_mask

        # Late blocks
        for block in self.late_blocks:
            if self.config.activation_checkpointing and self.training:
                x = checkpoint(
                    lambda _x, _mask, _pos: block(_x, attn_mask=_mask, position_ids=_pos),
                    x,
                    combined_mask,
                    combined_positions,
                    use_reentrant=False,
                )
            else:
                x = block(x, attn_mask=combined_mask, position_ids=combined_positions)

        x = self.final_norm(x)
        # Only predict on token positions (skip all prefix positions)
        prefix_len = sphere_K_max + (cube_inputs.shape[1] if self.use_cube_memory else 0)
        logits = self.lm_head(x[:, prefix_len:, :])
        return logits, sphere_k_values, cube_k_values


def count_preset_params(preset: str = 'spherelm_300m') -> int:
    """Utility to instantiate a preset and report parameter count."""
    cfg = get_config(preset)
    model = SphereLMModel(cfg)
    total = count_parameters(model)
    print(f"{preset}: {total / 1e6:.2f}M params ({total:,})")
    return total


# ============================================================================
# Training Utilities
# ============================================================================


class EMA:
    """Exponential Moving Average for model weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9995, device: Optional[torch.device] = None):
        self.decay = decay
        self.device = device
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self._init(model)

    def _init(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            data = param.detach().clone()
            if self.device is not None:
                data = data.to(self.device)
            self.shadow[name] = data

    def update(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if name not in self.shadow:
                    data = param.detach().clone()
                    if self.device is not None:
                        data = data.to(self.device)
                    self.shadow[name] = data
                    continue
                shadow = self.shadow[name]
                target_device = self.device if self.device is not None else param.device
                if shadow.device != target_device:
                    shadow = shadow.to(target_device)
                    self.shadow[name] = shadow
                data = param.detach()
                if self.device is not None:
                    data = data.to(self.device)
                elif data.device != shadow.device:
                    data = data.to(shadow.device)
                shadow.mul_(self.decay).add_(data, alpha=1.0 - self.decay)

    @contextmanager
    def swap_weights(self, model: torch.nn.Module):
        self.backup = {}
        try:
            for name, param in model.named_parameters():
                if name in self.shadow:
                    self.backup[name] = param.data.detach().clone()
                    param.data.copy_(self.shadow[name].to(param.data.device))
            yield
        finally:
            for name, param in model.named_parameters():
                if name in self.backup:
                    param.data.copy_(self.backup[name])
            self.backup = {}

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {'shadow': self.shadow, 'decay': self.decay}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.shadow = state.get('shadow', {})
        self.decay = state.get('decay', self.decay)


def build_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float = 0.1,
    betas=(0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    """Build AdamW optimizer with weight decay for specific layers."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        if lower.endswith('bias') or 'norm' in lower or 'ln' in lower:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ],
        lr=learning_rate,
        betas=betas,
        eps=eps,
    )
    return optimizer


class CosineLRSchedule:
    """Cosine annealing with warmup learning rate scheduler."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr: float = 0.0):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.step_count = 0

    def step(self) -> float:
        self.step_count += 1
        new_lr = self.get_lr()
        for group in self.optimizer.param_groups:
            group['lr'] = new_lr
        return new_lr

    def get_lr(self) -> float:
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            return self.base_lr * self.step_count / self.warmup_steps
        progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    scaler: Optional[GradScaler] = None,
    scheduler_state: Optional[dict] = None,
    step: Optional[int] = None,
    tokens_seen: Optional[int] = None,
    config_fingerprint: Optional[str] = None,
    ema_state: Optional[dict] = None,
) -> None:
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': step,
        'tokens_seen': tokens_seen,
        'config_hash': config_fingerprint,
    }
    if scaler is not None and scaler.is_enabled():
        checkpoint['scaler'] = scaler.state_dict()
    if scheduler_state is not None:
        checkpoint['scheduler'] = scheduler_state
    if ema_state is not None:
        checkpoint['ema'] = ema_state
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler] = None,
) -> dict:
    """Load model checkpoint."""
    state = torch.load(path, map_location='cpu')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    if scaler is not None and scaler.is_enabled() and 'scaler' in state:
        scaler.load_state_dict(state['scaler'])
    return {
        'step': state.get('step', 0),
        'tokens_seen': state.get('tokens_seen', 0),
        'scheduler': state.get('scheduler'),
        'ema': state.get('ema'),
        'config_hash': state.get('config_hash'),
    }


def prepare_batch(batch, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare batch for training."""
    if isinstance(batch, dict):
        inputs = batch['input_ids'].to(device)
        attention_mask = batch.get('attention_mask')
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        else:
            attention_mask = torch.ones_like(inputs, dtype=torch.long, device=device)
    else:
        inputs = batch.to(device)
        attention_mask = torch.ones_like(inputs, dtype=torch.long, device=device)
    return inputs, attention_mask


def shift_for_lm(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Shift sequences for language modeling (input and target)."""
    if input_ids.size(1) < 2:
        raise ValueError('Need sequence length >= 2 for next-token prediction.')
    model_inputs = input_ids[:, :-1].contiguous()
    targets = input_ids[:, 1:].contiguous()
    attn_mask_in = attention_mask[:, :-1].contiguous() if attention_mask is not None else None
    target_mask = attention_mask[:, 1:].contiguous() if attention_mask is not None else None
    return model_inputs, attn_mask_in, targets, target_mask


def compute_parameter_norm(model: torch.nn.Module) -> float:
    """Compute L2 norm of all parameters."""
    total = 0.0
    for param in model.parameters():
        param_norm = param.data.norm(2)
        total += param_norm.item() ** 2
    return total ** 0.5


def compute_gradient_norm(model: torch.nn.Module, scaler: Optional[GradScaler], grads_unscaled: bool) -> float:
    """Compute L2 norm of all gradients."""
    scale = float(scaler.get_scale()) if (scaler is not None and scaler.is_enabled() and not grads_unscaled) else 1.0
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().norm(2)
        if scale != 1.0:
            grad_norm = grad_norm / scale
        total += grad_norm.item() ** 2
    return total ** 0.5


def evaluate_perplexity(
    model: torch.nn.Module,
    loader: Optional[DataLoader],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_batches: Optional[int] = 50,
) -> Tuple[float, float]:
    """Evaluate model perplexity."""
    if loader is None:
        return float('nan'), float('nan')
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_batches = 0
    with torch.no_grad():
        iterator = iter(loader)
        for batch in iterator:
            inputs, attention_mask = prepare_batch(batch, device)
            model_inputs, model_mask, targets, target_mask = shift_for_lm(inputs, attention_mask)
            model_output = model(model_inputs, attention_mask=model_mask)
            # Handle both old (logits, k) and new (logits, sphere_k, cube_k) signatures
            logits = model_output[0]
            effective_targets = (
                targets if target_mask is None else targets.masked_fill(target_mask == 0, tokenizer.pad_token_id)
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                effective_targets.reshape(-1),
                ignore_index=tokenizer.pad_token_id,
                reduction='mean',
            )
            tokens = target_mask.sum().item() if target_mask is not None else targets.numel()
            total_loss += loss.item() * max(tokens, 1)
            total_tokens += max(tokens, 1)
            total_batches += 1
            if max_batches is not None and total_batches >= max_batches:
                break
    if was_training:
        model.train()
    if total_tokens == 0:
        return float('nan'), float('nan')
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def resume_training_from_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineLRSchedule,
    scaler: Optional[GradScaler] = None,
    ema: Optional[EMA] = None,
    expected_config_hash: Optional[str] = None,
) -> Tuple[int, int]:
    """Resume training from a checkpoint."""
    metadata = load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scaler,
    )
    step = metadata.get('step', 0)
    tokens_seen = metadata.get('tokens_seen', 0)
    sched_state = metadata.get('scheduler')
    if sched_state and 'step_count' in sched_state:
        scheduler.step_count = sched_state['step_count']
    else:
        scheduler.step_count = step
    if ema is not None and metadata.get('ema') is not None:
        ema.load_state_dict(metadata['ema'])
    ckpt_hash = metadata.get('config_hash')
    if expected_config_hash and ckpt_hash and ckpt_hash != expected_config_hash:
        print('Warning: checkpoint config hash does not match current config.')
    print(f'Resumed from checkpoint {checkpoint_path} at step {step} (tokens={tokens_seen}).')
    return step, tokens_seen


# ============================================================================
# Main Training Loop
# ============================================================================


def run_training(config: Optional[Config], args: TrainingArgs) -> str:
    """Main training loop with multi-GPU support."""
    rank = getattr(args, 'local_rank', 0)
    world_size = getattr(args, 'world_size', 1)

    # Setup distributed training
    if config and config.use_ddp and world_size > 1:
        setup_ddp(rank, world_size, config)

    preset_name = getattr(args, 'model_preset', 'spherelm_300m')
    if config is None:
        config = get_config(preset_name)
    else:
        preset_name = getattr(config, 'model_name', preset_name)
    args.model_preset = preset_name
    config_fingerprint = config_hash(config)
    seed_everything(args.seed)

    tokenizer = get_tokenizer(config)
    config.vocab_size = len(tokenizer)

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = build_dataloaders(
        config, tokenizer, args.seed, rank=rank, world_size=world_size
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if rank == 0:
        print('TORCH DEVICE:', device)
        print(f'CUDA Available: {torch.cuda.is_available()}')
        print(f'GPU Count: {torch.cuda.device_count()}')
        print(f'Distributed: {world_size > 1}')

    model = SphereLMModel(config).to(device)

    # Use DDP for multi-GPU or DataParallel as fallback
    if world_size > 1 and config.use_ddp:
        model = DistributedDataParallel(model, device_ids=[rank], output_device=rank)
        if rank == 0:
            print(f"Using DistributedDataParallel with {world_size} GPUs")
    elif torch.cuda.device_count() > 1:
        model = DataParallel(model)
        if rank == 0:
            print(f"Using DataParallel with {torch.cuda.device_count()} GPUs")

    if rank == 0:
        log_startup(model, config)

    precision = (config.precision or 'fp32').lower()
    supports_bf16 = bool(torch.cuda.is_available() and getattr(torch.cuda, 'is_bf16_supported', lambda: False)())
    use_bf16 = precision == 'bf16' and supports_bf16
    use_fp16 = precision == 'fp16' and device.type == 'cuda'
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32
    scaler = GradScaler(enabled=(amp_dtype == torch.float16))

    optimizer = build_optimizer(
        model,
        config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.adam_eps,
    )
    scheduler = CosineLRSchedule(optimizer, config.total_steps, config.warmup_steps)
    ema = EMA(model, decay=config.ema_decay) if config.use_ema else None

    os.makedirs(config.save_path, exist_ok=True)
    optimizer_step = 0
    tokens_seen = 0
    if args.resume_from:
        optimizer_step, tokens_seen = resume_training_from_checkpoint(
            args.resume_from,
            model,
            optimizer,
            scheduler,
            scaler,
            ema,
            expected_config_hash=config_fingerprint,
        )
    else:
        scheduler.step_count = optimizer_step

    available_wandb = None
    if args.use_wandb and rank == 0:
        try:
            import wandb

            wandb.init(project=args.project_name, config=config.__dict__)
            wandb.watch(model, log='all', log_freq=config.log_every)
            available_wandb = wandb
        except Exception as exc:
            print(f'WandB unavailable ({exc}); continuing without it.')

    model.train()
    log_loss_total = 0.0
    log_token_total = 0
    accumulated_loss = 0.0
    accumulated_k_variance_loss = 0.0
    log_k_values = []  # Track sphere K values for logging
    log_cube_k_values = []  # Track cube K values for logging
    micro_step = 0
    epoch = 0
    last_log_time = time.time()
    grads_unscaled = False

    # Get dynamic K config parameters (sphere)
    use_dynamic_k = getattr(config, 'use_dynamic_k', False)
    k_variance_weight = getattr(config, 'k_variance_weight', 0.01)
    use_k_curriculum = getattr(config, 'use_k_curriculum', False)
    k_curriculum_target = getattr(config, 'k_curriculum_target', 8)
    k_curriculum_start = getattr(config, 'k_curriculum_start_step', 0)
    k_curriculum_end = getattr(config, 'k_curriculum_end_step', 50000)
    K_max = getattr(config, 'K_max', config.K)

    # Get cube memory config parameters
    use_cube_memory = getattr(config, 'use_cube_memory', False)
    cube_use_dynamic_k = getattr(config, 'cube_use_dynamic_k', False)
    cube_k_variance_weight = getattr(config, 'cube_k_variance_weight', 0.01)

    train_iter = iter(train_loader)
    pbar = tqdm(total=config.total_steps, initial=optimizer_step, desc='steps', disable=(rank != 0))

    try:
        while optimizer_step < config.total_steps:
            try:
                batch = next(train_iter)
            except StopIteration:
                epoch += 1
                if hasattr(train_dataset, 'set_epoch'):
                    train_dataset.set_epoch(epoch)
                train_iter = iter(train_loader)
                batch = next(train_iter)

            inputs, attention_mask = prepare_batch(batch, device)
            model_inputs, model_mask, targets, target_mask = shift_for_lm(inputs, attention_mask)
            tokens_this_batch = target_mask.sum().item() if target_mask is not None else targets.numel()
            effective_targets = (
                targets if target_mask is None else targets.masked_fill(target_mask == 0, tokenizer.pad_token_id)
            )

            # Compute curriculum bias if enabled
            k_curriculum_bias = None
            if use_dynamic_k and use_k_curriculum and optimizer_step >= k_curriculum_start:
                if optimizer_step < k_curriculum_end:
                    # Linear interpolation from K_max to k_curriculum_target
                    progress = (optimizer_step - k_curriculum_start) / (k_curriculum_end - k_curriculum_start)
                    current_k_target = K_max - (K_max - k_curriculum_target) * progress
                    # Convert target K to bias: higher target = higher bias on logits
                    # Bias encourages model to predict closer to current_k_target
                    k_curriculum_bias = (current_k_target - K_max / 2) * 0.5  # Scale factor 0.5
                else:
                    k_curriculum_bias = None  # Curriculum complete

            amp_enabled = device.type == 'cuda' and amp_dtype != torch.float32
            autocast_ctx = autocast(device_type=device.type, dtype=amp_dtype) if amp_enabled else nullcontext()
            with autocast_ctx:
                logits, sphere_k_values, cube_k_values = model(
                    model_inputs, attention_mask=model_mask, k_curriculum_bias=k_curriculum_bias
                )

                # Language modeling loss
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    effective_targets.reshape(-1),
                    ignore_index=tokenizer.pad_token_id,
                )

                # Sphere K variance regularization loss
                k_var_loss = 0.0
                if use_dynamic_k and sphere_k_values is not None and k_variance_weight > 0:
                    k_variance = torch.var(sphere_k_values.float())
                    k_var_loss = -k_variance * k_variance_weight

                # Cube K variance regularization loss
                cube_k_var_loss = 0.0
                if use_cube_memory and cube_use_dynamic_k and cube_k_values is not None and cube_k_variance_weight > 0:
                    cube_k_variance = torch.var(cube_k_values.float())
                    cube_k_var_loss = -cube_k_variance * cube_k_variance_weight

                # Total loss
                loss = lm_loss + k_var_loss + cube_k_var_loss
                loss = loss / config.gradient_accumulation

                # Track K values for logging
                if use_dynamic_k and sphere_k_values is not None:
                    log_k_values.extend(sphere_k_values.cpu().tolist())
                if use_cube_memory and cube_k_values is not None:
                    log_cube_k_values.extend(cube_k_values.cpu().tolist())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accumulated_loss += loss.item()
            log_token_total += tokens_this_batch
            tokens_seen += tokens_this_batch
            micro_step += 1
            grads_unscaled = False

            if micro_step % config.gradient_accumulation == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                grad_norm = None
                if config.clip_grad_norm and config.clip_grad_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_grad_norm)
                    grads_unscaled = True
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                scheduler.step()
                if ema is not None:
                    ema.update(model)
                step_loss = accumulated_loss
                log_loss_total += step_loss
                accumulated_loss = 0.0
                pbar.update(1)

                if optimizer_step % config.log_every == 0 and rank == 0:
                    avg_loss = log_loss_total / config.log_every
                    perplexity = math.exp(avg_loss)
                    lr = optimizer.param_groups[0]['lr']
                    param_norm = compute_parameter_norm(model)
                    if grad_norm is None:
                        grad_norm = compute_gradient_norm(model, scaler if scaler.is_enabled() else None, grads_unscaled)
                    now = time.time()
                    elapsed = now - last_log_time
                    tokens_per_sec = log_token_total / max(elapsed, 1e-8)

                    # Build log message
                    msg = (
                        f'step {optimizer_step}: loss={avg_loss:.4f} ppl={perplexity:.2f} '
                        f'lr={lr:.8f} grad_norm={grad_norm:.2f} param_norm={param_norm:.2f} '
                        f'tokens={tokens_seen} tok/s={tokens_per_sec:.1f}'
                    )

                    # Add K statistics if dynamic K is enabled
                    wandb_log_dict = {
                        'train/loss': avg_loss,
                        'train/ppl': perplexity,
                        'train/lr': lr,
                        'train/grad_norm': grad_norm,
                        'train/param_norm': param_norm,
                        'train/tokens': tokens_seen,
                        'train/tokens_per_sec': tokens_per_sec,
                    }

                    if use_dynamic_k and len(log_k_values) > 0:
                        k_array = torch.tensor(log_k_values, dtype=torch.float32)
                        avg_k = k_array.mean().item()
                        k_std = k_array.std().item()
                        min_k = k_array.min().item()
                        max_k = k_array.max().item()
                        k_var = k_array.var().item()

                        msg += f' | sphere_K: avg={avg_k:.2f} std={k_std:.2f} min={min_k:.0f} max={max_k:.0f}'

                        wandb_log_dict.update({
                            'train/sphere_k_avg': avg_k,
                            'train/sphere_k_std': k_std,
                            'train/sphere_k_min': min_k,
                            'train/sphere_k_max': max_k,
                            'train/sphere_k_variance': k_var,
                        })

                        # Add curriculum progress if enabled
                        if use_k_curriculum and optimizer_step >= k_curriculum_start and optimizer_step < k_curriculum_end:
                            progress = (optimizer_step - k_curriculum_start) / (k_curriculum_end - k_curriculum_start)
                            current_k_target = K_max - (K_max - k_curriculum_target) * progress
                            msg += f' curr_target={current_k_target:.1f}'
                            wandb_log_dict['train/k_curriculum_target'] = current_k_target

                    # Cube K statistics
                    if use_cube_memory and len(log_cube_k_values) > 0:
                        ck_array = torch.tensor(log_cube_k_values, dtype=torch.float32)
                        ck_avg = ck_array.mean().item()
                        ck_std = ck_array.std().item()
                        ck_min = ck_array.min().item()
                        ck_max = ck_array.max().item()
                        ck_var = ck_array.var().item()

                        msg += f' | cube_K: avg={ck_avg:.2f} std={ck_std:.2f} min={ck_min:.0f} max={ck_max:.0f}'

                        wandb_log_dict.update({
                            'train/cube_k_avg': ck_avg,
                            'train/cube_k_std': ck_std,
                            'train/cube_k_min': ck_min,
                            'train/cube_k_max': ck_max,
                            'train/cube_k_variance': ck_var,
                        })

                    print(msg)

                    if available_wandb is not None:
                        available_wandb.log(wandb_log_dict, step=optimizer_step)

                    # Reset accumulators
                    log_loss_total = 0.0
                    log_token_total = 0
                    log_k_values = []  # Clear sphere K values after logging
                    log_cube_k_values = []  # Clear cube K values after logging
                    last_log_time = now

                if (
                    val_loader is not None
                    and config.eval_every > 0
                    and optimizer_step % config.eval_every == 0
                    and rank == 0
                ):
                    val_loss, val_ppl = evaluate_perplexity(
                        model, val_loader, tokenizer, device, max_batches=args.max_eval_batches
                    )
                    ema_loss = ema_ppl = None
                    if ema is not None:
                        with ema.swap_weights(model):
                            ema_loss, ema_ppl = evaluate_perplexity(
                                model, val_loader, tokenizer, device, max_batches=args.max_eval_batches
                            )
                    print(f'[validation] step {optimizer_step}: loss={val_loss:.4f} ppl={val_ppl:.2f}')
                    if ema_loss is not None:
                        print(f'[validation][ema] step {optimizer_step}: loss={ema_loss:.4f} ppl={ema_ppl:.2f}')
                    if available_wandb is not None and not math.isnan(val_loss):
                        log_payload = {'val/loss': val_loss, 'val/ppl': val_ppl}
                        if ema_loss is not None:
                            log_payload['val_ema/loss'] = ema_loss
                            log_payload['val_ema/ppl'] = ema_ppl
                        available_wandb.log(log_payload, step=optimizer_step)

                if (
                    test_loader is not None
                    and getattr(config, 'test_every', 0) > 0
                    and optimizer_step % config.test_every == 0
                    and rank == 0
                ):
                    test_loss, test_ppl = evaluate_perplexity(
                        model, test_loader, tokenizer, device, max_batches=args.max_test_batches
                    )
                    ema_test_loss = ema_test_ppl = None
                    if ema is not None:
                        with ema.swap_weights(model):
                            ema_test_loss, ema_test_ppl = evaluate_perplexity(
                                model, test_loader, tokenizer, device, max_batches=args.max_test_batches
                            )
                    print(f'[test] step {optimizer_step}: loss={test_loss:.4f} ppl={test_ppl:.2f}')
                    if ema_test_loss is not None:
                        print(f'[test][ema] step {optimizer_step}: loss={ema_test_loss:.4f} ppl={ema_test_ppl:.2f}')
                    if available_wandb is not None and not math.isnan(test_loss):
                        log_payload = {'test/loss': test_loss, 'test/ppl': test_ppl}
                        if ema_test_loss is not None:
                            log_payload['test_ema/loss'] = ema_test_loss
                            log_payload['test_ema/ppl'] = ema_test_ppl
                        available_wandb.log(log_payload, step=optimizer_step)

                if (optimizer_step % config.save_every == 0 or optimizer_step == config.total_steps) and rank == 0:
                    checkpoint_path = os.path.join(config.save_path, f'checkpoint_step_{optimizer_step}.pt')
                    save_checkpoint(
                        model,
                        optimizer,
                        checkpoint_path,
                        scaler=scaler,
                        scheduler_state={'step_count': scheduler.step_count},
                        step=optimizer_step,
                        tokens_seen=tokens_seen,
                        config_fingerprint=config_fingerprint,
                        ema_state=ema.state_dict() if ema is not None else None,
                    )
                    print(f'Saved checkpoint {checkpoint_path}')
                    if available_wandb is not None:
                        try:
                            available_wandb.save(checkpoint_path)
                        except OSError as exc:
                            print(f'[wandb] Skipping save for {checkpoint_path}: {exc}')

            if optimizer_step >= config.total_steps:
                break
    finally:
        pbar.close()
        if available_wandb is not None and rank == 0:
            available_wandb.finish()
        if world_size > 1:
            cleanup_ddp()

    if rank == 0:
        final_path = os.path.join(config.save_path, 'latest.pt')
        save_checkpoint(
            model,
            optimizer,
            final_path,
            scaler=scaler,
            scheduler_state={'step_count': scheduler.step_count},
            step=optimizer_step,
            tokens_seen=tokens_seen,
            config_fingerprint=config_fingerprint,
            ema_state=ema.state_dict() if ema is not None else None,
        )
        print(f'Saved final checkpoint {final_path}')
        return final_path
    return ""


# ============================================================================
# Example Usage & Entry Point
# ============================================================================


if __name__ == '__main__':
    # Configure for Kaggle T4 x2 GPU setup
    example_config = get_config('spherelm_300m')

    # Kaggle-optimized overrides
    example_config.total_steps = 100000  # IMPORTANT: Set total training steps
    example_config.learning_rate = 2.5e-5
    example_config.warmup_steps = 5000  # Increased from 1500 (5% of total_steps)
    example_config.micro_batch_size = 6
    example_config.gradient_accumulation = 32
    example_config.activation_checkpointing = True
    example_config.precision = 'bf16' if torch.cuda.is_available() else 'fp16'
    example_config.max_seq_len = 512
    example_config.vocab_size = 50432
    example_config.clip_grad_norm = 1.0
    example_config.save_path = '/kaggle/working/spherelm-300m'

    # Dynamic K configuration (sphere)
    example_config.use_dynamic_k = True  # Enable dynamic K selection
    example_config.K_min = 2  # Minimum sphere tokens per sample
    example_config.K_max = 16  # Maximum sphere tokens per sample

    # Cube Memory configuration
    example_config.use_cube_memory = True  # Enable external cube memory
    example_config.cube_grid_size = 32  # 32^3 = 32,768 cells
    example_config.d_cube = 128  # Embedding dim per cell
    example_config.cube_subcube_size = 3  # 3x3x3 = 27 embeddings per sub-cube
    example_config.cube_K_max = 8  # Max sub-cubes to pick
    example_config.cube_K_min = 1  # Min sub-cubes to pick
    example_config.cube_use_dynamic_k = True  # Dynamic K for cube access
    example_config.cube_token_mode = 'pooled'  # Compress 27 → 1 token per sub-cube

    # Dataset configuration - CRITICAL for Kaggle
    example_config.dataset_name = 'monology/pile-uncopyrighted'  # Streaming-compatible
    example_config.train_split = 'train'
    example_config.shuffle_buffer = 1000  # Reduced to save memory
    example_config.train_num_workers = 0  # Set to 0 for Kaggle to avoid multiprocessing issues

    # CRITICAL: Disable DDP for Kaggle - use DataParallel instead
    # DataParallel works in single process, better for Kaggle notebook environment
    example_config.use_ddp = False

    example_args = TrainingArgs(
        seed=42,
        use_wandb=False,
        project_name='SphereLM-Kaggle',
        max_eval_batches=50,
        max_test_batches=50,
        model_preset='spherelm_300m',
        world_size=1,  # Always 1 for DataParallel (no process spawning)
        local_rank=0,
    )

    # Run training
    run_training(example_config, example_args)
