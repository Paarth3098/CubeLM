"""
Dataset helpers for benchmarks.

Provides a uniform DataLoader interface for:
  - WikiText-2/103  (perplexity + ablation training)
  - AG News         (topology validation, labeled)
  - TinyStories     (small model training)
  - Random data     (fallback when datasets unavailable)

All loaders return batches of {input_ids: (B, S), labels: (B, S)}.
Labeled loaders also return {label: (B,), label_name: list[str]}.
"""

import os
import math
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader


# ── Dataset Implementations ──


class TokenizedTextDataset(Dataset):
    """Chunks tokenized text into fixed-length sequences."""

    def __init__(
        self,
        token_ids: torch.Tensor,
        seq_len: int,
        max_vocab_size: Optional[int] = None,
    ):
        self.seq_len = seq_len

        # Clamp token IDs that exceed the model's vocab_size
        if max_vocab_size is not None:
            oob_mask = token_ids >= max_vocab_size
            n_clamped = oob_mask.sum().item()
            if n_clamped > 0:
                print(f"[data] Warning: clamped {n_clamped} tokens "
                      f"to vocab_size={max_vocab_size}")
                token_ids = token_ids.clamp(max=max_vocab_size - 1)

        # Drop last incomplete chunk
        n_chunks = len(token_ids) // seq_len
        self.data = token_ids[: n_chunks * seq_len].view(n_chunks, seq_len)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        return {'input_ids': chunk, 'labels': chunk}


class LabeledTextDataset(Dataset):
    """Dataset with text + label for topology/routing benchmarks."""

    def __init__(
        self,
        texts: list,
        labels: list,
        label_names: list,
        tokenizer,
        seq_len: int,
        max_vocab_size: Optional[int] = None,
    ):
        self.seq_len = seq_len
        self.label_names = label_names
        self.items = []
        n_clamped_total = 0

        for text, label in zip(texts, labels):
            ids = tokenizer.encode(text, add_special_tokens=False)[:seq_len]
            if len(ids) < 16:  # skip very short
                continue

            # Clamp token IDs that exceed the model's vocab_size
            if max_vocab_size is not None:
                clamped = [min(t, max_vocab_size - 1) for t in ids]
                n_clamped_total += sum(
                    1 for orig, new in zip(ids, clamped) if orig != new
                )
                ids = clamped

            # Pad to seq_len
            ids = ids + [tokenizer.pad_token_id or 0] * (seq_len - len(ids))
            self.items.append({
                'input_ids': torch.tensor(ids, dtype=torch.long),
                'labels': torch.tensor(ids, dtype=torch.long),
                'label': label,
                'label_name': label_names[label],
            })

        if n_clamped_total > 0:
            print(f"[data] Warning: clamped {n_clamped_total} tokens "
                  f"to vocab_size={max_vocab_size}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class RandomDataset(Dataset):
    """Fallback: random token IDs (for smoke tests when no dataset available)."""

    def __init__(self, vocab_size: int, seq_len: int, n_samples: int = 5000):
        self.data = torch.randint(0, vocab_size, (n_samples, seq_len))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx]
        return {'input_ids': chunk, 'labels': chunk}


# ── Loader Factories ──


def _try_import_datasets():
    try:
        import datasets as hf_datasets
        return hf_datasets
    except ImportError:
        return None


def _try_import_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer
    except ImportError:
        return None


def _get_tokenizer(name: str = 'gpt2'):
    """Load a tokenizer, or return None if transformers is unavailable."""
    AutoTokenizer = _try_import_tokenizer()
    if AutoTokenizer is None:
        return None
    tok = AutoTokenizer.from_pretrained(name)
    tok.model_max_length = 1_000_000  # We handle seq_len ourselves via chunking
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_wikitext(
    variant: str = '2',
    split: str = 'train',
    seq_len: int = 256,
    batch_size: int = 8,
    tokenizer_name: str = 'gpt2',
    max_vocab_size: Optional[int] = None,
) -> Optional[DataLoader]:
    """Load WikiText-2 or WikiText-103."""
    hf = _try_import_datasets()
    tok = _get_tokenizer(tokenizer_name)
    if hf is None or tok is None:
        print(f"[data] Cannot load WikiText-{variant}: "
              "install datasets + transformers")
        return None

    dataset_name = f'wikitext-{variant}-raw-v1'
    ds = hf.load_dataset('wikitext', dataset_name, split=split)

    # Tokenize and concatenate all text
    all_ids = []
    for row in ds:
        text = row['text'].strip()
        if text:
            all_ids.extend(tok.encode(text, add_special_tokens=False))

    token_ids = torch.tensor(all_ids, dtype=torch.long)
    print(f"[data] WikiText-{variant} {split}: "
          f"{len(token_ids):,} tokens -> {len(token_ids)//seq_len} chunks")

    dataset = TokenizedTextDataset(token_ids, seq_len, max_vocab_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'),
                      drop_last=True, num_workers=0)


def load_ag_news(
    split: str = 'test',
    seq_len: int = 256,
    batch_size: int = 8,
    tokenizer_name: str = 'gpt2',
    max_samples: int = 2000,
    max_vocab_size: Optional[int] = None,
) -> Optional[DataLoader]:
    """Load AG News (4 categories) for topology benchmarks."""
    hf = _try_import_datasets()
    tok = _get_tokenizer(tokenizer_name)
    if hf is None or tok is None:
        print("[data] Cannot load AG News: install datasets + transformers")
        return None

    ds = hf.load_dataset('ag_news', split=split)
    label_names = ['World', 'Sports', 'Business', 'Sci/Tech']

    texts = [row['text'] for row in ds][:max_samples]
    labels = [row['label'] for row in ds][:max_samples]

    dataset = LabeledTextDataset(
        texts, labels, label_names, tok, seq_len, max_vocab_size,
    )
    print(f"[data] AG News {split}: {len(dataset)} samples, "
          f"labels={label_names}")

    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      drop_last=True, num_workers=0)


def load_random(
    vocab_size: int = 32000,
    seq_len: int = 256,
    batch_size: int = 8,
    n_samples: int = 5000,
) -> DataLoader:
    """Fallback random data. Always works, no deps."""
    print(f"[data] Random: {n_samples} samples, "
          f"vocab={vocab_size}, seq_len={seq_len}")
    dataset = RandomDataset(vocab_size, seq_len, n_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      drop_last=True, num_workers=0)


class StreamingTextDataset(torch.utils.data.IterableDataset):
    """Streams tokens from HuggingFace datasets, chunking into fixed-length sequences.

    Never loads the full dataset into memory. Each batch is fresh data
    pulled on-the-fly from a 627B+ token corpus.
    """

    def __init__(self, hf_dataset_iter, tokenizer, seq_len: int,
                 max_vocab_size: Optional[int] = None):
        self.dataset_iter = hf_dataset_iter
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.max_vocab_size = max_vocab_size

    def __iter__(self):
        buffer = []
        for example in self.dataset_iter:
            text = example.get('text', '')
            if not text or not text.strip():
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if self.max_vocab_size:
                ids = [min(t, self.max_vocab_size - 1) for t in ids]
            buffer.extend(ids)

            while len(buffer) >= self.seq_len:
                chunk = torch.tensor(buffer[:self.seq_len], dtype=torch.long)
                buffer = buffer[self.seq_len:]
                yield {'input_ids': chunk, 'labels': chunk}


def load_pile_streaming(
    split: str = 'train',
    seq_len: int = 256,
    batch_size: int = 4,
    tokenizer_name: str = 'gpt2',
    max_vocab_size: Optional[int] = None,
    dataset_name: str = 'cerebras/SlimPajama-627B',
) -> Optional[DataLoader]:
    """Stream from SlimPajama (627B tokens) or similar large corpus.

    No download required — data streams on-the-fly via HuggingFace.
    Falls back to monology/pile-uncopyrighted if SlimPajama unavailable.

    Args:
        split: 'train' or 'validation'
        seq_len: sequence length per chunk
        batch_size: batch size
        tokenizer_name: HuggingFace tokenizer
        max_vocab_size: clamp token IDs to this max
        dataset_name: HuggingFace dataset identifier
    """
    hf = _try_import_datasets()
    tok = _get_tokenizer(tokenizer_name)
    if hf is None or tok is None:
        print("[data] Cannot load streaming dataset: install datasets + transformers")
        return None

    # Try primary dataset, fall back to alternatives
    datasets_to_try = [
        dataset_name,
        'monology/pile-uncopyrighted',
    ]

    ds = None
    for ds_name in datasets_to_try:
        try:
            print(f"[data] Streaming from {ds_name} ({split})...")
            ds = hf.load_dataset(ds_name, split=split, streaming=True, trust_remote_code=True)
            print(f"[data] Connected to {ds_name} ✓")
            break
        except Exception as e:
            print(f"[data] Failed to load {ds_name}: {e}")
            continue

    if ds is None:
        print("[data] All streaming datasets failed. Use --dataset wikitext-103 instead.")
        return None

    # Shuffle with a buffer for diversity
    ds = ds.shuffle(seed=42, buffer_size=10_000)

    streaming_dataset = StreamingTextDataset(
        hf_dataset_iter=ds,
        tokenizer=tok,
        seq_len=seq_len,
        max_vocab_size=max_vocab_size,
    )

    return DataLoader(
        streaming_dataset,
        batch_size=batch_size,
        num_workers=0,  # streaming doesn't benefit from workers
        drop_last=True,
    )


def collate_labeled(batch):
    """Custom collate for labeled datasets (AG News, etc.)."""
    return {
        'input_ids': torch.stack([b['input_ids'] for b in batch]),
        'labels': torch.stack([b['labels'] for b in batch]),
        'label': torch.tensor([b['label'] for b in batch]),
        'label_name': [b['label_name'] for b in batch],
    }
