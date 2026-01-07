"""Activation Caching for efficient SAE training.

Provides memory-efficient caching of model activations with support for:
- In-memory caching with CPU offloading
- Disk-based caching using HDF5
- Streaming access for large datasets
"""

from __future__ import annotations

import os
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from tqdm import tqdm

from genomecircuits.models.backbone import DNABackbone


@dataclass
class CacheMetadata:
    """Metadata for cached activations."""

    model_name: str
    layer: int
    component: str
    hidden_size: int
    num_sequences: int
    total_tokens: int
    dtype: str
    created_at: str


class ActivationCache:
    """Manages cached activations for SAE training.

    Supports both in-memory and disk-based caching. Disk caching uses HDF5
    for efficient random access and memory mapping.
    """

    def __init__(
        self,
        cache_dir: str | Path = "./cache",
        max_memory_gb: float = 8.0,
        dtype: torch.dtype = torch.float16,
    ):
        """Initialize the activation cache.

        Args:
            cache_dir: Directory for disk-based caches.
            max_memory_gb: Maximum memory for in-memory caching.
            dtype: Data type for stored activations.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_memory_gb = max_memory_gb
        self.dtype = dtype

        # In-memory storage
        self._memory_cache: dict[str, torch.Tensor] = {}
        self._metadata: dict[str, CacheMetadata] = {}

    def _get_cache_key(
        self,
        model_name: str,
        layer: int,
        component: str,
        data_hash: str,
    ) -> str:
        """Generate unique cache key."""
        key_str = f"{model_name}_{layer}_{component}_{data_hash}"
        return hashlib.md5(key_str.encode()).hexdigest()[:16]

    def _get_cache_path(self, cache_key: str) -> Path:
        """Get path for disk cache file."""
        return self.cache_dir / f"activations_{cache_key}.h5"

    def _estimate_memory_usage(self, shape: tuple, dtype: torch.dtype) -> float:
        """Estimate memory usage in GB."""
        bytes_per_element = {
            torch.float16: 2,
            torch.float32: 4,
            torch.bfloat16: 2,
        }.get(dtype, 4)
        total_bytes = np.prod(shape) * bytes_per_element
        return total_bytes / (1024**3)

    def cache_activations(
        self,
        backbone: DNABackbone,
        sequences: Sequence[str],
        layers: list[int],
        components: list[str] = ["residual"],
        batch_size: int = 8,
        use_disk: bool = False,
        data_id: Optional[str] = None,
        show_progress: bool = True,
    ) -> dict[str, str]:
        """Cache activations from backbone model.

        Args:
            backbone: DNA backbone model.
            sequences: DNA sequences to process.
            layers: Layer indices to cache.
            components: Components to cache at each layer.
            batch_size: Processing batch size.
            use_disk: Force disk-based caching.
            data_id: Identifier for this dataset.
            show_progress: Show progress bar.

        Returns:
            Dictionary mapping (layer, component) to cache keys.
        """
        # Generate data hash
        data_hash = hashlib.md5(
            "".join(sequences[:100]).encode()  # Sample for efficiency
        ).hexdigest()[:8]
        if data_id:
            data_hash = f"{data_id}_{data_hash}"

        cache_keys = {}

        for layer in layers:
            for component in components:
                cache_key = self._get_cache_key(
                    backbone.config.model_name,
                    layer,
                    component,
                    data_hash,
                )
                cache_keys[(layer, component)] = cache_key

                # Check if already cached
                if self._is_cached(cache_key):
                    continue

                # Collect activations
                all_activations = []
                iterator = range(0, len(sequences), batch_size)
                if show_progress:
                    iterator = tqdm(
                        iterator,
                        desc=f"Caching layer {layer} {component}",
                        total=len(sequences) // batch_size,
                    )

                with backbone.hooks_context([layer], [component]):
                    for i in iterator:
                        batch = sequences[i : i + batch_size]
                        _ = backbone.forward(sequences=batch)

                        hook_name = f"layer_{layer}_{component}"
                        act = backbone._hook_activations[hook_name]

                        # Flatten to (batch * seq_len, hidden_size)
                        act = act.view(-1, act.shape[-1])
                        all_activations.append(act.cpu().to(self.dtype))

                # Concatenate all activations
                activations = torch.cat(all_activations, dim=0)

                # Decide storage location
                memory_needed = self._estimate_memory_usage(
                    activations.shape, self.dtype
                )

                if use_disk or memory_needed > self.max_memory_gb:
                    self._save_to_disk(cache_key, activations, backbone, layer, component)
                else:
                    self._save_to_memory(cache_key, activations, backbone, layer, component)

        return cache_keys

    def _is_cached(self, cache_key: str) -> bool:
        """Check if activations are already cached."""
        if cache_key in self._memory_cache:
            return True
        if self._get_cache_path(cache_key).exists():
            return True
        return False

    def _save_to_memory(
        self,
        cache_key: str,
        activations: torch.Tensor,
        backbone: DNABackbone,
        layer: int,
        component: str,
    ) -> None:
        """Save activations to in-memory cache."""
        self._memory_cache[cache_key] = activations
        self._metadata[cache_key] = CacheMetadata(
            model_name=backbone.config.model_name,
            layer=layer,
            component=component,
            hidden_size=activations.shape[-1],
            num_sequences=-1,  # Unknown at token level
            total_tokens=activations.shape[0],
            dtype=str(self.dtype),
            created_at=str(np.datetime64("now")),
        )

    def _save_to_disk(
        self,
        cache_key: str,
        activations: torch.Tensor,
        backbone: DNABackbone,
        layer: int,
        component: str,
    ) -> None:
        """Save activations to disk using HDF5."""
        cache_path = self._get_cache_path(cache_key)

        with h5py.File(cache_path, "w") as f:
            # Store activations
            f.create_dataset(
                "activations",
                data=activations.numpy(),
                chunks=(min(10000, activations.shape[0]), activations.shape[-1]),
                compression="gzip",
                compression_opts=4,
            )

            # Store metadata
            f.attrs["model_name"] = backbone.config.model_name
            f.attrs["layer"] = layer
            f.attrs["component"] = component
            f.attrs["hidden_size"] = activations.shape[-1]
            f.attrs["total_tokens"] = activations.shape[0]
            f.attrs["dtype"] = str(self.dtype)
            f.attrs["created_at"] = str(np.datetime64("now"))

    def load(
        self,
        cache_key: str,
        mmap: bool = True,
    ) -> torch.Tensor:
        """Load cached activations.

        Args:
            cache_key: Cache key from cache_activations.
            mmap: Use memory mapping for disk cache.

        Returns:
            Activation tensor.
        """
        # Check memory cache first
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        # Load from disk
        cache_path = self._get_cache_path(cache_key)
        if not cache_path.exists():
            raise KeyError(f"Cache not found: {cache_key}")

        with h5py.File(cache_path, "r") as f:
            if mmap:
                # Memory-mapped access
                activations = torch.from_numpy(f["activations"][:])
            else:
                activations = torch.from_numpy(np.array(f["activations"]))

        return activations.to(self.dtype)

    def get_dataset(
        self,
        cache_key: str,
        shuffle: bool = True,
    ) -> "CachedActivationDataset":
        """Get PyTorch dataset for cached activations.

        Args:
            cache_key: Cache key.
            shuffle: Whether to shuffle data.

        Returns:
            Dataset for training.
        """
        return CachedActivationDataset(self, cache_key, shuffle)

    def get_streaming_dataset(
        self,
        cache_key: str,
        chunk_size: int = 10000,
    ) -> "StreamingActivationDataset":
        """Get streaming dataset for large caches.

        Args:
            cache_key: Cache key.
            chunk_size: Number of samples to load at a time.

        Returns:
            Iterable dataset for training.
        """
        return StreamingActivationDataset(self, cache_key, chunk_size)

    def get_metadata(self, cache_key: str) -> CacheMetadata:
        """Get metadata for cached activations."""
        if cache_key in self._metadata:
            return self._metadata[cache_key]

        cache_path = self._get_cache_path(cache_key)
        if not cache_path.exists():
            raise KeyError(f"Cache not found: {cache_key}")

        with h5py.File(cache_path, "r") as f:
            return CacheMetadata(
                model_name=f.attrs["model_name"],
                layer=int(f.attrs["layer"]),
                component=f.attrs["component"],
                hidden_size=int(f.attrs["hidden_size"]),
                num_sequences=-1,
                total_tokens=int(f.attrs["total_tokens"]),
                dtype=f.attrs["dtype"],
                created_at=f.attrs["created_at"],
            )

    def clear_memory(self) -> None:
        """Clear in-memory cache."""
        self._memory_cache.clear()
        self._metadata.clear()

    def clear_disk(self) -> None:
        """Clear disk cache."""
        for path in self.cache_dir.glob("activations_*.h5"):
            path.unlink()

    def list_caches(self) -> list[str]:
        """List all available cache keys."""
        keys = list(self._memory_cache.keys())

        # Add disk caches
        for path in self.cache_dir.glob("activations_*.h5"):
            key = path.stem.replace("activations_", "")
            if key not in keys:
                keys.append(key)

        return keys


class CachedActivationDataset(Dataset):
    """PyTorch Dataset for cached activations."""

    def __init__(
        self,
        cache: ActivationCache,
        cache_key: str,
        shuffle: bool = True,
    ):
        self.cache = cache
        self.cache_key = cache_key
        self.activations = cache.load(cache_key)

        if shuffle:
            self._indices = torch.randperm(len(self.activations))
        else:
            self._indices = torch.arange(len(self.activations))

    def __len__(self) -> int:
        return len(self.activations)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.activations[self._indices[idx]]


class StreamingActivationDataset(IterableDataset):
    """Streaming dataset for large activation caches."""

    def __init__(
        self,
        cache: ActivationCache,
        cache_key: str,
        chunk_size: int = 10000,
    ):
        self.cache = cache
        self.cache_key = cache_key
        self.chunk_size = chunk_size
        self.cache_path = cache._get_cache_path(cache_key)

        # Get total size
        with h5py.File(self.cache_path, "r") as f:
            self.total_size = f["activations"].shape[0]

    def __iter__(self) -> Iterator[torch.Tensor]:
        with h5py.File(self.cache_path, "r") as f:
            activations = f["activations"]

            # Generate random order of chunks
            n_chunks = (self.total_size + self.chunk_size - 1) // self.chunk_size
            chunk_order = torch.randperm(n_chunks).tolist()

            for chunk_idx in chunk_order:
                start = chunk_idx * self.chunk_size
                end = min(start + self.chunk_size, self.total_size)

                chunk_data = torch.from_numpy(activations[start:end])

                # Shuffle within chunk
                perm = torch.randperm(len(chunk_data))

                for i in perm:
                    yield chunk_data[i]

    def __len__(self) -> int:
        return self.total_size


def create_activation_dataloader(
    cache: ActivationCache,
    cache_key: str,
    batch_size: int = 2048,
    num_workers: int = 0,
    streaming: bool = False,
    **kwargs,
) -> DataLoader:
    """Create DataLoader for cached activations.

    Args:
        cache: ActivationCache instance.
        cache_key: Cache key for activations.
        batch_size: Batch size for training.
        num_workers: Number of worker processes.
        streaming: Use streaming dataset for large caches.
        **kwargs: Additional DataLoader arguments.

    Returns:
        Configured DataLoader.
    """
    if streaming:
        dataset = cache.get_streaming_dataset(cache_key)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            **kwargs,
        )
    else:
        dataset = cache.get_dataset(cache_key)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            **kwargs,
        )
