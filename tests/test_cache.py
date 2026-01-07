"""Tests for activation caching module.

Tests cover:
- CacheMetadata
- ActivationCache initialization
- In-memory caching
- Disk-based caching (HDF5)
- CachedActivationDataset
- StreamingActivationDataset
- DataLoader creation

Note: Tests use mocked models to avoid downloading large model weights.
"""

import pytest
import torch
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from genomecircuits.models.cache import (
    CacheMetadata,
    ActivationCache,
    CachedActivationDataset,
    StreamingActivationDataset,
    create_activation_dataloader,
)


# ============================================================================
# Test CacheMetadata
# ============================================================================

class TestCacheMetadata:
    """Tests for CacheMetadata dataclass."""

    def test_metadata_creation(self):
        """Test basic metadata creation."""
        metadata = CacheMetadata(
            model_name="test-model",
            layer=0,
            component="residual",
            hidden_size=768,
            num_sequences=100,
            total_tokens=10000,
            dtype="torch.float16",
            created_at="2026-01-06",
        )

        assert metadata.model_name == "test-model"
        assert metadata.layer == 0
        assert metadata.component == "residual"
        assert metadata.hidden_size == 768
        assert metadata.num_sequences == 100
        assert metadata.total_tokens == 10000


# ============================================================================
# Test ActivationCache Initialization
# ============================================================================

class TestActivationCacheInit:
    """Tests for ActivationCache initialization."""

    def test_init_default(self, tmp_path):
        """Test initialization with defaults."""
        cache = ActivationCache(cache_dir=tmp_path)

        assert cache.cache_dir == tmp_path
        assert cache.max_memory_gb == 8.0
        assert cache.dtype == torch.float16

    def test_init_custom(self, tmp_path):
        """Test initialization with custom parameters."""
        cache = ActivationCache(
            cache_dir=tmp_path,
            max_memory_gb=4.0,
            dtype=torch.float32,
        )

        assert cache.max_memory_gb == 4.0
        assert cache.dtype == torch.float32

    def test_cache_dir_created(self, tmp_path):
        """Test that cache directory is created."""
        cache_dir = tmp_path / "new_cache_dir"
        cache = ActivationCache(cache_dir=cache_dir)

        assert cache_dir.exists()


# ============================================================================
# Test Cache Key Generation
# ============================================================================

class TestCacheKeyGeneration:
    """Tests for cache key generation."""

    def test_get_cache_key(self, tmp_path):
        """Test cache key is deterministic."""
        cache = ActivationCache(cache_dir=tmp_path)

        key1 = cache._get_cache_key("model", 0, "residual", "hash123")
        key2 = cache._get_cache_key("model", 0, "residual", "hash123")

        assert key1 == key2
        assert len(key1) == 16  # MD5 truncated to 16 chars

    def test_get_cache_key_different(self, tmp_path):
        """Test different inputs produce different keys."""
        cache = ActivationCache(cache_dir=tmp_path)

        key1 = cache._get_cache_key("model", 0, "residual", "hash123")
        key2 = cache._get_cache_key("model", 1, "residual", "hash123")
        key3 = cache._get_cache_key("model", 0, "mlp", "hash123")

        assert key1 != key2
        assert key1 != key3
        assert key2 != key3


# ============================================================================
# Test Memory Estimation
# ============================================================================

class TestMemoryEstimation:
    """Tests for memory usage estimation."""

    def test_estimate_memory_float16(self, tmp_path):
        """Test memory estimation for float16."""
        cache = ActivationCache(cache_dir=tmp_path)

        # 1M elements * 2 bytes = 2MB = 0.00186 GB
        shape = (1000, 1000)
        mem = cache._estimate_memory_usage(shape, torch.float16)

        expected = (1000 * 1000 * 2) / (1024**3)
        assert abs(mem - expected) < 1e-10

    def test_estimate_memory_float32(self, tmp_path):
        """Test memory estimation for float32."""
        cache = ActivationCache(cache_dir=tmp_path)

        shape = (1000, 1000)
        mem = cache._estimate_memory_usage(shape, torch.float32)

        expected = (1000 * 1000 * 4) / (1024**3)
        assert abs(mem - expected) < 1e-10


# ============================================================================
# Test In-Memory Caching
# ============================================================================

class TestInMemoryCaching:
    """Tests for in-memory caching."""

    def test_save_to_memory(self, tmp_path):
        """Test saving activations to memory."""
        cache = ActivationCache(cache_dir=tmp_path)

        # Create mock backbone
        backbone = MagicMock()
        backbone.config.model_name = "test-model"

        activations = torch.randn(1000, 768)
        cache_key = "test_key"

        cache._save_to_memory(cache_key, activations, backbone, layer=0, component="residual")

        assert cache_key in cache._memory_cache
        assert cache_key in cache._metadata
        assert cache._metadata[cache_key].layer == 0

    def test_load_from_memory(self, tmp_path):
        """Test loading activations from memory."""
        cache = ActivationCache(cache_dir=tmp_path)

        # Manually add to cache
        activations = torch.randn(1000, 768)
        cache._memory_cache["test_key"] = activations

        loaded = cache.load("test_key")

        assert torch.equal(loaded, activations)

    def test_is_cached_memory(self, tmp_path):
        """Test checking if key is cached in memory."""
        cache = ActivationCache(cache_dir=tmp_path)

        assert not cache._is_cached("test_key")

        cache._memory_cache["test_key"] = torch.randn(100, 768)

        assert cache._is_cached("test_key")


# ============================================================================
# Test Disk Caching
# ============================================================================

class TestDiskCaching:
    """Tests for disk-based (HDF5) caching."""

    def test_save_to_disk(self, tmp_path):
        """Test saving activations to disk."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test-model"

        activations = torch.randn(1000, 768)
        cache_key = "disk_test_key"

        cache._save_to_disk(cache_key, activations, backbone, layer=0, component="residual")

        cache_path = cache._get_cache_path(cache_key)
        assert cache_path.exists()

    def test_load_from_disk(self, tmp_path):
        """Test loading activations from disk."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test-model"

        activations = torch.randn(1000, 768)
        cache_key = "disk_test_key"

        cache._save_to_disk(cache_key, activations, backbone, layer=0, component="residual")

        loaded = cache.load(cache_key)

        assert loaded.shape == activations.shape
        assert torch.allclose(loaded, activations, atol=1e-6)

    def test_is_cached_disk(self, tmp_path):
        """Test checking if key is cached on disk."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test-model"

        cache_key = "disk_test_key"
        assert not cache._is_cached(cache_key)

        activations = torch.randn(100, 768)
        cache._save_to_disk(cache_key, activations, backbone, layer=0, component="residual")

        assert cache._is_cached(cache_key)

    def test_load_not_found(self, tmp_path):
        """Test loading non-existent cache raises error."""
        cache = ActivationCache(cache_dir=tmp_path)

        with pytest.raises(KeyError):
            cache.load("nonexistent_key")


# ============================================================================
# Test Metadata
# ============================================================================

class TestMetadataOperations:
    """Tests for metadata operations."""

    def test_get_metadata_memory(self, tmp_path):
        """Test getting metadata from memory cache."""
        cache = ActivationCache(cache_dir=tmp_path)

        backbone = MagicMock()
        backbone.config.model_name = "test-model"

        activations = torch.randn(1000, 768)
        cache._save_to_memory("test_key", activations, backbone, layer=5, component="mlp")

        metadata = cache.get_metadata("test_key")

        assert metadata.model_name == "test-model"
        assert metadata.layer == 5
        assert metadata.component == "mlp"
        assert metadata.hidden_size == 768
        assert metadata.total_tokens == 1000

    def test_get_metadata_disk(self, tmp_path):
        """Test getting metadata from disk cache."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "disk-model"

        activations = torch.randn(500, 512)
        cache._save_to_disk("disk_key", activations, backbone, layer=3, component="attention")

        metadata = cache.get_metadata("disk_key")

        assert metadata.model_name == "disk-model"
        assert metadata.layer == 3
        assert metadata.component == "attention"
        assert metadata.hidden_size == 512
        assert metadata.total_tokens == 500

    def test_get_metadata_not_found(self, tmp_path):
        """Test getting metadata for non-existent cache."""
        cache = ActivationCache(cache_dir=tmp_path)

        with pytest.raises(KeyError):
            cache.get_metadata("nonexistent")


# ============================================================================
# Test Cache Management
# ============================================================================

class TestCacheManagement:
    """Tests for cache management operations."""

    def test_clear_memory(self, tmp_path):
        """Test clearing memory cache."""
        cache = ActivationCache(cache_dir=tmp_path)

        cache._memory_cache["key1"] = torch.randn(100, 768)
        cache._memory_cache["key2"] = torch.randn(100, 768)

        cache.clear_memory()

        assert len(cache._memory_cache) == 0
        assert len(cache._metadata) == 0

    def test_clear_disk(self, tmp_path):
        """Test clearing disk cache."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test"

        activations = torch.randn(100, 768)
        cache._save_to_disk("key1", activations, backbone, 0, "residual")
        cache._save_to_disk("key2", activations, backbone, 1, "residual")

        assert len(list(tmp_path.glob("activations_*.h5"))) == 2

        cache.clear_disk()

        assert len(list(tmp_path.glob("activations_*.h5"))) == 0

    def test_list_caches(self, tmp_path):
        """Test listing all caches."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test"

        activations = torch.randn(100, 768)

        # Add memory cache
        cache._memory_cache["memory_key"] = activations

        # Add disk cache
        cache._save_to_disk("disk_key", activations, backbone, 0, "residual")

        keys = cache.list_caches()

        assert "memory_key" in keys
        assert "disk_key" in keys


# ============================================================================
# Test CachedActivationDataset
# ============================================================================

class TestCachedActivationDataset:
    """Tests for CachedActivationDataset."""

    def test_dataset_length(self, tmp_path):
        """Test dataset length."""
        cache = ActivationCache(cache_dir=tmp_path)
        activations = torch.randn(1000, 768)
        cache._memory_cache["test_key"] = activations

        dataset = CachedActivationDataset(cache, "test_key", shuffle=False)

        assert len(dataset) == 1000

    def test_dataset_getitem(self, tmp_path):
        """Test dataset item access."""
        cache = ActivationCache(cache_dir=tmp_path)
        activations = torch.randn(100, 768)
        cache._memory_cache["test_key"] = activations

        dataset = CachedActivationDataset(cache, "test_key", shuffle=False)

        item = dataset[0]
        assert item.shape == (768,)
        assert torch.equal(item, activations[0])

    def test_dataset_shuffle(self, tmp_path):
        """Test that shuffle changes order."""
        cache = ActivationCache(cache_dir=tmp_path)
        activations = torch.arange(100).unsqueeze(1).float()
        cache._memory_cache["test_key"] = activations

        dataset = CachedActivationDataset(cache, "test_key", shuffle=True)

        # Check that indices are shuffled
        first_items = [dataset[i].item() for i in range(10)]
        assert first_items != list(range(10))


# ============================================================================
# Test StreamingActivationDataset
# ============================================================================

class TestStreamingActivationDataset:
    """Tests for StreamingActivationDataset."""

    def test_streaming_length(self, tmp_path):
        """Test streaming dataset length."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test"

        activations = torch.randn(1000, 768)
        cache._save_to_disk("stream_key", activations, backbone, 0, "residual")

        dataset = StreamingActivationDataset(cache, "stream_key", chunk_size=100)

        assert len(dataset) == 1000

    def test_streaming_iteration(self, tmp_path):
        """Test streaming dataset iteration."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test"

        activations = torch.randn(100, 64)
        cache._save_to_disk("stream_key", activations, backbone, 0, "residual")

        dataset = StreamingActivationDataset(cache, "stream_key", chunk_size=20)

        count = 0
        for item in dataset:
            assert item.shape == (64,)
            count += 1
            if count >= 50:  # Don't iterate all for speed
                break

        assert count == 50


# ============================================================================
# Test DataLoader Creation
# ============================================================================

class TestDataLoaderCreation:
    """Tests for DataLoader creation helper."""

    def test_create_dataloader(self, tmp_path):
        """Test creating a standard DataLoader."""
        cache = ActivationCache(cache_dir=tmp_path)
        activations = torch.randn(1000, 768)
        cache._memory_cache["test_key"] = activations

        loader = create_activation_dataloader(
            cache,
            "test_key",
            batch_size=32,
            num_workers=0,
            streaming=False,
        )

        batch = next(iter(loader))
        assert batch.shape == (32, 768)

    def test_create_streaming_dataloader(self, tmp_path):
        """Test creating a streaming DataLoader."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        backbone = MagicMock()
        backbone.config.model_name = "test"

        activations = torch.randn(1000, 768)
        cache._save_to_disk("stream_key", activations, backbone, 0, "residual")

        loader = create_activation_dataloader(
            cache,
            "stream_key",
            batch_size=32,
            num_workers=0,
            streaming=True,
        )

        batch = next(iter(loader))
        assert batch.shape == (32, 768)


# ============================================================================
# Test Full Caching Workflow (with mocked backbone)
# ============================================================================

class TestCachingWorkflow:
    """Integration tests for the full caching workflow."""

    @pytest.fixture
    def mock_backbone(self):
        """Create a mock backbone for testing."""
        backbone = MagicMock()
        backbone.config.model_name = "test-model"
        backbone.hidden_size = 768

        # Mock the hooks_context manager
        @patch.object(backbone, "hooks_context")
        def setup_hooks(mock_hooks):
            from contextlib import contextmanager

            @contextmanager
            def hooks_context_fn(layers, components):
                # Set up mock activations
                for layer in layers:
                    for comp in components:
                        hook_name = f"layer_{layer}_{comp}"
                        backbone._hook_activations = {
                            hook_name: torch.randn(4, 20, 768)  # batch, seq, hidden
                        }
                yield backbone

            mock_hooks.return_value.__enter__ = lambda s: hooks_context_fn([], []).__enter__()
            mock_hooks.return_value.__exit__ = lambda s, *args: None

            return backbone

        # Simpler approach - just setup the context manager
        from contextlib import contextmanager

        @contextmanager
        def mock_hooks_context(layers, components):
            for layer in layers:
                for comp in components:
                    hook_name = f"layer_{layer}_{comp}"
                    backbone._hook_activations = {
                        hook_name: torch.randn(4, 20, 768)
                    }
            yield backbone
            backbone._hook_activations = {}

        backbone.hooks_context = mock_hooks_context
        backbone.forward = MagicMock()

        return backbone

    def test_cache_activations_memory(self, tmp_path, mock_backbone):
        """Test caching activations to memory."""
        cache = ActivationCache(cache_dir=tmp_path, max_memory_gb=10.0)

        sequences = ["ATCG" * 50 for _ in range(10)]

        cache_keys = cache.cache_activations(
            mock_backbone,
            sequences,
            layers=[0],
            components=["residual"],
            batch_size=4,
            use_disk=False,
            show_progress=False,
        )

        assert (0, "residual") in cache_keys
        cache_key = cache_keys[(0, "residual")]
        assert cache._is_cached(cache_key)

    def test_cache_activations_disk(self, tmp_path, mock_backbone):
        """Test caching activations to disk."""
        cache = ActivationCache(cache_dir=tmp_path, dtype=torch.float32)

        sequences = ["ATCG" * 50 for _ in range(10)]

        cache_keys = cache.cache_activations(
            mock_backbone,
            sequences,
            layers=[0],
            components=["residual"],
            batch_size=4,
            use_disk=True,
            show_progress=False,
        )

        cache_key = cache_keys[(0, "residual")]
        cache_path = cache._get_cache_path(cache_key)
        assert cache_path.exists()
