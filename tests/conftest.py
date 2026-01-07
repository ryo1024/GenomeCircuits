"""
PyTest configuration and fixtures for GenomeCircuits tests.

This module provides shared fixtures for testing:
- DNA sequence generation
- Mock model activations
- SAE fixtures
- Temporary data fixtures
"""

import pytest
import numpy as np
import torch
from typing import Generator, Dict, Any
from pathlib import Path


# ============================================================================
# Constants
# ============================================================================

DNA_ALPHABET = ['A', 'C', 'G', 'T']
NUCLEOTIDE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
IDX_TO_NUCLEOTIDE = {v: k for k, v in NUCLEOTIDE_TO_IDX.items()}


# ============================================================================
# DNA Sequence Fixtures
# ============================================================================

@pytest.fixture
def random_dna_sequence() -> str:
    """Generate a random DNA sequence of length 1000."""
    np.random.seed(42)
    return ''.join(np.random.choice(DNA_ALPHABET, size=1000))


@pytest.fixture
def short_dna_sequence() -> str:
    """A short DNA sequence for quick tests."""
    return "ATCGATCGATCGATCGATCG"


@pytest.fixture
def promoter_like_sequence() -> str:
    """A synthetic sequence with promoter-like elements (TATA box, GC-rich regions)."""
    # Contains TATA box and GC-rich region
    return "GCGCGCGCATATAAAGCGCGCGC" + "ATCG" * 50


@pytest.fixture
def enhancer_like_sequence() -> str:
    """A synthetic sequence with enhancer-like elements (TF binding motifs)."""
    # Contains common TF binding motifs
    return "GATA" + "ATCG" * 10 + "CACGTG" + "ATCG" * 10 + "TGACGTCA"


@pytest.fixture
def batch_dna_sequences() -> list:
    """Generate a batch of random DNA sequences for batch testing."""
    np.random.seed(42)
    return [''.join(np.random.choice(DNA_ALPHABET, size=500)) for _ in range(8)]


# ============================================================================
# Model Configuration Fixtures
# ============================================================================

@pytest.fixture
def model_config() -> Dict[str, Any]:
    """Default model configuration for testing."""
    return {
        'model_name': 'InstaDeepAI/nucleotide-transformer-500m-1000g',
        'hidden_dim': 768,
        'num_layers': 24,
        'num_heads': 12,
        'max_seq_len': 1000,
    }


@pytest.fixture
def sae_config() -> Dict[str, Any]:
    """Default SAE configuration for testing."""
    return {
        'input_dim': 768,
        'hidden_dim': 8192,  # ~10x expansion
        'sparsity_type': 'topk',
        'k': 48,
        'learning_rate': 1e-4,
        'tied_weights': False,
    }


@pytest.fixture
def small_sae_config() -> Dict[str, Any]:
    """Small SAE config for fast unit tests."""
    return {
        'input_dim': 64,
        'hidden_dim': 256,
        'sparsity_type': 'topk',
        'k': 8,
        'learning_rate': 1e-4,
        'tied_weights': False,
    }


# ============================================================================
# Activation Fixtures
# ============================================================================

@pytest.fixture
def mock_activations() -> torch.Tensor:
    """Generate mock model activations (batch=4, seq_len=100, hidden=768)."""
    torch.manual_seed(42)
    return torch.randn(4, 100, 768)


@pytest.fixture
def small_mock_activations() -> torch.Tensor:
    """Small mock activations for unit tests (batch=2, seq_len=20, hidden=64)."""
    torch.manual_seed(42)
    return torch.randn(2, 20, 64)


@pytest.fixture
def sparse_activations() -> torch.Tensor:
    """Generate sparse mock activations for SAE testing."""
    torch.manual_seed(42)
    activations = torch.zeros(4, 100, 256)
    # Set ~10% of values to non-zero
    mask = torch.rand_like(activations) < 0.1
    activations[mask] = torch.randn(mask.sum())
    return activations


# ============================================================================
# Data Path Fixtures
# ============================================================================

@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Create temporary directory for test data."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def tmp_model_dir(tmp_path: Path) -> Path:
    """Create temporary directory for model checkpoints."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


@pytest.fixture
def tmp_cache_dir(tmp_path: Path) -> Path:
    """Create temporary directory for activation cache."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    return cache_dir


# ============================================================================
# Mock Data Fixtures
# ============================================================================

@pytest.fixture
def mock_atac_data() -> Dict[str, np.ndarray]:
    """Generate mock ATAC-seq data for probe testing."""
    np.random.seed(42)
    n_samples = 100
    return {
        'features': np.random.randn(n_samples, 768).astype(np.float32),
        'labels': np.random.randint(0, 2, size=n_samples).astype(np.float32),
    }


@pytest.fixture
def mock_chip_data() -> Dict[str, np.ndarray]:
    """Generate mock ChIP-seq data for multi-modal testing."""
    np.random.seed(42)
    n_samples = 100
    return {
        'features': np.random.randn(n_samples, 768).astype(np.float32),
        'labels': np.random.randn(n_samples).astype(np.float32),  # Continuous signal
    }


# ============================================================================
# Device Fixtures
# ============================================================================

@pytest.fixture
def device() -> torch.device:
    """Get available device (CUDA if available, else CPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def cpu_device() -> torch.device:
    """Force CPU device for deterministic tests."""
    return torch.device('cpu')


# ============================================================================
# Utility Functions (available via conftest import)
# ============================================================================

def one_hot_encode(sequence: str) -> np.ndarray:
    """One-hot encode a DNA sequence."""
    encoding = np.zeros((len(sequence), 4), dtype=np.float32)
    for i, nucleotide in enumerate(sequence):
        if nucleotide in NUCLEOTIDE_TO_IDX:
            encoding[i, NUCLEOTIDE_TO_IDX[nucleotide]] = 1.0
    return encoding


def generate_random_sequence(length: int, seed: int = None) -> str:
    """Generate a random DNA sequence of specified length."""
    if seed is not None:
        np.random.seed(seed)
    return ''.join(np.random.choice(DNA_ALPHABET, size=length))


def create_mock_feature_activations(
    n_features: int,
    n_samples: int,
    sparsity: float = 0.1,
    seed: int = 42
) -> torch.Tensor:
    """Create mock sparse feature activations for testing."""
    torch.manual_seed(seed)
    activations = torch.zeros(n_samples, n_features)
    n_active = int(n_features * sparsity)
    for i in range(n_samples):
        active_indices = torch.randperm(n_features)[:n_active]
        activations[i, active_indices] = torch.abs(torch.randn(n_active))
    return activations


# ============================================================================
# PyTest Configuration
# ============================================================================

def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers", "integration: marks integration tests"
    )


def pytest_collection_modifyitems(config, items):
    """Skip GPU tests if no GPU available."""
    if not torch.cuda.is_available():
        skip_gpu = pytest.mark.skip(reason="GPU not available")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)
