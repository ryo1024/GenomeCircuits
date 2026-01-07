"""Tests for Feature Statistics and Analysis Module.

Tests cover:
- FeatureStats dataclass
- GlobalStats dataclass
- FeatureAnalyzer initialization
- Batch processing
- Feature statistics computation
- Top activating examples
- K-mer analysis
- Feature correlations
- analyze_features convenience function
"""

import pytest
import torch
import numpy as np
from collections import Counter
from unittest.mock import MagicMock

from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.feature_stats import (
    FeatureStats,
    GlobalStats,
    FeatureAnalyzer,
    analyze_features,
)


# ============================================================================
# Test FeatureStats
# ============================================================================

class TestFeatureStats:
    """Tests for FeatureStats dataclass."""

    def test_stats_creation(self):
        """Test basic stats creation."""
        stats = FeatureStats(
            feature_idx=10,
            activation_frequency=0.05,
            mean_activation=1.5,
            max_activation=5.0,
            std_activation=0.8,
        )

        assert stats.feature_idx == 10
        assert stats.activation_frequency == 0.05
        assert stats.mean_activation == 1.5
        assert stats.max_activation == 5.0
        assert stats.std_activation == 0.8

    def test_stats_defaults(self):
        """Test default values."""
        stats = FeatureStats(
            feature_idx=0,
            activation_frequency=0.0,
            mean_activation=0.0,
            max_activation=0.0,
            std_activation=0.0,
        )

        assert stats.top_sequences == []
        assert stats.top_activations == []
        assert stats.top_positions == []
        assert stats.kmer_counts == {}

    def test_stats_with_top_examples(self):
        """Test stats with top examples."""
        stats = FeatureStats(
            feature_idx=0,
            activation_frequency=0.1,
            mean_activation=1.0,
            max_activation=3.0,
            std_activation=0.5,
            top_sequences=["ATCGATCG", "GCTAGCTA"],
            top_activations=[3.0, 2.5],
            top_positions=[10, 20],
        )

        assert len(stats.top_sequences) == 2
        assert stats.top_activations[0] == 3.0

    def test_stats_to_dict(self):
        """Test conversion to dictionary."""
        stats = FeatureStats(
            feature_idx=5,
            activation_frequency=0.1,
            mean_activation=1.0,
            max_activation=2.0,
            std_activation=0.3,
            kmer_counts={"ATCGAT": 10, "GCTAGC": 5},
        )

        result = stats.to_dict()

        assert isinstance(result, dict)
        assert result["feature_idx"] == 5
        assert result["kmer_counts"] == {"ATCGAT": 10, "GCTAGC": 5}


# ============================================================================
# Test GlobalStats
# ============================================================================

class TestGlobalStats:
    """Tests for GlobalStats dataclass."""

    def test_global_stats_creation(self):
        """Test global stats creation."""
        stats = GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=48.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.8,
        )

        assert stats.total_features == 256
        assert stats.dead_features == 10
        assert stats.dead_feature_fraction == 0.039
        assert stats.mean_l0_sparsity == 48.0


# ============================================================================
# Mock SAE Fixture
# ============================================================================

@pytest.fixture
def mock_sae():
    """Create mock SAE for testing."""
    sae = MagicMock(spec=SparseAutoencoder)
    sae.hidden_dim = 256
    sae.input_dim = 64

    def get_features(x):
        if x.dim() == 2:
            batch_size = x.shape[0]
            features = torch.relu(torch.randn(batch_size, 256))
        else:
            batch_size, seq_len = x.shape[0], x.shape[1]
            features = torch.relu(torch.randn(batch_size * seq_len, 256))
        return features

    sae.get_feature_activations = get_features
    sae.to = MagicMock(return_value=sae)
    sae.eval = MagicMock()

    return sae


# ============================================================================
# Test FeatureAnalyzer Initialization
# ============================================================================

class TestFeatureAnalyzerInit:
    """Tests for FeatureAnalyzer initialization."""

    def test_init(self, mock_sae):
        """Test basic initialization."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        assert analyzer.num_features == 256
        assert analyzer._total_tokens == 0

    def test_init_creates_buffers(self, mock_sae):
        """Test that initialization creates running stat buffers."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        assert analyzer._activation_sum.shape == (256,)
        assert analyzer._activation_sq_sum.shape == (256,)
        assert analyzer._activation_count.shape == (256,)
        assert analyzer._activation_max.shape == (256,)

    def test_init_creates_top_trackers(self, mock_sae):
        """Test that top example trackers are created."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        assert len(analyzer._top_activations) == 256
        assert len(analyzer._top_sequences) == 256
        assert len(analyzer._kmer_counts) == 256


# ============================================================================
# Test Batch Processing
# ============================================================================

class TestBatchProcessing:
    """Tests for batch processing."""

    def test_process_batch_2d(self, mock_sae):
        """Test processing 2D activations."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(32, 64)
        analyzer.process_batch(activations)

        assert analyzer._total_tokens == 32

    def test_process_batch_3d(self, mock_sae):
        """Test processing 3D activations."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(4, 20, 64)
        analyzer.process_batch(activations)

        assert analyzer._total_tokens == 80  # 4 * 20

    def test_process_batch_updates_stats(self, mock_sae):
        """Test that processing updates running statistics."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        initial_sum = analyzer._activation_sum.clone()

        activations = torch.randn(32, 64)
        analyzer.process_batch(activations)

        # Sum should have changed
        assert not torch.equal(analyzer._activation_sum, initial_sum)

    def test_process_batch_with_sequences(self, mock_sae):
        """Test processing with sequences for top examples."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(4, 20, 64)
        sequences = ["ATCG" * 50 for _ in range(4)]

        analyzer.process_batch(activations, sequences=sequences)

        # Should have some top examples recorded
        # (Not guaranteed due to random activations)
        assert analyzer._total_tokens == 80


# ============================================================================
# Test Feature Statistics Computation
# ============================================================================

class TestFeatureStatsComputation:
    """Tests for computing feature statistics."""

    def test_get_feature_stats(self, mock_sae):
        """Test getting stats for a single feature."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # Process some data
        activations = torch.randn(100, 64)
        analyzer.process_batch(activations)

        stats = analyzer.get_feature_stats(0)

        assert isinstance(stats, FeatureStats)
        assert stats.feature_idx == 0

    def test_get_feature_stats_empty(self, mock_sae):
        """Test getting stats with no data processed."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        stats = analyzer.get_feature_stats(0)

        assert stats.activation_frequency == 0
        assert stats.mean_activation == 0

    def test_get_all_feature_stats(self, mock_sae):
        """Test getting stats for all features."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 64)
        analyzer.process_batch(activations)

        all_stats = analyzer.get_all_feature_stats()

        assert len(all_stats) == 256
        assert all(isinstance(s, FeatureStats) for s in all_stats)

    def test_get_global_stats(self, mock_sae):
        """Test getting global statistics."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 64)
        analyzer.process_batch(activations)

        global_stats = analyzer.get_global_stats()

        assert isinstance(global_stats, GlobalStats)
        assert global_stats.total_features == 256


# ============================================================================
# Test Top Features
# ============================================================================

class TestTopFeatures:
    """Tests for top feature analysis."""

    def test_get_top_features_for_sequence(self, mock_sae):
        """Test getting top features for a sequence."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(20, 64)  # Single sequence

        top_features = analyzer.get_top_features_for_sequence(activations, top_k=5)

        assert len(top_features) == 5
        assert all(isinstance(t, tuple) for t in top_features)
        assert all(len(t) == 2 for t in top_features)

    def test_top_features_sorted_by_activation(self, mock_sae):
        """Test that top features are sorted by activation."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(20, 64)

        top_features = analyzer.get_top_features_for_sequence(activations, top_k=10)

        activations_list = [t[1] for t in top_features]
        assert activations_list == sorted(activations_list, reverse=True)


# ============================================================================
# Test Feature Correlations
# ============================================================================

class TestFeatureCorrelations:
    """Tests for feature correlation computation."""

    def test_compute_correlations_shape(self, mock_sae):
        """Test correlation matrix shape."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(1000, 64)

        corr = analyzer.compute_feature_correlations(activations)

        assert corr.shape == (256, 256)

    def test_correlations_diagonal(self, mock_sae):
        """Test that diagonal is approximately 1."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(1000, 64)

        corr = analyzer.compute_feature_correlations(activations)

        # Diagonal should be close to 1
        diag = torch.diag(corr)
        assert torch.allclose(diag, torch.ones_like(diag), atol=0.1)

    def test_correlations_symmetric(self, mock_sae):
        """Test that correlation matrix is symmetric."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(1000, 64)

        corr = analyzer.compute_feature_correlations(activations)

        assert torch.allclose(corr, corr.T, atol=1e-5)

    def test_correlations_with_sampling(self, mock_sae):
        """Test correlation computation with sampling."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # More samples than sample_size
        activations = torch.randn(20000, 64)

        corr = analyzer.compute_feature_correlations(activations, sample_size=1000)

        assert corr.shape == (256, 256)


# ============================================================================
# Test Similar Features
# ============================================================================

class TestSimilarFeatures:
    """Tests for finding similar features."""

    def test_find_similar_features(self, mock_sae):
        """Test finding similar features."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(1000, 64)
        corr = analyzer.compute_feature_correlations(activations)

        similar = analyzer.find_similar_features(
            feature_idx=0,
            correlation_matrix=corr,
            top_k=5,
        )

        assert len(similar) == 5
        assert all(isinstance(t, tuple) for t in similar)

    def test_similar_features_excludes_self(self, mock_sae):
        """Test that self is excluded from similar features."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(1000, 64)
        corr = analyzer.compute_feature_correlations(activations)

        similar = analyzer.find_similar_features(
            feature_idx=0,
            correlation_matrix=corr,
            top_k=5,
        )

        feature_indices = [t[0] for t in similar]
        assert 0 not in feature_indices

    def test_similar_features_requires_correlation_matrix(self, mock_sae):
        """Test that correlation matrix is required."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        with pytest.raises(ValueError):
            analyzer.find_similar_features(feature_idx=0, top_k=5)


# ============================================================================
# Test analyze_features Convenience Function
# ============================================================================

class TestAnalyzeFeatures:
    """Tests for analyze_features convenience function."""

    def test_returns_tuple(self, mock_sae):
        """Test function returns tuple of stats."""
        activations = torch.randn(100, 64)

        feature_stats, global_stats = analyze_features(
            sae=mock_sae,
            activations=activations,
            device="cpu",
            show_progress=False,
        )

        assert isinstance(feature_stats, list)
        assert isinstance(global_stats, GlobalStats)

    def test_returns_all_feature_stats(self, mock_sae):
        """Test all features have stats."""
        activations = torch.randn(100, 64)

        feature_stats, _ = analyze_features(
            sae=mock_sae,
            activations=activations,
            device="cpu",
            show_progress=False,
        )

        assert len(feature_stats) == 256

    def test_with_sequences(self, mock_sae):
        """Test analysis with sequences."""
        activations = torch.randn(10, 20, 64)
        sequences = ["ATCG" * 50 for _ in range(10)]

        feature_stats, global_stats = analyze_features(
            sae=mock_sae,
            activations=activations,
            sequences=sequences,
            device="cpu",
            show_progress=False,
        )

        assert global_stats.total_features == 256

    def test_batch_processing(self, mock_sae):
        """Test batch processing in analyze_features."""
        activations = torch.randn(100, 64)

        feature_stats, global_stats = analyze_features(
            sae=mock_sae,
            activations=activations,
            batch_size=20,
            device="cpu",
            show_progress=False,
        )

        assert len(feature_stats) == 256


# ============================================================================
# Test K-mer Analysis
# ============================================================================

class TestKmerAnalysis:
    """Tests for k-mer analysis functionality."""

    def test_kmer_counts_tracked(self, mock_sae):
        """Test that k-mer counts are tracked."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # K-mer counts are initialized
        assert len(analyzer._kmer_counts) == 256
        assert all(isinstance(c, Counter) for c in analyzer._kmer_counts.values())

    def test_kmer_size_default(self, mock_sae):
        """Test default k-mer size."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        assert analyzer._kmer_size == 6


# ============================================================================
# Integration Tests
# ============================================================================

class TestFeatureStatsIntegration:
    """Integration tests for feature statistics."""

    def test_full_analysis_pipeline(self, mock_sae):
        """Test full analysis pipeline."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # Process multiple batches
        for _ in range(5):
            activations = torch.randn(20, 64)
            analyzer.process_batch(activations)

        # Get all stats
        all_stats = analyzer.get_all_feature_stats()
        global_stats = analyzer.get_global_stats()

        # Verify results
        assert len(all_stats) == 256
        assert global_stats.total_features == 256
        assert analyzer._total_tokens == 100  # 5 * 20

    def test_stats_accumulation(self, mock_sae):
        """Test that statistics accumulate correctly."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # First batch
        activations1 = torch.randn(50, 64)
        analyzer.process_batch(activations1)
        tokens_after_1 = analyzer._total_tokens

        # Second batch
        activations2 = torch.randn(50, 64)
        analyzer.process_batch(activations2)
        tokens_after_2 = analyzer._total_tokens

        assert tokens_after_2 == tokens_after_1 + 50
