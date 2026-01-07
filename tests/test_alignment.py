"""Tests for Multi-Modal Alignment and Motif Analysis modules.

Tests cover:
- Probes (LinearProbe, MLPProbe, AttentionProbe, ProbeTrainer)
- Multi-modal alignment (MultiModalAligner)
- Motif analysis (MotifAnalyzer)
- Dataclasses and convenience functions
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import MagicMock

from genomecircuits.models.probes import (
    ProbeMetrics,
    LinearProbe,
    MLPProbe,
    AttentionProbe,
    ProbeTrainer,
    train_probe_on_features,
)
from genomecircuits.alignment.multimodal import (
    FeatureAlignment,
    AlignmentResult,
    MultiModalAligner,
    align_features_multimodal,
)
from genomecircuits.alignment.motif import (
    Motif,
    FeatureMotif,
    MotifAnalyzer,
    extract_feature_motifs,
)


# ============================================================================
# Test ProbeMetrics
# ============================================================================

class TestProbeMetrics:
    """Tests for ProbeMetrics dataclass."""

    def test_metrics_creation(self):
        """Test basic metrics creation."""
        metrics = ProbeMetrics(
            accuracy=0.85,
            auroc=0.9,
            auprc=0.8,
        )

        assert metrics.accuracy == 0.85
        assert metrics.auroc == 0.9
        assert metrics.auprc == 0.8

    def test_metrics_defaults(self):
        """Test default values."""
        metrics = ProbeMetrics()

        assert metrics.accuracy == 0.0
        assert metrics.mse == 0.0
        assert metrics.r2 == 0.0


# ============================================================================
# Test LinearProbe
# ============================================================================

class TestLinearProbe:
    """Tests for LinearProbe."""

    def test_init(self):
        """Test initialization."""
        probe = LinearProbe(input_dim=256, output_dim=1, task="classification")

        assert probe.input_dim == 256
        assert probe.output_dim == 1
        assert probe.task == "classification"

    def test_forward_2d(self):
        """Test forward with 2D input."""
        probe = LinearProbe(input_dim=256, output_dim=1)

        x = torch.randn(32, 256)
        output = probe(x)

        assert output.shape == (32, 1)

    def test_forward_3d(self):
        """Test forward with 3D input (pooling)."""
        probe = LinearProbe(input_dim=256, output_dim=1)

        x = torch.randn(32, 20, 256)
        output = probe(x)

        # Should pool over sequence dimension
        assert output.shape == (32, 1)

    def test_predict_classification(self):
        """Test predict for classification (sigmoid)."""
        probe = LinearProbe(input_dim=256, output_dim=1, task="classification")

        x = torch.randn(32, 256)
        preds = probe.predict(x)

        # Should be in [0, 1]
        assert preds.min() >= 0
        assert preds.max() <= 1

    def test_predict_regression(self):
        """Test predict for regression (no activation)."""
        probe = LinearProbe(input_dim=256, output_dim=1, task="regression")

        x = torch.randn(32, 256)
        preds = probe.predict(x)

        # Should be same as forward
        assert torch.equal(preds, probe(x))

    def test_multiclass(self):
        """Test multiclass classification."""
        probe = LinearProbe(input_dim=256, output_dim=5, task="classification")

        x = torch.randn(32, 256)
        preds = probe.predict(x)

        assert preds.shape == (32, 5)
        # Should sum to 1 (softmax)
        assert torch.allclose(preds.sum(dim=-1), torch.ones(32), atol=1e-6)


# ============================================================================
# Test MLPProbe
# ============================================================================

class TestMLPProbe:
    """Tests for MLPProbe."""

    def test_init(self):
        """Test initialization."""
        probe = MLPProbe(
            input_dim=256,
            output_dim=1,
            hidden_dim=128,
            num_layers=2,
            task="classification",
        )

        assert probe.input_dim == 256
        assert probe.output_dim == 1
        assert probe.task == "classification"

    def test_forward(self):
        """Test forward pass."""
        probe = MLPProbe(input_dim=256, output_dim=1, hidden_dim=128)

        x = torch.randn(32, 256)
        output = probe(x)

        assert output.shape == (32, 1)

    def test_forward_3d(self):
        """Test forward with 3D input."""
        probe = MLPProbe(input_dim=256, output_dim=1, hidden_dim=128)

        x = torch.randn(32, 20, 256)
        output = probe(x)

        assert output.shape == (32, 1)

    def test_different_activations(self):
        """Test different activation functions."""
        for activation in ["relu", "gelu", "tanh"]:
            probe = MLPProbe(
                input_dim=64,
                output_dim=1,
                hidden_dim=32,
                activation=activation,
            )

            x = torch.randn(8, 64)
            output = probe(x)
            assert output.shape == (8, 1)


# ============================================================================
# Test AttentionProbe
# ============================================================================

class TestAttentionProbe:
    """Tests for AttentionProbe."""

    def test_init(self):
        """Test initialization."""
        probe = AttentionProbe(
            input_dim=256,
            output_dim=1,
            hidden_dim=128,
            num_heads=4,
        )

        assert probe.input_dim == 256
        assert probe.output_dim == 1

    def test_forward_3d(self):
        """Test forward with 3D input."""
        probe = AttentionProbe(input_dim=256, output_dim=1)

        x = torch.randn(8, 20, 256)
        output = probe(x)

        assert output.shape == (8, 1)

    def test_forward_2d(self):
        """Test forward with 2D input (unsqueezed)."""
        probe = AttentionProbe(input_dim=256, output_dim=1)

        x = torch.randn(8, 256)
        output = probe(x)

        assert output.shape == (8, 1)


# ============================================================================
# Test ProbeTrainer
# ============================================================================

class TestProbeTrainer:
    """Tests for ProbeTrainer."""

    @pytest.fixture
    def probe(self):
        """Create probe for testing."""
        return LinearProbe(input_dim=64, output_dim=1, task="classification")

    @pytest.fixture
    def dataloader(self):
        """Create simple dataloader."""
        from torch.utils.data import DataLoader, TensorDataset

        features = torch.randn(100, 64)
        labels = torch.randint(0, 2, (100,)).float()

        dataset = TensorDataset(features, labels)

        def collate(batch):
            feats, labels = zip(*batch)
            return {"features": torch.stack(feats), "labels": torch.stack(labels)}

        return DataLoader(dataset, batch_size=16, collate_fn=collate)

    def test_init(self, probe):
        """Test trainer initialization."""
        trainer = ProbeTrainer(probe, device="cpu")

        assert trainer.probe == probe
        assert trainer.task == "classification"

    def test_train_epoch(self, probe, dataloader):
        """Test single training epoch."""
        trainer = ProbeTrainer(probe, device="cpu")

        loss = trainer.train_epoch(dataloader)

        assert isinstance(loss, float)
        assert loss > 0

    def test_evaluate(self, probe, dataloader):
        """Test evaluation."""
        trainer = ProbeTrainer(probe, device="cpu")

        metrics = trainer.evaluate(dataloader)

        assert isinstance(metrics, ProbeMetrics)
        assert 0 <= metrics.accuracy <= 1

    def test_train_full(self, probe, dataloader):
        """Test full training loop."""
        trainer = ProbeTrainer(probe, device="cpu")

        metrics = trainer.train(
            dataloader,
            val_loader=dataloader,
            num_epochs=2,
        )

        assert isinstance(metrics, ProbeMetrics)


# ============================================================================
# Test train_probe_on_features
# ============================================================================

class TestTrainProbeOnFeatures:
    """Tests for train_probe_on_features function."""

    def test_returns_probe_and_metrics(self):
        """Test function returns probe and metrics."""
        features = torch.randn(100, 64)
        labels = torch.randint(0, 2, (100,)).float()

        probe, metrics = train_probe_on_features(
            features=features,
            labels=labels,
            probe_type="linear",
            num_epochs=2,
            device="cpu",
        )

        assert isinstance(probe, LinearProbe)
        assert isinstance(metrics, ProbeMetrics)

    def test_mlp_probe(self):
        """Test with MLP probe."""
        features = torch.randn(100, 64)
        labels = torch.randint(0, 2, (100,)).float()

        probe, _ = train_probe_on_features(
            features=features,
            labels=labels,
            probe_type="mlp",
            num_epochs=1,
            device="cpu",
        )

        assert isinstance(probe, MLPProbe)

    def test_invalid_probe_type(self):
        """Test invalid probe type raises error."""
        features = torch.randn(100, 64)
        labels = torch.zeros(100)

        with pytest.raises(ValueError, match="Unknown probe type"):
            train_probe_on_features(
                features=features,
                labels=labels,
                probe_type="invalid",
                num_epochs=1,
                device="cpu",
            )


# ============================================================================
# Mock SAE Fixture
# ============================================================================

@pytest.fixture
def mock_sae():
    """Create mock SAE for alignment tests."""
    sae = MagicMock()
    sae.hidden_dim = 256
    sae.input_dim = 768

    def get_features(x):
        batch_size = x.shape[0]
        if x.dim() == 3:
            seq_len = x.shape[1]
            return torch.relu(torch.randn(batch_size, seq_len, 256))
        return torch.relu(torch.randn(batch_size, 256))

    sae.get_feature_activations = get_features
    sae.to = MagicMock(return_value=sae)
    sae.eval = MagicMock()

    return sae


# ============================================================================
# Test FeatureAlignment
# ============================================================================

class TestFeatureAlignment:
    """Tests for FeatureAlignment dataclass."""

    def test_creation(self):
        """Test basic creation."""
        alignment = FeatureAlignment(
            feature_idx=10,
            modality="atac",
            correlation=0.7,
            probe_auroc=0.85,
            probe_auprc=0.8,
            importance_rank=1,
        )

        assert alignment.feature_idx == 10
        assert alignment.modality == "atac"
        assert alignment.correlation == 0.7


# ============================================================================
# Test AlignmentResult
# ============================================================================

class TestAlignmentResult:
    """Tests for AlignmentResult dataclass."""

    def test_creation(self):
        """Test basic creation."""
        result = AlignmentResult(
            modality="atac",
            num_features=256,
            mean_correlation=0.2,
            max_correlation=0.9,
            probe_metrics=ProbeMetrics(auroc=0.85),
        )

        assert result.modality == "atac"
        assert result.num_features == 256
        assert result.max_correlation == 0.9


# ============================================================================
# Test MultiModalAligner
# ============================================================================

class TestMultiModalAligner:
    """Tests for MultiModalAligner."""

    def test_init(self, mock_sae):
        """Test initialization."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        assert aligner.sae == mock_sae
        assert aligner.probes == {}
        assert aligner.alignments == {}

    def test_compute_feature_activations(self, mock_sae):
        """Test feature activation computation."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(32, 20, 768)
        features = aligner.compute_feature_activations(activations)

        # Should be pooled to (batch, n_features)
        assert features.dim() == 2
        assert features.shape[0] == 32

    def test_compute_feature_activations_pooling(self, mock_sae):
        """Test different pooling methods."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(8, 20, 768)

        for pooling in ["max", "mean", "sum"]:
            features = aligner.compute_feature_activations(activations, pooling=pooling)
            assert features.shape == (8, 256)

    def test_compute_correlations(self, mock_sae):
        """Test correlation computation."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        features = torch.randn(100, 256)
        signals = torch.randn(100)

        correlations = aligner.compute_correlations(features, signals)

        assert correlations.shape == (256,)
        # Correlations should be bounded
        assert correlations.min() >= -1.1
        assert correlations.max() <= 1.1

    def test_align_with_atac(self, mock_sae):
        """Test ATAC alignment."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 768)
        atac_signal = torch.randint(0, 2, (100,)).float()

        result = aligner.align_with_atac(
            activations=activations,
            atac_signal=atac_signal,
            train_probe=False,
        )

        assert isinstance(result, AlignmentResult)
        assert result.modality == "atac"
        assert "atac" in aligner.alignments

    def test_align_with_chip(self, mock_sae):
        """Test ChIP alignment."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 768)
        chip_labels = torch.randint(0, 2, (100,)).float()

        result = aligner.align_with_chip(
            activations=activations,
            chip_labels=chip_labels,
            tf_name="CTCF",
            train_probe=False,
        )

        assert result.modality == "chip_CTCF"

    def test_align_with_expression(self, mock_sae):
        """Test expression alignment."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 768)
        expression = torch.randn(100)

        result = aligner.align_with_expression(
            activations=activations,
            expression=expression,
            train_probe=False,
        )

        assert result.modality == "expression"

    def test_get_feature_importance(self, mock_sae):
        """Test feature importance retrieval."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        activations = torch.randn(100, 768)
        signal = torch.randint(0, 2, (100,)).float()

        aligner.align_with_atac(activations, signal, train_probe=False)

        importance = aligner.get_feature_importance("atac")

        assert isinstance(importance, list)
        if importance:
            assert isinstance(importance[0], tuple)


# ============================================================================
# Test align_features_multimodal
# ============================================================================

class TestAlignFeaturesMultimodal:
    """Tests for align_features_multimodal function."""

    def test_with_atac(self, mock_sae):
        """Test with ATAC signal."""
        activations = torch.randn(50, 768)
        atac_signal = torch.randint(0, 2, (50,)).float()

        results = align_features_multimodal(
            sae=mock_sae,
            activations=activations,
            atac_signal=atac_signal,
            device="cpu",
        )

        assert "atac" in results
        assert isinstance(results["atac"], AlignmentResult)

    def test_multiple_modalities(self, mock_sae):
        """Test with multiple modalities."""
        activations = torch.randn(50, 768)

        results = align_features_multimodal(
            sae=mock_sae,
            activations=activations,
            atac_signal=torch.randint(0, 2, (50,)).float(),
            chip_labels=torch.randint(0, 2, (50,)).float(),
            device="cpu",
        )

        assert "atac" in results
        assert "chip" in results


# ============================================================================
# Test Motif
# ============================================================================

class TestMotif:
    """Tests for Motif dataclass."""

    def test_creation(self):
        """Test basic creation."""
        pwm = np.random.rand(10, 4)
        pwm = pwm / pwm.sum(axis=1, keepdims=True)

        motif = Motif(
            consensus="ATATATATAT",
            pwm=pwm,
            information_content=15.0,
            frequency=0.1,
            n_occurrences=100,
        )

        assert motif.consensus == "ATATATATAT"
        assert motif.pwm.shape == (10, 4)
        assert motif.information_content == 15.0


# ============================================================================
# Test FeatureMotif
# ============================================================================

class TestFeatureMotif:
    """Tests for FeatureMotif dataclass."""

    def test_creation(self):
        """Test basic creation."""
        motif = FeatureMotif(
            feature_idx=10,
            motifs=[],
            top_kmers=[("ATCGAT", 5.0), ("GCTAGC", 4.0)],
            enriched_bases={0: "A", 5: "G"},
        )

        assert motif.feature_idx == 10
        assert len(motif.top_kmers) == 2


# ============================================================================
# Test MotifAnalyzer
# ============================================================================

class TestMotifAnalyzer:
    """Tests for MotifAnalyzer."""

    def test_init(self, mock_sae):
        """Test initialization."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        assert analyzer.kmer_sizes == [6, 8, 10]
        assert "A" in analyzer.base_to_idx

    def test_compute_kmer_enrichment(self, mock_sae):
        """Test k-mer enrichment computation."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        foreground = ["ATCGATCG" * 10 for _ in range(20)]
        enrichments = analyzer.compute_kmer_enrichment(foreground, k=4)

        assert isinstance(enrichments, list)
        if enrichments:
            assert isinstance(enrichments[0], tuple)
            assert len(enrichments[0]) == 2

    def test_kmer_enrichment_with_background(self, mock_sae):
        """Test k-mer enrichment with background sequences."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        foreground = ["ATATATAT" * 5 for _ in range(10)]
        background = ["GCGCGCGC" * 5 for _ in range(10)]

        enrichments = analyzer.compute_kmer_enrichment(foreground, background, k=4)

        # AT-rich k-mers should be enriched
        assert any("ATAT" in kmer for kmer, _ in enrichments[:5])

    def test_build_pwm(self, mock_sae):
        """Test PWM building."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        sequences = ["ATCGATCG" for _ in range(10)]
        pwm = analyzer.build_pwm(sequences)

        assert pwm.shape == (8, 4)
        # Should be normalized to probabilities
        assert np.allclose(pwm.sum(axis=1), 1.0, atol=0.01)

    def test_build_pwm_empty(self, mock_sae):
        """Test PWM with empty sequences."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        pwm = analyzer.build_pwm([])

        assert pwm.shape == (1, 4)

    def test_pwm_to_consensus(self, mock_sae):
        """Test PWM to consensus conversion."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        # Create a clear PWM
        pwm = np.array([
            [0.7, 0.1, 0.1, 0.1],  # A
            [0.1, 0.1, 0.1, 0.7],  # T
            [0.1, 0.7, 0.1, 0.1],  # C
            [0.1, 0.1, 0.7, 0.1],  # G
        ])

        consensus = analyzer.pwm_to_consensus(pwm, threshold=0.5)

        assert consensus == "ATCG"

    def test_compute_information_content(self, mock_sae):
        """Test information content computation."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        # High information (one base dominant)
        high_ic_pwm = np.array([[0.97, 0.01, 0.01, 0.01]])
        high_ic = analyzer.compute_information_content(high_ic_pwm)

        # Low information (uniform)
        low_ic_pwm = np.array([[0.25, 0.25, 0.25, 0.25]])
        low_ic = analyzer.compute_information_content(low_ic_pwm)

        assert high_ic > low_ic
        assert low_ic < 0.1  # Near zero for uniform

    def test_analyze_feature(self, mock_sae):
        """Test single feature analysis."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(10, 20, 768)
        sequences = ["ATCG" * 50 for _ in range(10)]

        result = analyzer.analyze_feature(activations, sequences, feature_idx=0)

        assert isinstance(result, FeatureMotif)
        assert result.feature_idx == 0

    def test_extract_top_sequences(self, mock_sae):
        """Test top sequence extraction."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(10, 768)
        sequences = ["ATCG" * 50 for _ in range(10)]

        top_seqs = analyzer.extract_top_sequences(
            activations, sequences, feature_idx=0, top_k=5
        )

        assert isinstance(top_seqs, list)
        assert len(top_seqs) <= 5

    def test_compare_to_jaspar(self, mock_sae):
        """Test JASPAR comparison."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        # TATA-box like PWM
        pwm = np.array([
            [0.1, 0.1, 0.1, 0.7],  # T
            [0.7, 0.1, 0.1, 0.1],  # A
            [0.1, 0.1, 0.1, 0.7],  # T
            [0.7, 0.1, 0.1, 0.1],  # A
        ])

        matches = analyzer.compare_to_jaspar(pwm)

        assert isinstance(matches, list)
        # Should find TATA_box as best match
        if matches:
            assert matches[0][0] == "TATA_box"


# ============================================================================
# Test extract_feature_motifs
# ============================================================================

class TestExtractFeatureMotifs:
    """Tests for extract_feature_motifs function."""

    def test_returns_list(self, mock_sae):
        """Test function returns list of FeatureMotif."""
        activations = torch.randn(10, 768)
        sequences = ["ATCG" * 50 for _ in range(10)]

        results = extract_feature_motifs(
            sae=mock_sae,
            activations=activations,
            sequences=sequences,
            max_features=5,
            device="cpu",
        )

        assert isinstance(results, list)
        assert len(results) == 5
        assert all(isinstance(r, FeatureMotif) for r in results)


# ============================================================================
# Integration Tests
# ============================================================================

class TestAlignmentIntegration:
    """Integration tests for alignment module."""

    def test_full_alignment_pipeline(self, mock_sae):
        """Test full alignment pipeline."""
        aligner = MultiModalAligner(sae=mock_sae, device="cpu")

        # Generate data
        activations = torch.randn(100, 768)
        atac_signal = torch.randint(0, 2, (100,)).float()

        # Align
        result = aligner.align_with_atac(
            activations=activations,
            atac_signal=atac_signal,
            train_probe=True,
            probe_type="linear",
            probe_epochs=2,
        )

        # Verify
        assert result.modality == "atac"
        assert "atac" in aligner.probes

    def test_motif_analysis_pipeline(self, mock_sae):
        """Test full motif analysis pipeline."""
        analyzer = MotifAnalyzer(sae=mock_sae, device="cpu")

        activations = torch.randn(20, 20, 768)
        sequences = ["ATCG" * 50 for _ in range(20)]

        results = analyzer.analyze_all_features(
            activations,
            sequences,
            max_features=3,
            show_progress=False,
        )

        assert len(results) == 3
        assert all(isinstance(r, FeatureMotif) for r in results)
