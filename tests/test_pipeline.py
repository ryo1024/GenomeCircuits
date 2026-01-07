"""End-to-End Pipeline Integration Tests (V2.5).

Comprehensive smoke tests for the full GenomeCircuits pipeline:
1. DNA backbone activation extraction
2. SAE training
3. Feature analysis
4. Circuit discovery
5. Grammar testing
6. Multi-modal alignment
7. Motif extraction
8. Explanation generation
9. Report generation

All tests use mocks to avoid requiring:
- Model downloads
- API keys
- Large datasets
"""

import pytest
import torch
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch
import tempfile
import json

# Config
from genomecircuits.config import (
    BackboneConfig,
    SAEConfig,
    SAETrainerConfig,
    CircuitConfig,
    AlignmentConfig,
)

# Models
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.cache import ActivationCache
from genomecircuits.models.sae import SparseAutoencoder, GatedSAE
from genomecircuits.models.sae_trainer import SAETrainer, train_sae_on_activations
from genomecircuits.models.feature_stats import FeatureAnalyzer, analyze_features

# Circuits
from genomecircuits.circuits.discovery import CircuitDiscovery, discover_circuits
from genomecircuits.circuits.grammar import GrammarTester, DNA_GRAMMAR_RULES
from genomecircuits.circuits.interventions import CausalIntervention

# Alignment
from genomecircuits.alignment.multimodal import MultiModalAligner
from genomecircuits.alignment.motif import MotifAnalyzer

# Probes
from genomecircuits.models.probes import LinearProbe, MLPProbe, ProbeTrainer

# Agents
from genomecircuits.agents.explainer import ExplainerAgent
from genomecircuits.agents.reports import ReportGenerator, generate_full_report


# ============================================================================
# Mock Fixtures
# ============================================================================

@pytest.fixture
def mock_backbone():
    """Create mock DNA backbone model."""
    backbone = MagicMock(spec=DNABackbone)
    backbone.model_name = "test_model"
    backbone.hidden_dim = 256
    backbone.num_layers = 6
    backbone.device = "cpu"

    # Mock get_activations to return proper tensors
    def mock_activations(sequences, layers=None, **kwargs):
        batch_size = len(sequences) if isinstance(sequences, list) else sequences.shape[0]
        seq_len = 100
        hidden_dim = 256

        if layers is None:
            layers = [5]

        activations = {}
        for layer in layers:
            activations[f"layer_{layer}"] = torch.randn(batch_size, seq_len, hidden_dim)

        return activations

    backbone.get_activations = MagicMock(side_effect=mock_activations)
    backbone.tokenize = MagicMock(return_value=torch.randint(0, 100, (4, 100)))
    backbone.to = MagicMock(return_value=backbone)

    return backbone


@pytest.fixture
def mock_sae():
    """Create mock SAE."""
    sae = SparseAutoencoder(input_dim=256, hidden_dim=1024, k=32)
    return sae


@pytest.fixture
def test_sequences():
    """Create test DNA sequences."""
    return [
        "ATCGATCGATCGATCG" * 10,
        "GCTAGCTAGCTAGCTA" * 10,
        "TATAAATAATCGATCG" * 10,  # Contains TATA-like sequence
        "AAGGTGAGCTAGCTAG" * 10,  # Contains splice-like sequence
    ]


@pytest.fixture
def mock_activations():
    """Create mock activation tensors."""
    batch_size = 100
    seq_len = 50
    hidden_dim = 256

    # 3D activations (batch, seq, hidden)
    return torch.randn(batch_size, seq_len, hidden_dim)


@pytest.fixture
def mock_sae_features():
    """Create mock SAE feature activations."""
    batch_size = 100
    num_features = 1024

    # Sparse feature activations
    features = torch.zeros(batch_size, num_features)
    # Randomly activate ~32 features per sample
    for i in range(batch_size):
        active_idx = torch.randperm(num_features)[:32]
        features[i, active_idx] = torch.rand(32) * 5

    return features


@pytest.fixture
def mock_labels():
    """Create mock binary labels for probes."""
    return torch.randint(0, 2, (100,)).float()


@pytest.fixture
def mock_atac_signal():
    """Create mock ATAC-seq signal."""
    return torch.rand(100) * 10


# ============================================================================
# Phase 1: Backbone & Activation Tests
# ============================================================================

class TestBackboneActivationPipeline:
    """Tests for backbone model and activation extraction."""

    @pytest.mark.integration
    def test_mock_backbone_returns_activations(self, mock_backbone, test_sequences):
        """Test mock backbone returns proper activation structure."""
        activations = mock_backbone.get_activations(test_sequences, layers=[3, 5])

        assert "layer_3" in activations
        assert "layer_5" in activations
        assert activations["layer_3"].shape[0] == len(test_sequences)

    @pytest.mark.integration
    def test_activation_cache_integration(self, mock_backbone, test_sequences, tmp_path):
        """Test activation caching with mock backbone."""
        cache = ActivationCache(
            cache_dir=str(tmp_path / "cache"),
            use_disk=True,
        )

        # Generate activations
        activations = mock_backbone.get_activations(test_sequences, layers=[5])

        # Cache them
        cache.cache_activations("layer_5", activations["layer_5"])

        # Verify retrieval
        retrieved = cache.get_cached_activations("layer_5")

        assert retrieved is not None
        assert retrieved.shape == activations["layer_5"].shape


# ============================================================================
# Phase 2: SAE Training Pipeline Tests
# ============================================================================

class TestSAETrainingPipeline:
    """Tests for SAE training pipeline."""

    @pytest.mark.integration
    def test_sae_training_basic(self, mock_activations, tmp_path):
        """Test basic SAE training loop."""
        # Flatten activations for SAE input
        flat_activations = mock_activations.view(-1, mock_activations.shape[-1])

        # Train SAE
        sae, state = train_sae_on_activations(
            activations=flat_activations,
            num_epochs=2,
            batch_size=32,
            device="cpu",
            output_dir=str(tmp_path / "sae"),
            use_wandb=False,
        )

        assert sae is not None
        assert state.step > 0
        assert (tmp_path / "sae" / "sae_final.pt").exists()

    @pytest.mark.integration
    def test_sae_reconstruction_quality(self, mock_activations):
        """Test SAE reconstruction quality."""
        flat_activations = mock_activations.view(-1, mock_activations.shape[-1])

        sae = SparseAutoencoder(
            input_dim=flat_activations.shape[-1],
            hidden_dim=512,
            k=32,
        )

        # Forward pass
        reconstructed, features = sae(flat_activations[:100])

        # Check shapes
        assert reconstructed.shape == flat_activations[:100].shape
        assert features.shape == (100, 512)

        # Check sparsity (should have ~32 active features)
        active_per_sample = (features > 0).sum(dim=1).float().mean()
        assert 20 <= active_per_sample <= 50  # Allow some variance

    @pytest.mark.integration
    def test_gated_sae_training(self, mock_activations, tmp_path):
        """Test GatedSAE training."""
        flat_activations = mock_activations.view(-1, mock_activations.shape[-1])

        sae = GatedSAE(
            input_dim=flat_activations.shape[-1],
            hidden_dim=512,
        )

        trainer = SAETrainer(
            sae=sae,
            num_epochs=1,
            batch_size=32,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

        from torch.utils.data import DataLoader, TensorDataset
        dataloader = DataLoader(
            TensorDataset(flat_activations),
            batch_size=32,
            shuffle=True,
        )

        state = trainer.train(dataloader)

        assert state.step > 0


# ============================================================================
# Phase 3: Feature Analysis Pipeline Tests
# ============================================================================

class TestFeatureAnalysisPipeline:
    """Tests for feature statistics and analysis."""

    @pytest.mark.integration
    def test_feature_analyzer_pipeline(self, mock_sae, mock_activations, test_sequences):
        """Test full feature analysis pipeline."""
        analyzer = FeatureAnalyzer(sae=mock_sae, device="cpu")

        # Process batches with sequences
        for i in range(0, len(test_sequences), 2):
            batch_seqs = test_sequences[i:i+2]
            batch_acts = mock_activations[i*25:(i+1)*25]  # Slice activations

            analyzer.process_batch(batch_acts, sequences=batch_seqs)

        # Get statistics
        all_stats = analyzer.get_all_feature_stats()
        global_stats = analyzer.get_global_stats()

        assert len(all_stats) == mock_sae.hidden_dim
        assert global_stats.total_features == mock_sae.hidden_dim

    @pytest.mark.integration
    def test_analyze_features_convenience(self, mock_sae, mock_activations):
        """Test analyze_features convenience function."""
        feature_stats, global_stats = analyze_features(
            sae=mock_sae,
            activations=mock_activations,
            device="cpu",
            show_progress=False,
        )

        assert len(feature_stats) > 0
        assert global_stats is not None


# ============================================================================
# Phase 4: Circuit Discovery Pipeline Tests
# ============================================================================

class TestCircuitDiscoveryPipeline:
    """Tests for circuit discovery pipeline."""

    @pytest.fixture
    def multi_layer_features(self):
        """Create multi-layer feature activations."""
        return {
            "layer_3": torch.randn(100, 512),
            "layer_5": torch.randn(100, 512),
        }

    @pytest.mark.integration
    def test_circuit_discovery_pipeline(self, multi_layer_features):
        """Test circuit discovery pipeline."""
        discovery = CircuitDiscovery(
            num_features=512,
            num_layers=6,
            correlation_threshold=0.3,
        )

        # Compute correlations
        corr = discovery.compute_cross_layer_correlations(
            multi_layer_features["layer_3"],
            multi_layer_features["layer_5"],
        )

        assert corr.shape == (512, 512)

        # Discover circuits
        circuits = discovery.discover_correlation_circuits(
            multi_layer_features,
            layers=[3, 5],
        )

        # May or may not find circuits depending on random correlations
        assert isinstance(circuits, list)

    @pytest.mark.integration
    def test_discover_circuits_convenience(self, multi_layer_features):
        """Test discover_circuits convenience function."""
        circuits = discover_circuits(
            layer_features=multi_layer_features,
            layers=[3, 5],
            method="correlation",
            correlation_threshold=0.2,
        )

        assert isinstance(circuits, list)


# ============================================================================
# Phase 5: Grammar Testing Pipeline Tests
# ============================================================================

class TestGrammarTestingPipeline:
    """Tests for grammar testing pipeline."""

    @pytest.mark.integration
    def test_grammar_tester_pipeline(self, mock_sae, mock_sae_features):
        """Test grammar testing pipeline."""
        tester = GrammarTester(
            sae=mock_sae,
            device="cpu",
        )

        # Test TATA box rule
        tata_rule = DNA_GRAMMAR_RULES["tata_box"]

        # Generate test sequences
        test_seqs = tester.generate_test_sequences(tata_rule, n_positive=10, n_negative=10)

        assert len(test_seqs) == 20
        assert all(s["label"] in [0, 1] for s in test_seqs)

    @pytest.mark.integration
    def test_builtin_grammar_rules(self):
        """Test that built-in grammar rules are valid."""
        assert "tata_box" in DNA_GRAMMAR_RULES
        assert "splice_donor" in DNA_GRAMMAR_RULES
        assert "poly_a_signal" in DNA_GRAMMAR_RULES

        for name, rule in DNA_GRAMMAR_RULES.items():
            assert rule.name is not None
            assert rule.pattern is not None


# ============================================================================
# Phase 6: Intervention Pipeline Tests
# ============================================================================

class TestInterventionPipeline:
    """Tests for causal intervention pipeline."""

    @pytest.mark.integration
    def test_intervention_setup(self, mock_sae, mock_backbone):
        """Test intervention setup."""
        intervention = CausalIntervention(
            sae=mock_sae,
            backbone=mock_backbone,
            device="cpu",
        )

        assert intervention.sae is not None
        assert intervention.backbone is not None

    @pytest.mark.integration
    def test_create_intervention_hook(self, mock_sae, mock_backbone):
        """Test creating intervention hooks."""
        intervention = CausalIntervention(
            sae=mock_sae,
            backbone=mock_backbone,
            device="cpu",
        )

        hook = intervention._create_intervention_hook(
            feature_indices=[0, 1, 2],
            intervention_type="ablate",
        )

        assert callable(hook)


# ============================================================================
# Phase 7: Probe Training Pipeline Tests
# ============================================================================

class TestProbeTrainingPipeline:
    """Tests for probe training pipeline."""

    @pytest.mark.integration
    def test_linear_probe_pipeline(self, mock_sae_features, mock_labels, tmp_path):
        """Test linear probe training pipeline."""
        probe = LinearProbe(
            input_dim=mock_sae_features.shape[-1],
            num_classes=2,
        )

        trainer = ProbeTrainer(
            probe=probe,
            learning_rate=1e-3,
            device="cpu",
        )

        from torch.utils.data import DataLoader, TensorDataset
        dataset = TensorDataset(mock_sae_features, mock_labels.long())
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

        metrics = trainer.train(dataloader, num_epochs=3)

        assert metrics is not None

    @pytest.mark.integration
    def test_mlp_probe_pipeline(self, mock_sae_features, mock_labels):
        """Test MLP probe training."""
        probe = MLPProbe(
            input_dim=mock_sae_features.shape[-1],
            hidden_dims=[128, 64],
            num_classes=2,
        )

        # Forward pass
        logits = probe(mock_sae_features)

        assert logits.shape == (100, 2)


# ============================================================================
# Phase 8: Alignment Pipeline Tests
# ============================================================================

class TestAlignmentPipeline:
    """Tests for multi-modal alignment pipeline."""

    @pytest.mark.integration
    def test_multimodal_aligner_pipeline(self, mock_sae_features, mock_atac_signal):
        """Test multi-modal alignment pipeline."""
        aligner = MultiModalAligner(device="cpu")

        # Add ATAC-seq signal
        aligner.add_signal("atac", mock_atac_signal)

        # Compute alignment
        result = aligner.align_features(
            mock_sae_features,
            "atac",
        )

        assert result is not None
        assert hasattr(result, "correlations")

    @pytest.mark.integration
    def test_motif_analyzer_pipeline(self, mock_sae_features, test_sequences):
        """Test motif analyzer pipeline."""
        analyzer = MotifAnalyzer(kmer_size=6)

        # Analyze features
        for i, seq in enumerate(test_sequences[:2]):
            # Mock: associate random features with sequence
            feature_idx = i * 10
            analyzer.add_sequence(seq, feature_idx, activation=2.5)

        # Get enriched k-mers (may be empty with random data)
        enriched = analyzer.get_enriched_kmers(feature_idx=0, top_k=5)

        assert isinstance(enriched, list)


# ============================================================================
# Phase 9: Explanation Pipeline Tests
# ============================================================================

class TestExplanationPipeline:
    """Tests for explanation generation pipeline."""

    @pytest.fixture
    def feature_stats(self):
        """Create mock feature stats."""
        from genomecircuits.models.feature_stats import FeatureStats
        return FeatureStats(
            feature_idx=42,
            activation_frequency=0.1,
            mean_activation=2.5,
            max_activation=8.0,
            std_activation=1.2,
            top_sequences=["TATAAATAATCGATCG"],
            top_activations=[8.0],
            top_positions=[10],
            kmer_counts={"TATAAA": 50, "ATAAAT": 30},
        )

    @pytest.mark.integration
    def test_explainer_agent_pipeline(self, feature_stats):
        """Test explanation generation pipeline."""
        agent = ExplainerAgent(
            model="gpt-4",
            backend="openai",
        )
        agent.client = None  # Force mock mode

        explanation = agent.explain_feature(feature_stats)

        assert explanation is not None
        assert explanation.feature_idx == 42
        assert explanation.interpretation != ""

    @pytest.mark.integration
    def test_hypothesis_generation_pipeline(self, feature_stats):
        """Test hypothesis generation pipeline."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None

        explanation = agent.explain_feature(feature_stats)
        hypothesis = agent.generate_hypothesis(explanation)

        assert hypothesis is not None
        assert hypothesis.feature_idx == 42


# ============================================================================
# Phase 10: Report Generation Pipeline Tests
# ============================================================================

class TestReportGenerationPipeline:
    """Tests for report generation pipeline."""

    @pytest.fixture
    def analysis_results(self):
        """Create comprehensive analysis results."""
        from genomecircuits.models.feature_stats import FeatureStats, GlobalStats
        from genomecircuits.agents.explainer import FeatureExplanation
        from genomecircuits.circuits.discovery import Circuit, CircuitEdge

        feature_stats = [
            FeatureStats(
                feature_idx=i,
                activation_frequency=0.1 - i * 0.01,
                mean_activation=2.0,
                max_activation=5.0,
                std_activation=1.0,
                top_sequences=[f"ATCG{'A' * i}"],
                kmer_counts={f"ATCG{'A' * (i % 3)}": 10},
            )
            for i in range(10)
        ]

        global_stats = GlobalStats(
            total_features=1024,
            dead_features=50,
            dead_feature_fraction=0.049,
            mean_l0_sparsity=32.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.6,
        )

        explanations = [
            FeatureExplanation(
                feature_idx=0,
                interpretation="TATA box element",
                confidence="high",
                confidence_reason="Strong JASPAR match",
                regulatory_type="promoter",
            ),
            FeatureExplanation(
                feature_idx=1,
                interpretation="GC-rich region",
                confidence="medium",
                confidence_reason="K-mer enrichment",
                regulatory_type="enhancer",
            ),
        ]

        circuits = [
            Circuit(
                circuit_id="circuit_001",
                edges=[
                    CircuitEdge(
                        source_feature=0,
                        target_feature=10,
                        source_layer=3,
                        target_layer=5,
                        weight=0.8,
                        edge_type="correlation",
                    ),
                ],
                input_features=[0],
                output_features=[10],
            ),
        ]

        return {
            "feature_stats": feature_stats,
            "global_stats": global_stats,
            "explanations": explanations,
            "circuits": circuits,
        }

    @pytest.mark.integration
    def test_full_report_generation(self, analysis_results, tmp_path):
        """Test full report generation in all formats."""
        outputs = generate_full_report(
            feature_stats=analysis_results["feature_stats"],
            global_stats=analysis_results["global_stats"],
            output_dir=str(tmp_path / "reports"),
            explanations=analysis_results["explanations"],
            circuits=analysis_results["circuits"],
        )

        # Check all formats generated
        assert "features_json" in outputs
        assert "features_markdown" in outputs
        assert "features_html" in outputs
        assert "circuits_json" in outputs

        # Verify files exist
        for path in outputs.values():
            assert Path(path).exists()

        # Verify JSON report content
        with open(outputs["features_json"]) as f:
            data = json.load(f)

        assert "metadata" in data
        assert "global_stats" in data
        assert "features" in data
        assert data["global_stats"]["total_features"] == 1024


# ============================================================================
# Full End-to-End Pipeline Test
# ============================================================================

class TestFullPipeline:
    """Complete end-to-end pipeline test."""

    @pytest.mark.integration
    @pytest.mark.slow
    def test_complete_pipeline(self, tmp_path):
        """Test complete pipeline from sequences to reports."""
        # Step 1: Generate test sequences
        sequences = [
            "ATCGATCGATCGATCG" * 10,
            "TATAAAAATCGATCGA" * 10,  # TATA-containing
            "GCTAGCTAGCTAGCTA" * 10,
            "CAGGTGAGCTAGCTAG" * 10,  # Splice site-like
        ]

        # Step 2: Mock backbone and get activations
        hidden_dim = 256
        seq_len = 100

        activations = torch.randn(len(sequences), seq_len, hidden_dim)
        flat_activations = activations.view(-1, hidden_dim)

        # Step 3: Train SAE
        sae, training_state = train_sae_on_activations(
            activations=flat_activations,
            num_epochs=2,
            batch_size=64,
            hidden_dim=512,
            device="cpu",
            output_dir=str(tmp_path / "sae"),
            use_wandb=False,
        )

        assert sae is not None
        assert training_state.step > 0

        # Step 4: Analyze features
        feature_stats, global_stats = analyze_features(
            sae=sae,
            activations=activations,
            sequences=sequences,
            device="cpu",
            show_progress=False,
        )

        assert len(feature_stats) == sae.hidden_dim
        assert global_stats.total_features == sae.hidden_dim

        # Step 5: Get feature activations
        with torch.no_grad():
            sae_features = sae.get_feature_activations(flat_activations)

        # Step 6: Discover circuits
        layer_features = {
            "layer_3": sae_features[:200],  # First half
            "layer_5": sae_features[200:],  # Second half
        }

        circuits = discover_circuits(
            layer_features=layer_features,
            layers=[3, 5],
            method="correlation",
            correlation_threshold=0.2,
        )

        # Step 7: Test grammar rules
        tester = GrammarTester(sae=sae, device="cpu")

        # Generate and run grammar tests
        tata_rule = DNA_GRAMMAR_RULES["tata_box"]
        test_seqs = tester.generate_test_sequences(tata_rule, n_positive=5, n_negative=5)

        assert len(test_seqs) == 10

        # Step 8: Generate explanations (mocked)
        agent = ExplainerAgent(backend="openai")
        agent.client = None

        # Explain top features
        top_stats = sorted(feature_stats, key=lambda x: -x.activation_frequency)[:5]
        explanations = agent.batch_explain_features(top_stats, show_progress=False)

        assert len(explanations) == 5

        # Step 9: Generate reports
        outputs = generate_full_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            output_dir=str(tmp_path / "reports"),
            explanations=explanations,
            circuits=circuits,
        )

        # Verify all outputs exist
        assert len(outputs) >= 3
        for path in outputs.values():
            assert Path(path).exists()

        # Step 10: Verify report content
        with open(outputs["features_json"]) as f:
            report = json.load(f)

        assert report["global_stats"]["total_features"] == sae.hidden_dim
        assert report["metadata"]["num_features"] > 0


class TestPipelineEdgeCases:
    """Tests for pipeline edge cases and error handling."""

    @pytest.mark.integration
    def test_empty_activations(self, tmp_path):
        """Test handling of empty activations."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        # Empty activations should be handled gracefully
        empty_acts = torch.zeros(10, 64)

        with torch.no_grad():
            features = sae.get_feature_activations(empty_acts)

        # Should produce valid (possibly zero) output
        assert features.shape == (10, 256)

    @pytest.mark.integration
    def test_single_sequence(self, tmp_path):
        """Test pipeline with single sequence."""
        sequences = ["ATCGATCGATCG" * 20]
        activations = torch.randn(1, 100, 64)
        flat_activations = activations.view(-1, 64)

        sae, state = train_sae_on_activations(
            activations=flat_activations,
            num_epochs=1,
            batch_size=32,
            device="cpu",
            output_dir=str(tmp_path),
            use_wandb=False,
        )

        assert sae is not None

    @pytest.mark.integration
    def test_mismatched_dimensions(self):
        """Test error handling for mismatched dimensions."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        wrong_dim_input = torch.randn(10, 128)  # Wrong dimension

        with pytest.raises(Exception):  # Should raise some error
            sae(wrong_dim_input)


class TestPipelineConfigs:
    """Tests for pipeline with various configurations."""

    @pytest.mark.integration
    def test_different_sae_configs(self, tmp_path):
        """Test SAE training with different configs."""
        activations = torch.randn(200, 64)

        configs = [
            {"hidden_dim": 128, "k": 16},
            {"hidden_dim": 512, "k": 64},
        ]

        for config in configs:
            sae, state = train_sae_on_activations(
                activations=activations,
                sae_config=config,
                num_epochs=1,
                batch_size=32,
                device="cpu",
                output_dir=str(tmp_path / f"sae_{config['hidden_dim']}"),
                use_wandb=False,
            )

            assert sae.hidden_dim == config["hidden_dim"]
            assert sae.k == config["k"]

    @pytest.mark.integration
    def test_different_report_formats(self, tmp_path):
        """Test report generation with all formats."""
        from genomecircuits.models.feature_stats import FeatureStats, GlobalStats

        stats = [
            FeatureStats(
                feature_idx=0,
                activation_frequency=0.1,
                mean_activation=1.0,
                max_activation=3.0,
                std_activation=0.5,
                kmer_counts={},
            )
        ]

        global_stats = GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=32.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.5,
        )

        generator = ReportGenerator(output_dir=str(tmp_path))

        for fmt in ["json", "markdown", "html"]:
            path = generator.generate_feature_report(
                feature_stats=stats,
                global_stats=global_stats,
                format=fmt,
            )

            assert Path(path).exists()
            assert path.endswith(f".{fmt}" if fmt != "markdown" else ".md")
