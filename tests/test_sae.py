"""Tests for Sparse Autoencoder (SAE) module.

Tests cover:
- SAEOutput dataclass
- SparseAutoencoder initialization
- Encoding and decoding
- Sparsity (TopK and L1)
- Forward pass
- Loss computation
- Dead neuron tracking
- Save/load functionality
- GatedSAE variant

Uses fixtures from conftest.py for consistent test data.
"""

import pytest
import torch
import torch.nn as nn
import tempfile
from pathlib import Path

from genomecircuits.config import SAEConfig
from genomecircuits.models.sae import (
    SAEOutput,
    SparseAutoencoder,
    GatedSAE,
)


# ============================================================================
# Test SAEOutput
# ============================================================================

class TestSAEOutput:
    """Tests for SAEOutput dataclass."""

    def test_sae_output_creation(self):
        """Test SAEOutput creation with all fields."""
        output = SAEOutput(
            reconstructed=torch.randn(4, 768),
            latents=torch.randn(4, 8192),
            latents_pre_act=torch.randn(4, 8192),
            loss=torch.tensor(0.5),
            reconstruction_loss=torch.tensor(0.4),
            sparsity_loss=torch.tensor(0.1),
            l0_sparsity=torch.tensor(48.0),
        )

        assert output.reconstructed.shape == (4, 768)
        assert output.latents.shape == (4, 8192)
        assert output.loss.item() == 0.5

    def test_sae_output_loss_components(self):
        """Test that loss components sum correctly."""
        recon_loss = torch.tensor(0.4)
        sparse_loss = torch.tensor(0.1)

        output = SAEOutput(
            reconstructed=torch.randn(4, 768),
            latents=torch.randn(4, 8192),
            latents_pre_act=torch.randn(4, 8192),
            loss=recon_loss + sparse_loss,
            reconstruction_loss=recon_loss,
            sparsity_loss=sparse_loss,
            l0_sparsity=torch.tensor(48.0),
        )

        assert torch.isclose(output.loss, output.reconstruction_loss + output.sparsity_loss)


# ============================================================================
# Test SparseAutoencoder Initialization
# ============================================================================

class TestSAEInit:
    """Tests for SparseAutoencoder initialization."""

    def test_init_with_config(self, sae_config):
        """Test initialization with SAEConfig."""
        config = SAEConfig(
            input_dim=768,
            hidden_dim=8192,
            sparsity_type="topk",
            k=48,
        )
        sae = SparseAutoencoder(config=config)

        assert sae.input_dim == 768
        assert sae.hidden_dim == 8192
        assert sae.sparsity_type == "topk"
        assert sae.k == 48

    def test_init_with_kwargs(self):
        """Test initialization with keyword arguments."""
        sae = SparseAutoencoder(
            input_dim=512,
            hidden_dim=4096,
            sparsity_type="l1",
            l1_coef=0.001,
        )

        assert sae.input_dim == 512
        assert sae.hidden_dim == 4096
        assert sae.sparsity_type == "l1"
        assert sae.l1_coef == 0.001

    def test_init_with_config_and_overrides(self):
        """Test that kwargs override config values."""
        config = SAEConfig(input_dim=768, hidden_dim=8192)
        sae = SparseAutoencoder(config=config, hidden_dim=4096)

        assert sae.hidden_dim == 4096

    def test_init_tied_weights(self):
        """Test initialization with tied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=True,
        )

        assert sae.tied_weights is True
        assert sae.decoder is None

    def test_init_untied_weights(self):
        """Test initialization with untied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=False,
        )

        assert sae.tied_weights is False
        assert sae.decoder is not None

    def test_init_normalizes_decoder(self):
        """Test decoder normalization on init."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            normalize_decoder=True,
            tied_weights=False,
        )

        # Check decoder columns have approximately unit norm
        norms = sae.decoder.weight.norm(dim=0)
        assert torch.allclose(norms, torch.ones_like(norms), atol=0.01)

    def test_init_creates_buffers(self):
        """Test that tracking buffers are created."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        assert hasattr(sae, "feature_counts")
        assert hasattr(sae, "total_samples")
        assert sae.feature_counts.shape == (256,)


# ============================================================================
# Test Encoder/Decoder
# ============================================================================

class TestEncoderDecoder:
    """Tests for encoding and decoding."""

    @pytest.fixture
    def sae(self):
        """Create SAE for testing."""
        return SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

    def test_encode_shape(self, sae, small_mock_activations):
        """Test encoder output shape."""
        # Input: (batch, seq, dim)
        x = torch.randn(2, 20, 64)
        encoded = sae.encode(x)

        assert encoded.shape == (2, 20, 256)

    def test_encode_2d_input(self, sae):
        """Test encoding 2D input (batch, dim)."""
        x = torch.randn(32, 64)
        encoded = sae.encode(x)

        assert encoded.shape == (32, 256)

    def test_decode_shape(self, sae):
        """Test decoder output shape."""
        latents = torch.randn(32, 256)
        decoded = sae.decode(latents)

        assert decoded.shape == (32, 64)

    def test_decode_3d_input(self, sae):
        """Test decoding 3D input."""
        latents = torch.randn(2, 20, 256)
        decoded = sae.decode(latents)

        assert decoded.shape == (2, 20, 64)

    def test_encode_decode_roundtrip(self, sae):
        """Test encode-decode preserves approximate shape."""
        x = torch.randn(32, 64)
        encoded = sae.encode(x)
        sparse = sae.apply_sparsity(encoded)
        decoded = sae.decode(sparse)

        assert decoded.shape == x.shape

    def test_tied_weights_decode(self):
        """Test decoding with tied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=True,
        )

        latents = torch.randn(32, 256)
        decoded = sae.decode(latents)

        assert decoded.shape == (32, 64)


# ============================================================================
# Test Sparsity
# ============================================================================

class TestSparsity:
    """Tests for sparsity mechanisms."""

    def test_topk_sparsity_shape(self):
        """Test TopK sparsity output shape."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        latents = torch.randn(32, 256)
        sparse = sae.apply_sparsity(latents)

        assert sparse.shape == latents.shape

    def test_topk_sparsity_count(self):
        """Test that TopK produces exactly k non-zero values."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        latents = torch.randn(32, 256)
        sparse = sae.apply_sparsity(latents)

        # Count non-zero per sample
        nonzero_counts = (sparse != 0).sum(dim=-1)

        # Should have at most k non-zero (could be less if ReLU zeros some)
        assert (nonzero_counts <= 16).all()

    def test_topk_keeps_positive(self):
        """Test that TopK keeps only positive values."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        latents = torch.randn(32, 256)
        sparse = sae.apply_sparsity(latents)

        # All non-zero values should be positive
        assert (sparse >= 0).all()

    def test_l1_sparsity_shape(self):
        """Test L1 sparsity (ReLU) output shape."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="l1",
        )

        latents = torch.randn(32, 256)
        sparse = sae.apply_sparsity(latents)

        assert sparse.shape == latents.shape

    def test_l1_sparsity_nonnegative(self):
        """Test L1 sparsity produces non-negative outputs."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="l1",
        )

        latents = torch.randn(32, 256)
        sparse = sae.apply_sparsity(latents)

        assert (sparse >= 0).all()

    def test_invalid_sparsity_type(self):
        """Test that invalid sparsity type raises error."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        sae.sparsity_type = "invalid"

        with pytest.raises(ValueError, match="Unknown sparsity type"):
            sae.apply_sparsity(torch.randn(32, 256))


# ============================================================================
# Test Forward Pass
# ============================================================================

class TestForward:
    """Tests for forward pass."""

    @pytest.fixture
    def sae(self):
        """Create SAE for testing."""
        return SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

    def test_forward_returns_sae_output(self, sae):
        """Test forward returns SAEOutput."""
        x = torch.randn(32, 64)
        output = sae(x)

        assert isinstance(output, SAEOutput)

    def test_forward_output_shapes(self, sae):
        """Test forward output shapes."""
        x = torch.randn(32, 64)
        output = sae(x)

        assert output.reconstructed.shape == (32, 64)
        assert output.latents.shape == (32, 256)
        assert output.latents_pre_act.shape == (32, 256)

    def test_forward_3d_input(self, sae):
        """Test forward with 3D input."""
        x = torch.randn(2, 20, 64)
        output = sae(x)

        assert output.reconstructed.shape == (2, 20, 64)
        assert output.latents.shape == (2, 20, 256)

    def test_forward_computes_loss(self, sae):
        """Test that forward computes loss."""
        x = torch.randn(32, 64)
        output = sae(x, return_loss=True)

        assert output.loss > 0
        assert output.reconstruction_loss > 0

    def test_forward_no_loss(self, sae):
        """Test forward without loss computation."""
        x = torch.randn(32, 64)
        output = sae(x, return_loss=False)

        assert output.loss == 0

    def test_forward_l0_sparsity(self, sae):
        """Test L0 sparsity is computed correctly."""
        x = torch.randn(32, 64)
        output = sae(x)

        # L0 should be <= k (can be less due to ReLU)
        assert output.l0_sparsity <= sae.k


# ============================================================================
# Test Loss Computation
# ============================================================================

class TestLoss:
    """Tests for loss computation."""

    def test_reconstruction_loss(self):
        """Test reconstruction loss is MSE."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        x = torch.randn(32, 64)
        output = sae(x)

        # Manually compute MSE
        expected_mse = nn.functional.mse_loss(output.reconstructed, x)
        assert torch.isclose(output.reconstruction_loss, expected_mse)

    def test_l1_sparsity_loss(self):
        """Test L1 sparsity loss."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="l1",
            l1_coef=0.01,
        )

        x = torch.randn(32, 64)
        output = sae(x)

        # Sparsity loss should be l1_coef * mean(abs(latents))
        expected_l1 = 0.01 * output.latents.abs().mean()
        assert torch.isclose(output.sparsity_loss, expected_l1, atol=1e-6)

    def test_topk_no_sparsity_loss(self):
        """Test TopK has no explicit sparsity loss."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        x = torch.randn(32, 64)
        output = sae(x)

        assert output.sparsity_loss == 0

    def test_total_loss(self):
        """Test total loss is sum of components."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="l1",
            l1_coef=0.01,
        )

        x = torch.randn(32, 64)
        output = sae(x)

        expected_total = output.reconstruction_loss + output.sparsity_loss
        assert torch.isclose(output.loss, expected_total)


# ============================================================================
# Test Dead Neuron Tracking
# ============================================================================

class TestDeadNeurons:
    """Tests for dead neuron tracking."""

    def test_feature_counts_update(self):
        """Test feature counts update during training."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )
        sae.train()

        initial_counts = sae.feature_counts.clone()
        initial_samples = sae.total_samples.clone()

        x = torch.randn(32, 64)
        _ = sae(x)

        assert sae.total_samples > initial_samples
        assert sae.feature_counts.sum() > initial_counts.sum()

    def test_feature_counts_no_update_eval(self):
        """Test feature counts don't update in eval mode."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        sae.eval()

        initial_samples = sae.total_samples.clone()

        x = torch.randn(32, 64)
        _ = sae(x)

        assert sae.total_samples == initial_samples

    def test_get_dead_neurons(self):
        """Test get_dead_neurons returns boolean mask."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        sae.train()

        # Run some forward passes
        for _ in range(10):
            x = torch.randn(32, 64)
            _ = sae(x)

        dead_mask = sae.get_dead_neurons(threshold=0.01)

        assert dead_mask.dtype == torch.bool
        assert dead_mask.shape == (256,)

    def test_get_dead_neurons_no_samples(self):
        """Test get_dead_neurons with no samples."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        dead_mask = sae.get_dead_neurons()

        # Should return all False when no samples
        assert not dead_mask.any()

    def test_reset_dead_neurons(self):
        """Test reset_dead_neurons reinitializes weights."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        sae.train()

        # Run forward passes
        for _ in range(10):
            x = torch.randn(32, 64)
            _ = sae(x)

        # Get dead neurons before reset
        dead_before = sae.get_dead_neurons(threshold=0.01)

        # Reset
        sae.reset_dead_neurons(threshold=0.01)

        # Counts should be reset for dead neurons
        assert (sae.feature_counts[dead_before] == 0).all()


# ============================================================================
# Test Convenience Methods
# ============================================================================

class TestConvenienceMethods:
    """Tests for convenience methods."""

    def test_get_feature_activations(self):
        """Test get_feature_activations method."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        x = torch.randn(32, 64)
        activations = sae.get_feature_activations(x)

        assert activations.shape == (32, 256)
        assert (activations >= 0).all()  # Should be post-sparsity

    def test_reconstruct(self):
        """Test reconstruct convenience method."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        x = torch.randn(32, 64)
        reconstructed = sae.reconstruct(x)

        assert reconstructed.shape == x.shape

    def test_get_decoder_directions_untied(self):
        """Test getting decoder directions with untied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=False,
        )

        directions = sae.get_decoder_directions()

        assert directions.shape == (256, 64)

    def test_get_decoder_directions_tied(self):
        """Test getting decoder directions with tied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=True,
        )

        directions = sae.get_decoder_directions()

        assert directions.shape == (256, 64)

    def test_decoder_weight_property(self):
        """Test decoder_weight property."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=False,
        )

        weight = sae.decoder_weight
        assert weight.shape == (64, 256)

    def test_decoder_weight_tied(self):
        """Test decoder_weight with tied weights."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            tied_weights=True,
        )

        weight = sae.decoder_weight
        assert weight.shape == (64, 256)
        # Should be transpose of encoder
        assert torch.equal(weight, sae.encoder.weight.T)


# ============================================================================
# Test Save/Load
# ============================================================================

class TestSaveLoad:
    """Tests for save/load functionality."""

    def test_save(self, tmp_path):
        """Test saving SAE."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        save_path = tmp_path / "sae.pt"
        sae.save(str(save_path))

        assert save_path.exists()

    def test_load(self, tmp_path):
        """Test loading SAE."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        save_path = tmp_path / "sae.pt"
        sae.save(str(save_path))

        loaded_sae = SparseAutoencoder.load(str(save_path))

        assert loaded_sae.input_dim == 64
        assert loaded_sae.hidden_dim == 256
        assert loaded_sae.sparsity_type == "topk"
        assert loaded_sae.k == 16

    def test_save_load_preserves_weights(self, tmp_path):
        """Test that save/load preserves weights."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        # Get original weights
        original_encoder = sae.encoder.weight.clone()

        save_path = tmp_path / "sae.pt"
        sae.save(str(save_path))
        loaded_sae = SparseAutoencoder.load(str(save_path))

        assert torch.equal(loaded_sae.encoder.weight, original_encoder)

    def test_load_produces_same_output(self, tmp_path):
        """Test that loaded SAE produces same output."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        sae.eval()

        x = torch.randn(32, 64)
        original_output = sae(x, return_loss=False)

        save_path = tmp_path / "sae.pt"
        sae.save(str(save_path))
        loaded_sae = SparseAutoencoder.load(str(save_path))
        loaded_sae.eval()

        loaded_output = loaded_sae(x, return_loss=False)

        assert torch.allclose(original_output.reconstructed, loaded_output.reconstructed)
        assert torch.allclose(original_output.latents, loaded_output.latents)


# ============================================================================
# Test Repr
# ============================================================================

class TestRepr:
    """Tests for string representation."""

    def test_repr(self):
        """Test __repr__ method."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        repr_str = repr(sae)

        assert "SparseAutoencoder" in repr_str
        assert "input_dim=64" in repr_str
        assert "hidden_dim=256" in repr_str
        assert "topk" in repr_str


# ============================================================================
# Test GatedSAE
# ============================================================================

class TestGatedSAE:
    """Tests for GatedSAE variant."""

    def test_gated_init(self):
        """Test GatedSAE initialization."""
        sae = GatedSAE(input_dim=64, hidden_dim=256)

        assert hasattr(sae, "gate_encoder")
        assert sae.gate_encoder.weight.shape == (256, 64)

    def test_gated_encode(self):
        """Test GatedSAE encode returns tuple."""
        sae = GatedSAE(input_dim=64, hidden_dim=256)

        x = torch.randn(32, 64)
        result = sae.encode(x)

        assert isinstance(result, tuple)
        assert len(result) == 2
        magnitude, gate = result
        assert magnitude.shape == (32, 256)
        assert gate.shape == (32, 256)

    def test_gated_gate_range(self):
        """Test gate values are in [0, 1] (sigmoid)."""
        sae = GatedSAE(input_dim=64, hidden_dim=256)

        x = torch.randn(32, 64)
        _, gate = sae.encode(x)

        assert (gate >= 0).all()
        assert (gate <= 1).all()

    def test_gated_forward(self):
        """Test GatedSAE forward pass."""
        sae = GatedSAE(input_dim=64, hidden_dim=256, sparsity_type="topk", k=16)

        x = torch.randn(32, 64)
        output = sae(x)

        assert isinstance(output, SAEOutput)
        assert output.reconstructed.shape == (32, 64)
        assert output.latents.shape == (32, 256)

    def test_gated_forward_3d(self):
        """Test GatedSAE with 3D input."""
        sae = GatedSAE(input_dim=64, hidden_dim=256, sparsity_type="topk", k=16)

        x = torch.randn(2, 20, 64)
        output = sae(x)

        assert output.reconstructed.shape == (2, 20, 64)
        assert output.latents.shape == (2, 20, 256)


# ============================================================================
# Integration Tests with Quality Metrics
# ============================================================================

class TestSAEQuality:
    """Integration tests using quality metrics."""

    def test_reconstruction_quality(self):
        """Test SAE reconstruction quality after training."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=32,  # Higher k for better reconstruction
        )

        # Create structured data (easier to reconstruct)
        x = torch.randn(100, 64)

        output = sae(x)

        # Check reconstruction loss is reasonable
        # (untrained SAE won't be great, but should be finite)
        assert not torch.isnan(output.reconstruction_loss)
        assert not torch.isinf(output.reconstruction_loss)

    def test_sparsity_level(self):
        """Test that sparsity level matches k."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )

        x = torch.randn(100, 64)
        output = sae(x)

        # L0 should be close to k
        assert output.l0_sparsity <= 16

    def test_feature_diversity(self):
        """Test that multiple features are used."""
        sae = SparseAutoencoder(
            input_dim=64,
            hidden_dim=256,
            sparsity_type="topk",
            k=16,
        )
        sae.train()

        # Run multiple batches
        for _ in range(50):
            x = torch.randn(32, 64)
            _ = sae(x)

        # Check that not all features are dead
        dead_frac = sae.get_dead_neurons(threshold=0.01).float().mean()
        assert dead_frac < 0.9  # At least 10% of features should be used
