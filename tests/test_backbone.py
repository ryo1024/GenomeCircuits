"""Tests for DNA backbone model wrapper.

Tests cover:
- Configuration handling
- Model initialization
- Tokenization
- Forward pass
- Hook registration and activation capture
- Embedding extraction
- Batch processing

Note: Tests use mocked models to avoid downloading large model weights.
Integration tests with real models are marked with @pytest.mark.slow.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch, PropertyMock
from dataclasses import dataclass

from genomecircuits.config import BackboneConfig, Config
from genomecircuits.models.backbone import (
    DNABackbone,
    HookPoint,
    ActivationOutput,
)


# ============================================================================
# Test HookPoint
# ============================================================================

class TestHookPoint:
    """Tests for HookPoint dataclass."""

    def test_hookpoint_creation(self):
        """Test basic HookPoint creation."""
        hp = HookPoint(name="layer_0_residual", layer_idx=0, component="residual")
        assert hp.name == "layer_0_residual"
        assert hp.layer_idx == 0
        assert hp.component == "residual"

    def test_hookpoint_defaults(self):
        """Test HookPoint default values."""
        hp = HookPoint(name="test")
        assert hp.layer_idx is None
        assert hp.component == "residual"

    def test_hookpoint_components(self):
        """Test various component types."""
        components = ["residual", "mlp", "attention", "attention_output", "mlp_output"]
        for comp in components:
            hp = HookPoint(name=f"layer_0_{comp}", layer_idx=0, component=comp)
            assert hp.component == comp


# ============================================================================
# Test ActivationOutput
# ============================================================================

class TestActivationOutput:
    """Tests for ActivationOutput dataclass."""

    def test_activation_output_basic(self):
        """Test basic ActivationOutput creation."""
        logits = torch.randn(2, 10, 768)
        output = ActivationOutput(logits=logits)

        assert output.logits.shape == (2, 10, 768)
        assert output.hidden_states is None
        assert output.attentions is None
        assert output.hooked_activations == {}

    def test_activation_output_with_hidden_states(self):
        """Test ActivationOutput with hidden states."""
        logits = torch.randn(2, 10, 768)
        hidden_states = tuple(torch.randn(2, 10, 768) for _ in range(3))

        output = ActivationOutput(logits=logits, hidden_states=hidden_states)

        assert len(output.hidden_states) == 3
        assert output.hidden_states[0].shape == (2, 10, 768)

    def test_activation_output_with_hooked(self):
        """Test ActivationOutput with hooked activations."""
        logits = torch.randn(2, 10, 768)
        hooked = {"layer_0_residual": torch.randn(2, 10, 768)}

        output = ActivationOutput(logits=logits, hooked_activations=hooked)

        assert "layer_0_residual" in output.hooked_activations
        assert output.hooked_activations["layer_0_residual"].shape == (2, 10, 768)


# ============================================================================
# Mock Model Fixtures
# ============================================================================

@pytest.fixture
def mock_transformer_layer():
    """Create a mock transformer layer."""
    layer = MagicMock(spec=nn.Module)
    layer.attention = MagicMock(spec=nn.Module)
    layer.mlp = MagicMock(spec=nn.Module)
    return layer


@pytest.fixture
def mock_encoder(mock_transformer_layer):
    """Create a mock encoder with layers."""
    encoder = MagicMock()
    encoder.layer = nn.ModuleList([mock_transformer_layer for _ in range(4)])
    return encoder


@pytest.fixture
def mock_model_config():
    """Create a mock model config."""
    config = MagicMock()
    config.hidden_size = 768
    return config


@pytest.fixture
def mock_model(mock_encoder, mock_model_config):
    """Create a mock HuggingFace model."""
    model = MagicMock(spec=nn.Module)
    model.encoder = mock_encoder
    model.config = mock_model_config

    # Mock forward to return proper output
    def mock_forward(**kwargs):
        batch_size = kwargs.get("input_ids").shape[0]
        seq_len = kwargs.get("input_ids").shape[1]
        output = MagicMock()
        output.last_hidden_state = torch.randn(batch_size, seq_len, 768)
        output.hidden_states = None
        output.attentions = None
        return output

    model.__call__ = mock_forward
    model.to = MagicMock(return_value=model)
    model.parameters = MagicMock(return_value=[torch.randn(10)])
    model.gradient_checkpointing_enable = MagicMock()

    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer."""
    tokenizer = MagicMock()

    def mock_tokenize(sequences, **kwargs):
        if isinstance(sequences, str):
            sequences = [sequences]
        batch_size = len(sequences)
        # Estimate token count (~6 chars per token for DNA)
        max_len = max(len(s) // 6 + 2 for s in sequences)
        max_len = min(max_len, kwargs.get("max_length", 1024))

        return {
            "input_ids": torch.randint(0, 100, (batch_size, max_len)),
            "attention_mask": torch.ones(batch_size, max_len),
        }

    tokenizer.__call__ = mock_tokenize
    return tokenizer


# ============================================================================
# Test DNABackbone Initialization
# ============================================================================

class TestDNABackboneInit:
    """Tests for DNABackbone initialization."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_init_with_config(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test initialization with BackboneConfig."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        config = BackboneConfig(
            model_name="test-model",
            device="cpu",
            dtype="float32",
        )
        backbone = DNABackbone(config=config)

        assert backbone.config.model_name == "test-model"
        assert backbone.config.device == "cpu"
        mock_auto_model.from_pretrained.assert_called_once()

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_init_with_kwargs(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test initialization with keyword arguments."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(model_name="test-model", device="cpu", dtype="float32")

        assert backbone.config.model_name == "test-model"

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_architecture_info(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test architecture info extraction."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(model_name="test-model", device="cpu")

        assert backbone.num_layers == 4
        assert backbone.hidden_size == 768

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_dtype_mapping(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test dtype string to torch dtype mapping."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        for dtype_str, expected in [
            ("float16", torch.float16),
            ("float32", torch.float32),
            ("bfloat16", torch.bfloat16),
        ]:
            backbone = DNABackbone(device="cpu", dtype=dtype_str)
            assert backbone.dtype == expected


# ============================================================================
# Test Hookable Points
# ============================================================================

class TestHookablePoints:
    """Tests for hook point discovery."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_get_hookable_points(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test discovery of hookable points."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        points = backbone.get_hookable_points()

        # Should have 5 points per layer (residual, attention, attention_output, mlp, mlp_output)
        assert len(points) == 4 * 5  # 4 layers, 5 components

        # Check layer 0 points exist
        layer_0_names = [p.name for p in points if p.layer_idx == 0]
        assert "layer_0_residual" in layer_0_names
        assert "layer_0_attention" in layer_0_names
        assert "layer_0_mlp" in layer_0_names


# ============================================================================
# Test Hook Registration
# ============================================================================

class TestHookRegistration:
    """Tests for hook registration functionality."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_register_hook_with_hookpoint(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test registering hook with HookPoint object."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        hook_point = HookPoint(name="layer_0_residual", layer_idx=0, component="residual")
        backbone.register_hook(hook_point)

        assert len(backbone._hooks) == 1
        assert "layer_0_residual" in backbone._hook_functions

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_register_hook_with_string(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test registering hook with string name."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        backbone.register_hook("layer_0_residual")

        assert len(backbone._hooks) == 1

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_register_hooks_at_layers(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test registering hooks at multiple layers."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        backbone.register_hooks_at_layers(layers=[0, 1, 2], components=["residual", "mlp"])

        assert len(backbone._hooks) == 6  # 3 layers * 2 components

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_clear_hooks(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test clearing registered hooks."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        backbone.register_hooks_at_layers(layers=[0, 1], components=["residual"])
        assert len(backbone._hooks) == 2

        backbone.clear_hooks()
        assert len(backbone._hooks) == 0
        assert len(backbone._hook_functions) == 0

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_hooks_context_manager(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test hooks context manager."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")

        with backbone.hooks_context(layers=[0, 1], components=["residual"]):
            assert len(backbone._hooks) == 2

        # Hooks should be cleared after context
        assert len(backbone._hooks) == 0


# ============================================================================
# Test Tokenization
# ============================================================================

class TestTokenization:
    """Tests for tokenization functionality."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_tokenize_single_sequence(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test tokenizing a single sequence."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        tokens = backbone.tokenize("ATCGATCGATCG")

        assert "input_ids" in tokens
        assert tokens["input_ids"].dim() == 2

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_tokenize_batch(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test tokenizing a batch of sequences."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        sequences = ["ATCGATCG", "GCTAGCTA", "TTTTAAAA"]
        tokens = backbone.tokenize(sequences)

        assert tokens["input_ids"].shape[0] == 3

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_tokenize_with_max_length(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test tokenization with max length."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        tokens = backbone.tokenize("ATCG" * 1000, max_length=50)

        # Tokenizer should respect max_length
        mock_tokenizer.assert_called()


# ============================================================================
# Test Forward Pass
# ============================================================================

class TestForwardPass:
    """Tests for forward pass functionality."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_forward_with_input_ids(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test forward pass with input_ids."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")

        input_ids = torch.randint(0, 100, (2, 10))
        output = backbone.forward(input_ids=input_ids)

        assert isinstance(output, ActivationOutput)
        assert output.logits is not None

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_forward_with_sequences(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test forward pass with raw sequences."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")

        output = backbone.forward(sequences=["ATCGATCG", "GCTAGCTA"])

        assert isinstance(output, ActivationOutput)
        assert output.logits is not None


# ============================================================================
# Test Embedding
# ============================================================================

class TestEmbedding:
    """Tests for embedding extraction."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_embed_mean_pooling(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test embedding with mean pooling."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        embeddings = backbone.embed(["ATCGATCG", "GCTAGCTA"], pooling="mean")

        assert embeddings.shape[0] == 2
        assert embeddings.shape[1] == 768

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_embed_cls_pooling(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test embedding with CLS token pooling."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        embeddings = backbone.embed(["ATCGATCG"], pooling="cls")

        assert embeddings.shape[0] == 1
        assert embeddings.shape[1] == 768

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_embed_max_pooling(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test embedding with max pooling."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        embeddings = backbone.embed(["ATCGATCG"], pooling="max")

        assert embeddings.shape[1] == 768

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_embed_invalid_pooling(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test that invalid pooling raises error."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")

        with pytest.raises(ValueError, match="Unknown pooling"):
            backbone.embed(["ATCGATCG"], pooling="invalid")


# ============================================================================
# Test Get Activations
# ============================================================================

class TestGetActivations:
    """Tests for activation extraction."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_get_activations_single_layer(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test getting activations from a single layer."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")

        # The activations will come from hooks, which we've mocked
        # So this tests the flow without actual model computation
        activations = backbone.get_activations(
            sequences=["ATCGATCG"],
            layers=[0],
            components=["residual"],
        )

        # Hooks are cleared after get_activations
        assert len(backbone._hooks) == 0


# ============================================================================
# Test Configuration
# ============================================================================

class TestBackboneConfig:
    """Tests for BackboneConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = BackboneConfig()

        assert config.model_name == "InstaDeepAI/nucleotide-transformer-500m-1000g"
        assert config.device == "cuda"
        assert config.dtype == "float16"
        assert config.max_length == 1024
        assert config.use_gradient_checkpointing is False

    def test_custom_config(self):
        """Test custom configuration values."""
        config = BackboneConfig(
            model_name="test-model",
            device="cpu",
            dtype="float32",
            max_length=512,
            use_gradient_checkpointing=True,
        )

        assert config.model_name == "test-model"
        assert config.device == "cpu"
        assert config.max_length == 512
        assert config.use_gradient_checkpointing is True


# ============================================================================
# Test Repr
# ============================================================================

class TestRepr:
    """Tests for string representation."""

    @patch("genomecircuits.models.backbone.AutoModel")
    @patch("genomecircuits.models.backbone.AutoTokenizer")
    def test_repr(self, mock_auto_tokenizer, mock_auto_model, mock_model, mock_tokenizer):
        """Test string representation."""
        mock_auto_model.from_pretrained.return_value = mock_model
        mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer

        backbone = DNABackbone(device="cpu")
        repr_str = repr(backbone)

        assert "DNABackbone" in repr_str
        assert "num_layers" in repr_str
        assert "hidden_size" in repr_str


# ============================================================================
# Integration Tests (require actual model downloads)
# ============================================================================

@pytest.mark.slow
@pytest.mark.integration
class TestDNABackboneIntegration:
    """Integration tests with real model (requires network and GPU)."""

    @pytest.fixture(autouse=True)
    def skip_if_no_model(self):
        """Skip if model is not available."""
        try:
            from transformers import AutoModel
        except ImportError:
            pytest.skip("transformers not installed")

    def test_real_model_initialization(self):
        """Test initialization with real model (downloads model)."""
        # This test is expensive - only run manually
        pytest.skip("Skipping real model test by default")

        backbone = DNABackbone(
            model_name="InstaDeepAI/nucleotide-transformer-500m-1000g",
            device="cpu",
            dtype="float32",
        )

        assert backbone.num_layers > 0
        assert backbone.hidden_size > 0

    def test_real_forward_pass(self):
        """Test forward pass with real model."""
        pytest.skip("Skipping real model test by default")

        backbone = DNABackbone(device="cpu", dtype="float32")
        output = backbone.forward(sequences=["ATCGATCGATCGATCG"])

        assert output.logits is not None
        assert output.logits.shape[0] == 1
