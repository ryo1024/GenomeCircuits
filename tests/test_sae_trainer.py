"""Tests for SAE Training Module.

Tests cover:
- TrainingMetrics dataclass
- TrainingState dataclass
- SAETrainer initialization
- Optimizer and scheduler setup
- Training loop (mocked)
- Evaluation
- Checkpointing
- Callbacks
- train_sae_on_activations convenience function
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from unittest.mock import MagicMock, patch

from genomecircuits.config import SAETrainerConfig
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import (
    TrainingMetrics,
    TrainingState,
    SAETrainer,
    train_sae_on_activations,
)


# ============================================================================
# Test TrainingMetrics
# ============================================================================

class TestTrainingMetrics:
    """Tests for TrainingMetrics dataclass."""

    def test_metrics_creation(self):
        """Test basic metrics creation."""
        metrics = TrainingMetrics(
            step=100,
            epoch=1,
            loss=0.5,
            reconstruction_loss=0.4,
            sparsity_loss=0.1,
            l0_sparsity=48.0,
            dead_neuron_fraction=0.05,
            learning_rate=1e-4,
            grad_norm=1.5,
        )

        assert metrics.step == 100
        assert metrics.loss == 0.5
        assert metrics.l0_sparsity == 48.0

    def test_metrics_defaults(self):
        """Test default values."""
        metrics = TrainingMetrics()

        assert metrics.step == 0
        assert metrics.loss == 0.0
        assert metrics.learning_rate == 0.0

    def test_metrics_to_dict(self):
        """Test conversion to dictionary."""
        metrics = TrainingMetrics(step=100, loss=0.5)
        result = metrics.to_dict()

        assert isinstance(result, dict)
        assert result["step"] == 100
        assert result["loss"] == 0.5


# ============================================================================
# Test TrainingState
# ============================================================================

class TestTrainingState:
    """Tests for TrainingState dataclass."""

    def test_state_creation(self):
        """Test basic state creation."""
        state = TrainingState()

        assert state.step == 0
        assert state.epoch == 0
        assert state.best_loss == float("inf")
        assert state.metrics_history == []

    def test_state_with_history(self):
        """Test state with metrics history."""
        metrics = TrainingMetrics(step=1, loss=0.5)
        state = TrainingState(
            step=100,
            epoch=5,
            best_loss=0.3,
            metrics_history=[metrics],
        )

        assert len(state.metrics_history) == 1
        assert state.metrics_history[0].loss == 0.5


# ============================================================================
# Test SAETrainer Initialization
# ============================================================================

class TestSAETrainerInit:
    """Tests for SAETrainer initialization."""

    @pytest.fixture
    def sae(self):
        """Create SAE for testing."""
        return SparseAutoencoder(input_dim=64, hidden_dim=256)

    def test_init_with_config(self, sae, tmp_path):
        """Test initialization with config."""
        config = SAETrainerConfig(learning_rate=5e-4, batch_size=1024)

        trainer = SAETrainer(
            sae=sae,
            config=config,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

        assert trainer.learning_rate == 5e-4
        assert trainer.batch_size == 1024

    def test_init_with_overrides(self, sae, tmp_path):
        """Test that kwargs override config."""
        config = SAETrainerConfig(learning_rate=1e-4)

        trainer = SAETrainer(
            sae=sae,
            config=config,
            learning_rate=5e-5,  # Override
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

        assert trainer.learning_rate == 5e-5

    def test_init_creates_output_dir(self, sae, tmp_path):
        """Test that output directory is created."""
        output_dir = tmp_path / "new_output"

        trainer = SAETrainer(
            sae=sae,
            output_dir=str(output_dir),
            device="cpu",
            use_wandb=False,
        )

        assert output_dir.exists()

    def test_init_moves_sae_to_device(self, sae, tmp_path):
        """Test that SAE is moved to device."""
        trainer = SAETrainer(
            sae=sae,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

        # Check that SAE is on CPU
        assert next(trainer.sae.parameters()).device == torch.device("cpu")


# ============================================================================
# Test Optimizer Setup
# ============================================================================

class TestOptimizerSetup:
    """Tests for optimizer and scheduler setup."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create trainer for testing."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        return SAETrainer(
            sae=sae,
            learning_rate=1e-4,
            warmup_steps=100,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

    def test_setup_optimizer(self, trainer):
        """Test optimizer setup."""
        trainer._setup_optimizer(total_steps=1000)

        assert trainer.optimizer is not None
        assert trainer.scheduler is not None

    def test_optimizer_type(self, trainer):
        """Test optimizer is AdamW."""
        trainer._setup_optimizer(total_steps=1000)

        from torch.optim import AdamW
        assert isinstance(trainer.optimizer, AdamW)

    def test_scheduler_type(self, trainer):
        """Test scheduler is SequentialLR."""
        trainer._setup_optimizer(total_steps=1000)

        from torch.optim.lr_scheduler import SequentialLR
        assert isinstance(trainer.scheduler, SequentialLR)


# ============================================================================
# Test Training Loop
# ============================================================================

class TestTrainingLoop:
    """Tests for training loop."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create trainer for testing."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        return SAETrainer(
            sae=sae,
            learning_rate=1e-4,
            num_epochs=1,
            warmup_steps=10,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

    @pytest.fixture
    def dataloader(self):
        """Create small dataloader for testing."""
        data = torch.randn(100, 64)
        dataset = TensorDataset(data)
        return DataLoader(dataset, batch_size=10, shuffle=True)

    def test_train_runs(self, trainer, dataloader):
        """Test that training runs without errors."""
        state = trainer.train(dataloader)

        assert state.step > 0
        assert state.epoch == 1

    def test_train_updates_state(self, trainer, dataloader):
        """Test that training updates state."""
        initial_step = trainer.state.step

        trainer.train(dataloader)

        assert trainer.state.step > initial_step

    def test_train_collects_metrics(self, trainer, dataloader):
        """Test that metrics are collected."""
        trainer.config.log_interval = 1  # Log every step

        trainer.train(dataloader)

        assert len(trainer.state.metrics_history) > 0

    def test_train_saves_final_model(self, trainer, dataloader, tmp_path):
        """Test that final model is saved."""
        trainer.train(dataloader)

        assert (tmp_path / "final.pt").exists()
        assert (tmp_path / "sae_final.pt").exists()


# ============================================================================
# Test Evaluation
# ============================================================================

class TestEvaluation:
    """Tests for evaluation."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create trainer for testing."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        trainer = SAETrainer(
            sae=sae,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )
        trainer._setup_optimizer(1000)
        return trainer

    @pytest.fixture
    def eval_dataloader(self):
        """Create evaluation dataloader."""
        data = torch.randn(50, 64)
        dataset = TensorDataset(data)
        return DataLoader(dataset, batch_size=10)

    def test_evaluate_returns_metrics(self, trainer, eval_dataloader):
        """Test evaluation returns metrics."""
        metrics = trainer.evaluate(eval_dataloader)

        assert isinstance(metrics, TrainingMetrics)
        assert metrics.loss > 0

    def test_evaluate_sets_eval_mode(self, trainer, eval_dataloader):
        """Test evaluation sets model to eval mode temporarily."""
        trainer.sae.train()  # Ensure training mode

        _ = trainer.evaluate(eval_dataloader)

        # Should be back in training mode
        assert trainer.sae.training


# ============================================================================
# Test Checkpointing
# ============================================================================

class TestCheckpointing:
    """Tests for checkpointing."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create trainer for testing."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        trainer = SAETrainer(
            sae=sae,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )
        trainer._setup_optimizer(1000)
        trainer.state.step = 100
        trainer.state.epoch = 5
        trainer.state.best_loss = 0.3
        return trainer

    def test_save_checkpoint(self, trainer, tmp_path):
        """Test saving checkpoint."""
        trainer.save_checkpoint("test.pt")

        assert (tmp_path / "test.pt").exists()

    def test_checkpoint_contains_required_keys(self, trainer, tmp_path):
        """Test checkpoint contains all required keys."""
        trainer.save_checkpoint("test.pt")

        checkpoint = torch.load(tmp_path / "test.pt")

        assert "sae_state_dict" in checkpoint
        assert "optimizer_state_dict" in checkpoint
        assert "scheduler_state_dict" in checkpoint
        assert "training_state" in checkpoint
        assert "config" in checkpoint

    def test_load_checkpoint(self, trainer, tmp_path):
        """Test loading checkpoint."""
        trainer.save_checkpoint("test.pt")

        # Modify state
        trainer.state.step = 0
        trainer.state.epoch = 0

        trainer.load_checkpoint(str(tmp_path / "test.pt"))

        assert trainer.state.step == 100
        assert trainer.state.epoch == 5
        assert trainer.state.best_loss == 0.3

    def test_load_checkpoint_restores_weights(self, trainer, tmp_path):
        """Test that checkpoint restores model weights."""
        original_weight = trainer.sae.encoder.weight.clone()

        trainer.save_checkpoint("test.pt")

        # Modify weights
        with torch.no_grad():
            trainer.sae.encoder.weight.fill_(0)

        trainer.load_checkpoint(str(tmp_path / "test.pt"))

        assert torch.allclose(trainer.sae.encoder.weight, original_weight)


# ============================================================================
# Test Callbacks
# ============================================================================

class TestCallbacks:
    """Tests for training callbacks."""

    @pytest.fixture
    def trainer(self, tmp_path):
        """Create trainer for testing."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        return SAETrainer(
            sae=sae,
            num_epochs=1,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=False,
        )

    def test_add_callback(self, trainer):
        """Test adding callback."""
        callback = MagicMock()
        trainer.add_callback(callback)

        assert callback in trainer._callbacks

    def test_callback_called_during_training(self, trainer):
        """Test callback is called during training."""
        callback = MagicMock()
        trainer.add_callback(callback)

        data = torch.randn(20, 64)
        dataloader = DataLoader(TensorDataset(data), batch_size=10)

        trainer.train(dataloader)

        assert callback.called


# ============================================================================
# Test Convenience Function
# ============================================================================

class TestTrainSAEOnActivations:
    """Tests for train_sae_on_activations function."""

    def test_returns_sae_and_state(self, tmp_path):
        """Test function returns SAE and state."""
        activations = torch.randn(100, 64)

        sae, state = train_sae_on_activations(
            activations=activations,
            num_epochs=1,
            batch_size=20,
            device="cpu",
            output_dir=str(tmp_path),
            use_wandb=False,
        )

        assert isinstance(sae, SparseAutoencoder)
        assert isinstance(state, TrainingState)

    def test_creates_sae_with_correct_input_dim(self, tmp_path):
        """Test SAE has correct input dimension."""
        activations = torch.randn(100, 128)

        sae, _ = train_sae_on_activations(
            activations=activations,
            num_epochs=1,
            batch_size=20,
            device="cpu",
            output_dir=str(tmp_path),
            use_wandb=False,
        )

        assert sae.input_dim == 128

    def test_respects_sae_config(self, tmp_path):
        """Test SAE config overrides are respected."""
        activations = torch.randn(100, 64)

        sae, _ = train_sae_on_activations(
            activations=activations,
            sae_config={"hidden_dim": 512, "k": 32},
            num_epochs=1,
            batch_size=20,
            device="cpu",
            output_dir=str(tmp_path),
            use_wandb=False,
        )

        assert sae.hidden_dim == 512
        assert sae.k == 32


# ============================================================================
# Test WandB Setup (Mocked)
# ============================================================================

class TestWandBSetup:
    """Tests for WandB setup."""

    def test_wandb_disabled_by_default(self, tmp_path):
        """Test WandB is disabled by default."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)
        trainer = SAETrainer(
            sae=sae,
            output_dir=str(tmp_path),
            device="cpu",
        )

        assert trainer.use_wandb is False

    @patch("genomecircuits.models.sae_trainer.SAETrainer._setup_wandb")
    def test_wandb_setup_called_when_enabled(self, mock_setup, tmp_path):
        """Test WandB setup is called when enabled."""
        sae = SparseAutoencoder(input_dim=64, hidden_dim=256)

        _ = SAETrainer(
            sae=sae,
            output_dir=str(tmp_path),
            device="cpu",
            use_wandb=True,
        )

        mock_setup.assert_called_once()
