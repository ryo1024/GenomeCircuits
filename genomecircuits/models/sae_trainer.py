"""SAE Training Module.

Provides training infrastructure for Sparse Autoencoders with:
- Learning rate scheduling with warmup
- Gradient clipping
- Dead neuron resampling
- WandB logging
- Checkpointing
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from genomecircuits.config import SAETrainerConfig
from genomecircuits.models.sae import SparseAutoencoder, SAEOutput
from genomecircuits.models.multigpu import wrap_model_for_distributed, get_model_from_parallel


@dataclass
class TrainingMetrics:
    """Metrics collected during training."""

    step: int = 0
    epoch: int = 0
    loss: float = 0.0
    reconstruction_loss: float = 0.0
    sparsity_loss: float = 0.0
    l0_sparsity: float = 0.0
    dead_neuron_fraction: float = 0.0
    learning_rate: float = 0.0
    grad_norm: float = 0.0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class TrainingState:
    """Complete training state for checkpointing."""

    step: int = 0
    epoch: int = 0
    best_loss: float = float("inf")
    metrics_history: list[TrainingMetrics] = field(default_factory=list)


class SAETrainer:
    """Trainer for Sparse Autoencoders.

    Handles the full training loop with:
    - Optimizer and scheduler setup
    - Gradient clipping
    - Logging (console and WandB)
    - Checkpointing
    - Dead neuron resampling
    """

    def __init__(
        self,
        sae: SparseAutoencoder,
        config: Optional[SAETrainerConfig] = None,
        learning_rate: Optional[float] = None,
        batch_size: Optional[int] = None,
        num_epochs: Optional[int] = None,
        warmup_steps: Optional[int] = None,
        weight_decay: Optional[float] = None,
        grad_clip: Optional[float] = None,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        output_dir: str = "./outputs",
        device: str = "cuda",
        gradient_accumulation_steps: int = 1,
        use_amp: bool = False,
        device_ids: Optional[list[int]] = None,
        use_ddp: bool = False,
    ):
        """Initialize the trainer.

        Args:
            sae: SparseAutoencoder to train.
            config: SAETrainerConfig object.
            learning_rate: Override config learning rate.
            batch_size: Override config batch size.
            num_epochs: Override config epochs.
            warmup_steps: Override config warmup steps.
            weight_decay: Override config weight decay.
            grad_clip: Override config gradient clipping.
            use_wandb: Whether to use WandB logging.
            wandb_project: WandB project name.
            output_dir: Directory for outputs.
            device: Device for training.
            gradient_accumulation_steps: Number of steps to accumulate gradients (effective batch size = batch_size * grad_accum_steps).
            use_amp: Whether to use automatic mixed precision (FP16) training.
            device_ids: GPU device IDs for multi-GPU training (None = all available).
            use_ddp: Use DistributedDataParallel instead of DataParallel for multi-node training.
        """
        self.sae = sae
        self.config = config or SAETrainerConfig()

        # Override config with explicit args
        self.learning_rate = learning_rate or self.config.learning_rate
        self.batch_size = batch_size or self.config.batch_size
        self.num_epochs = num_epochs or self.config.num_epochs
        self.warmup_steps = warmup_steps or self.config.warmup_steps
        self.weight_decay = weight_decay or self.config.weight_decay
        self.grad_clip = grad_clip or self.config.grad_clip
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project or self.config.wandb_project

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sae.to(self.device)

        # Multi-GPU setup
        self.device_ids = device_ids
        self.use_ddp = use_ddp
        if device_ids and len(device_ids) > 1:
            print(f"Using multi-GPU training with devices: {device_ids}")
            self.sae = wrap_model_for_distributed(self.sae, device_ids=device_ids, use_ddp=use_ddp)

        # Optimization settings
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_amp = use_amp and torch.cuda.is_available()

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Training state
        self.state = TrainingState()
        self.optimizer = None
        self.scheduler = None

        # Callbacks
        self._callbacks: list[Callable] = []

        # WandB setup
        if self.use_wandb:
            self._setup_wandb()

    def _setup_wandb(self):
        """Initialize WandB logging."""
        try:
            import wandb

            wandb.init(
                project=self.wandb_project,
                config={
                    "learning_rate": self.learning_rate,
                    "batch_size": self.batch_size,
                    "num_epochs": self.num_epochs,
                    "warmup_steps": self.warmup_steps,
                    "weight_decay": self.weight_decay,
                    "grad_clip": self.grad_clip,
                    "sae_input_dim": self.sae.input_dim,
                    "sae_hidden_dim": self.sae.hidden_dim,
                    "sae_sparsity_type": self.sae.sparsity_type,
                    "sae_k": self.sae.k,
                },
            )
            self.wandb = wandb
        except ImportError:
            print("WandB not installed, disabling logging")
            self.use_wandb = False
            self.wandb = None

    def _setup_optimizer(self, total_steps: int):
        """Setup optimizer and learning rate scheduler."""
        # AdamW optimizer
        self.optimizer = AdamW(
            self.sae.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
        )

        # Warmup + cosine decay scheduler
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )

        decay_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - self.warmup_steps,
            eta_min=self.learning_rate * 0.01,
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[self.warmup_steps],
        )

    def train(
        self,
        dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        resume_from: Optional[str] = None,
    ) -> TrainingState:
        """Run training loop.

        Args:
            dataloader: Training data loader.
            eval_dataloader: Optional evaluation data loader.
            resume_from: Path to checkpoint to resume from.

        Returns:
            Final training state.
        """
        # Calculate total steps
        steps_per_epoch = len(dataloader)
        total_steps = steps_per_epoch * self.num_epochs

        # Setup optimizer
        self._setup_optimizer(total_steps)

        # Resume from checkpoint if provided
        if resume_from:
            self.load_checkpoint(resume_from)

        # Training loop
        self.sae.train()

        for epoch in range(self.state.epoch, self.num_epochs):
            self.state.epoch = epoch
            epoch_loss = 0.0
            epoch_steps = 0

            pbar = tqdm(
                dataloader,
                desc=f"Epoch {epoch + 1}/{self.num_epochs}",
                leave=True,
            )

            for batch_idx, batch in enumerate(pbar):
                # Move batch to device
                if isinstance(batch, torch.Tensor):
                    batch = batch.to(self.device)
                else:
                    batch = batch[0].to(self.device)

                # Forward pass with mixed precision
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    output: SAEOutput = self.sae(batch, return_loss=True)
                    # Scale loss by accumulation steps
                    loss = output.loss / self.gradient_accumulation_steps

                # Backward pass
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                # Optimizer step every N accumulation steps
                grad_norm = 0.0
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.sae.parameters(),
                        self.grad_clip,
                    )

                    # Optimizer step
                    if self.scaler is not None:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                    self.scheduler.step()
                    self.optimizer.zero_grad()

                    # Normalize decoder if configured
                    if self.sae.normalize_decoder and self.sae.decoder is not None:
                        self.sae._normalize_decoder()

                # Update metrics
                self.state.step += 1
                epoch_loss += output.loss.item()
                epoch_steps += 1

                # Collect metrics
                metrics = TrainingMetrics(
                    step=self.state.step,
                    epoch=epoch,
                    loss=output.loss.item(),
                    reconstruction_loss=output.reconstruction_loss.item(),
                    sparsity_loss=output.sparsity_loss.item() if torch.is_tensor(output.sparsity_loss) else output.sparsity_loss,
                    l0_sparsity=output.l0_sparsity.item(),
                    dead_neuron_fraction=self.sae.get_dead_neurons().float().mean().item(),
                    learning_rate=self.scheduler.get_last_lr()[0],
                    grad_norm=grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                )

                # Update progress bar
                pbar.set_postfix({
                    "loss": f"{metrics.loss:.4f}",
                    "recon": f"{metrics.reconstruction_loss:.4f}",
                    "L0": f"{metrics.l0_sparsity:.1f}",
                    "dead": f"{metrics.dead_neuron_fraction:.2%}",
                })

                # Logging
                if self.state.step % self.config.log_interval == 0:
                    self._log_metrics(metrics)

                # Evaluation
                if eval_dataloader and self.state.step % self.config.eval_interval == 0:
                    eval_metrics = self.evaluate(eval_dataloader)
                    self._log_metrics(eval_metrics, prefix="eval/")

                    # Save best model
                    if eval_metrics.loss < self.state.best_loss:
                        self.state.best_loss = eval_metrics.loss
                        self.save_checkpoint("best.pt")

                # Checkpointing
                if self.state.step % self.config.save_interval == 0:
                    self.save_checkpoint(f"step_{self.state.step}.pt")

                # Dead neuron resampling
                if self.state.step % 10000 == 0:
                    self.sae.reset_dead_neurons(threshold=0.01)

                # Callbacks
                for callback in self._callbacks:
                    callback(self, metrics)

            # End of epoch logging
            avg_loss = epoch_loss / epoch_steps
            print(f"Epoch {epoch + 1} complete. Average loss: {avg_loss:.4f}")

        # Save final model
        self.save_checkpoint("final.pt")
        self.sae.save(self.output_dir / "sae_final.pt")

        if self.use_wandb:
            self.wandb.finish()

        return self.state

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> TrainingMetrics:
        """Evaluate SAE on a dataset.

        Args:
            dataloader: Evaluation data loader.

        Returns:
            Aggregated evaluation metrics.
        """
        self.sae.eval()

        total_loss = 0.0
        total_recon_loss = 0.0
        total_sparsity_loss = 0.0
        total_l0 = 0.0
        num_batches = 0

        for batch in dataloader:
            if isinstance(batch, torch.Tensor):
                batch = batch.to(self.device)
            else:
                batch = batch[0].to(self.device)

            output = self.sae(batch, return_loss=True)

            total_loss += output.loss.item()
            total_recon_loss += output.reconstruction_loss.item()
            total_sparsity_loss += output.sparsity_loss.item() if torch.is_tensor(output.sparsity_loss) else output.sparsity_loss
            total_l0 += output.l0_sparsity.item()
            num_batches += 1

        self.sae.train()

        return TrainingMetrics(
            step=self.state.step,
            epoch=self.state.epoch,
            loss=total_loss / num_batches,
            reconstruction_loss=total_recon_loss / num_batches,
            sparsity_loss=total_sparsity_loss / num_batches,
            l0_sparsity=total_l0 / num_batches,
            dead_neuron_fraction=self.sae.get_dead_neurons().float().mean().item(),
        )

    def _log_metrics(self, metrics: TrainingMetrics, prefix: str = "train/"):
        """Log metrics to console and WandB."""
        if self.use_wandb:
            log_dict = {f"{prefix}{k}": v for k, v in metrics.to_dict().items()}
            self.wandb.log(log_dict, step=metrics.step)

        self.state.metrics_history.append(metrics)

    def save_checkpoint(self, filename: str):
        """Save training checkpoint.

        Args:
            filename: Checkpoint filename.
        """
        # Extract underlying model if wrapped for multi-GPU
        model_to_save = get_model_from_parallel(self.sae)

        checkpoint = {
            "sae_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "training_state": {
                "step": self.state.step,
                "epoch": self.state.epoch,
                "best_loss": self.state.best_loss,
            },
            "config": {
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "num_epochs": self.num_epochs,
                "warmup_steps": self.warmup_steps,
                "weight_decay": self.weight_decay,
                "grad_clip": self.grad_clip,
            },
        }

        path = self.output_dir / filename
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load training checkpoint.

        Args:
            path: Path to checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device)

        # Extract underlying model if wrapped for multi-GPU
        model_to_load = get_model_from_parallel(self.sae)
        model_to_load.load_state_dict(checkpoint["sae_state_dict"])

        if self.optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if "training_state" in checkpoint:
            self.state.step = checkpoint["training_state"]["step"]
            self.state.epoch = checkpoint["training_state"]["epoch"]
            self.state.best_loss = checkpoint["training_state"]["best_loss"]

    def add_callback(self, callback: Callable):
        """Add a training callback.

        Args:
            callback: Function called after each step with (trainer, metrics).
        """
        self._callbacks.append(callback)


def train_sae_on_activations(
    activations: torch.Tensor,
    sae_config: Optional[dict] = None,
    trainer_config: Optional[dict] = None,
    batch_size: int = 2048,
    num_epochs: int = 10,
    device: str = "cuda",
    output_dir: str = "./outputs",
    use_wandb: bool = False,
) -> tuple[SparseAutoencoder, TrainingState]:
    """Convenience function to train SAE on pre-computed activations.

    Args:
        activations: Activation tensor of shape (num_samples, hidden_dim).
        sae_config: Optional SAE configuration overrides.
        trainer_config: Optional trainer configuration overrides.
        batch_size: Training batch size.
        num_epochs: Number of training epochs.
        device: Training device.
        output_dir: Output directory.
        use_wandb: Whether to use WandB.

    Returns:
        Tuple of (trained SAE, training state).
    """
    from torch.utils.data import TensorDataset, DataLoader

    # Create SAE
    input_dim = activations.shape[-1]
    sae_kwargs = {"input_dim": input_dim}
    if sae_config:
        sae_kwargs.update(sae_config)

    sae = SparseAutoencoder(**sae_kwargs)

    # Create data loader
    dataset = TensorDataset(activations)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # Create trainer
    trainer_kwargs = {
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "use_wandb": use_wandb,
        "output_dir": output_dir,
        "device": device,
    }
    if trainer_config:
        trainer_kwargs.update(trainer_config)

    trainer = SAETrainer(sae, **trainer_kwargs)

    # Train
    state = trainer.train(dataloader)

    return sae, state
