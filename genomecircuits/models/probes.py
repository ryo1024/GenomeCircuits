"""Probe Models for Multi-Modal Alignment.

Linear and MLP probes for predicting biological signals
from SAE feature activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from genomecircuits.config import AlignmentConfig


@dataclass
class ProbeMetrics:
    """Metrics for probe evaluation."""

    accuracy: float = 0.0
    auroc: float = 0.0
    auprc: float = 0.0
    mse: float = 0.0
    r2: float = 0.0
    loss: float = 0.0


class LinearProbe(nn.Module):
    """Simple linear probe for classification/regression.

    Maps feature activations directly to output.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        task: Literal["classification", "regression"] = "classification",
        dropout: float = 0.0,
    ):
        """Initialize linear probe.

        Args:
            input_dim: Input feature dimension.
            output_dim: Output dimension (1 for binary, >1 for multi-class).
            task: Task type (classification or regression).
            dropout: Dropout probability.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task = task

        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features (batch, input_dim) or (batch, seq, input_dim).

        Returns:
            Output predictions.
        """
        # Pool if sequence dimension present
        if x.dim() == 3:
            x = x.mean(dim=1)  # Mean pooling over sequence

        x = self.dropout(x)
        return self.linear(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions (with activation for classification)."""
        logits = self.forward(x)

        if self.task == "classification":
            if self.output_dim == 1:
                return torch.sigmoid(logits)
            else:
                return F.softmax(logits, dim=-1)
        else:
            return logits


class MLPProbe(nn.Module):
    """Multi-layer perceptron probe.

    More expressive than linear probe, can capture non-linear relationships.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dim: int = 256,
        num_layers: int = 2,
        task: Literal["classification", "regression"] = "classification",
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        """Initialize MLP probe.

        Args:
            input_dim: Input feature dimension.
            output_dim: Output dimension.
            hidden_dim: Hidden layer dimension.
            num_layers: Number of hidden layers.
            task: Task type.
            dropout: Dropout probability.
            activation: Activation function.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task = task

        activation_fn = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }.get(activation, nn.ReLU)

        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(activation_fn())
        layers.append(nn.Dropout(dropout))

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation_fn())
            layers.append(nn.Dropout(dropout))

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if x.dim() == 3:
            x = x.mean(dim=1)

        return self.mlp(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions."""
        logits = self.forward(x)

        if self.task == "classification":
            if self.output_dim == 1:
                return torch.sigmoid(logits)
            else:
                return F.softmax(logits, dim=-1)
        else:
            return logits


class AttentionProbe(nn.Module):
    """Attention-based probe for sequence-level predictions.

    Uses attention to weight different positions differently.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dim: int = 256,
        num_heads: int = 4,
        task: Literal["classification", "regression"] = "classification",
        dropout: float = 0.1,
    ):
        """Initialize attention probe.

        Args:
            input_dim: Input feature dimension.
            output_dim: Output dimension.
            hidden_dim: Hidden dimension.
            num_heads: Number of attention heads.
            task: Task type.
            dropout: Dropout probability.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.task = task

        # Project input
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Global pooling attention
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.pool_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Output
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input (batch, seq, input_dim).

        Returns:
            Output predictions.
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # Project
        x = self.input_proj(x)

        # Self-attention
        x, _ = self.attention(x, x, x)

        # Global pooling via attention
        batch_size = x.shape[0]
        query = self.pool_query.expand(batch_size, -1, -1)
        pooled, _ = self.pool_attention(query, x, x)

        return self.output(pooled.squeeze(1))

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get predictions."""
        logits = self.forward(x)

        if self.task == "classification":
            if self.output_dim == 1:
                return torch.sigmoid(logits)
            else:
                return F.softmax(logits, dim=-1)
        else:
            return logits


class ProbeTrainer:
    """Trainer for probe models."""

    def __init__(
        self,
        probe: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = "cuda",
    ):
        """Initialize trainer.

        Args:
            probe: Probe model to train.
            learning_rate: Learning rate.
            weight_decay: Weight decay.
            device: Training device.
        """
        self.probe = probe
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.probe.to(self.device)

        self.optimizer = torch.optim.AdamW(
            probe.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.task = probe.task
        self.output_dim = probe.output_dim

    def train_epoch(
        self,
        dataloader: DataLoader,
        class_weights: Optional[torch.Tensor] = None,
    ) -> float:
        """Train for one epoch.

        Args:
            dataloader: Training data loader.
            class_weights: Optional class weights for imbalanced data.

        Returns:
            Average training loss.
        """
        self.probe.train()
        total_loss = 0.0

        for batch in dataloader:
            features = batch["features"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()

            logits = self.probe(features)

            if self.task == "classification":
                if self.output_dim == 1:
                    loss = F.binary_cross_entropy_with_logits(
                        logits.squeeze(), labels.float(),
                        pos_weight=class_weights,
                    )
                else:
                    loss = F.cross_entropy(logits, labels.long(), weight=class_weights)
            else:
                loss = F.mse_loss(logits.squeeze(), labels.float())

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> ProbeMetrics:
        """Evaluate probe on a dataset.

        Args:
            dataloader: Evaluation data loader.

        Returns:
            ProbeMetrics with evaluation results.
        """
        self.probe.eval()

        all_preds = []
        all_labels = []
        total_loss = 0.0

        for batch in dataloader:
            features = batch["features"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.probe(features)
            preds = self.probe.predict(features)

            if self.task == "classification":
                if self.output_dim == 1:
                    loss = F.binary_cross_entropy_with_logits(
                        logits.squeeze(), labels.float()
                    )
                else:
                    loss = F.cross_entropy(logits, labels.long())
            else:
                loss = F.mse_loss(logits.squeeze(), labels.float())

            total_loss += loss.item()
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

        preds = torch.cat(all_preds, dim=0)
        labels = torch.cat(all_labels, dim=0)

        metrics = ProbeMetrics(loss=total_loss / len(dataloader))

        if self.task == "classification":
            metrics.accuracy = self._compute_accuracy(preds, labels)
            metrics.auroc = self._compute_auroc(preds, labels)
            metrics.auprc = self._compute_auprc(preds, labels)
        else:
            metrics.mse = F.mse_loss(preds.squeeze(), labels.float()).item()
            metrics.r2 = self._compute_r2(preds.squeeze(), labels.float())

        return metrics

    def _compute_accuracy(self, preds: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute accuracy."""
        if preds.dim() == 1 or preds.shape[-1] == 1:
            binary_preds = (preds.squeeze() > 0.5).float()
        else:
            binary_preds = preds.argmax(dim=-1).float()

        return (binary_preds == labels.float()).float().mean().item()

    def _compute_auroc(self, preds: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute AUROC."""
        try:
            from sklearn.metrics import roc_auc_score

            if preds.dim() > 1 and preds.shape[-1] > 1:
                preds = preds[:, 1]  # Binary case

            return roc_auc_score(labels.numpy(), preds.squeeze().numpy())
        except Exception:
            return 0.5

    def _compute_auprc(self, preds: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute AUPRC."""
        try:
            from sklearn.metrics import average_precision_score

            if preds.dim() > 1 and preds.shape[-1] > 1:
                preds = preds[:, 1]

            return average_precision_score(labels.numpy(), preds.squeeze().numpy())
        except Exception:
            return 0.0

    def _compute_r2(self, preds: torch.Tensor, labels: torch.Tensor) -> float:
        """Compute R-squared."""
        ss_res = ((labels - preds) ** 2).sum()
        ss_tot = ((labels - labels.mean()) ** 2).sum()
        return (1 - ss_res / (ss_tot + 1e-8)).item()

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 10,
        early_stopping: int = 3,
        class_weights: Optional[torch.Tensor] = None,
    ) -> ProbeMetrics:
        """Full training loop.

        Args:
            train_loader: Training data loader.
            val_loader: Optional validation data loader.
            num_epochs: Number of epochs.
            early_stopping: Patience for early stopping.
            class_weights: Optional class weights.

        Returns:
            Best validation metrics.
        """
        best_metric = float("-inf") if self.task == "classification" else float("inf")
        patience = 0
        best_metrics = ProbeMetrics()

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader, class_weights)

            if val_loader:
                val_metrics = self.evaluate(val_loader)

                # Track best model
                if self.task == "classification":
                    current = val_metrics.auroc
                    if current > best_metric:
                        best_metric = current
                        best_metrics = val_metrics
                        patience = 0
                    else:
                        patience += 1
                else:
                    current = val_metrics.mse
                    if current < best_metric:
                        best_metric = current
                        best_metrics = val_metrics
                        patience = 0
                    else:
                        patience += 1

                print(
                    f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, "
                    f"val_loss={val_metrics.loss:.4f}, "
                    f"val_auroc={val_metrics.auroc:.4f}"
                )

                if patience >= early_stopping:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break
            else:
                print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f}")

        return best_metrics


def train_probe_on_features(
    features: torch.Tensor,
    labels: torch.Tensor,
    probe_type: str = "linear",
    task: str = "classification",
    hidden_dim: int = 256,
    num_layers: int = 2,
    num_epochs: int = 20,
    batch_size: int = 256,
    device: str = "cuda",
) -> tuple[nn.Module, ProbeMetrics]:
    """Train a probe on pre-computed features.

    Args:
        features: Feature tensor (n_samples, feature_dim).
        labels: Label tensor (n_samples,).
        probe_type: Type of probe (linear, mlp, attention).
        task: Task type (classification, regression).
        hidden_dim: Hidden dimension for MLP/attention.
        num_layers: Number of layers for MLP.
        num_epochs: Number of training epochs.
        batch_size: Batch size.
        device: Training device.

    Returns:
        Tuple of (trained probe, metrics).
    """
    from torch.utils.data import TensorDataset, DataLoader, random_split

    input_dim = features.shape[-1]
    output_dim = 1 if task == "classification" else 1

    # Create probe
    if probe_type == "linear":
        probe = LinearProbe(input_dim, output_dim, task)
    elif probe_type == "mlp":
        probe = MLPProbe(input_dim, output_dim, hidden_dim, num_layers, task)
    elif probe_type == "attention":
        probe = AttentionProbe(input_dim, output_dim, hidden_dim, task=task)
    else:
        raise ValueError(f"Unknown probe type: {probe_type}")

    # Create dataset
    dataset = TensorDataset(features, labels)

    # Split data
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    def collate(batch):
        features, labels = zip(*batch)
        return {
            "features": torch.stack(features),
            "labels": torch.stack(labels),
        }

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate)

    # Train
    trainer = ProbeTrainer(probe, device=device)
    metrics = trainer.train(train_loader, val_loader, num_epochs)

    return probe, metrics
