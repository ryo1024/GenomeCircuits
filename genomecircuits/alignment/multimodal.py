"""Multi-Modal Alignment Module.

Aligns SAE features with biological signals:
- ATAC-seq chromatin accessibility
- ChIP-seq transcription factor binding
- Gene expression data
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.probes import (
    LinearProbe,
    MLPProbe,
    ProbeTrainer,
    ProbeMetrics,
)


@dataclass
class FeatureAlignment:
    """Alignment result for a single feature."""

    feature_idx: int
    modality: str  # atac, chip, expression
    correlation: float
    probe_auroc: float
    probe_auprc: float
    importance_rank: int
    top_signal_regions: list[int] = field(default_factory=list)


@dataclass
class AlignmentResult:
    """Complete alignment result for all features."""

    modality: str
    num_features: int
    mean_correlation: float
    max_correlation: float
    probe_metrics: ProbeMetrics
    feature_alignments: list[FeatureAlignment] = field(default_factory=list)
    top_features: list[int] = field(default_factory=list)


class MultiModalAligner:
    """Align SAE features with multi-modal biological data.

    Trains probes to predict biological signals from features and
    measures feature-modality correlations.
    """

    def __init__(
        self,
        sae: SparseAutoencoder,
        device: str = "cuda",
    ):
        """Initialize aligner.

        Args:
            sae: Trained SparseAutoencoder.
            device: Computation device.
        """
        self.sae = sae
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sae.to(self.device)
        self.sae.eval()

        # Probes for each modality
        self.probes: dict[str, nn.Module] = {}

        # Alignment results
        self.alignments: dict[str, AlignmentResult] = {}

    @torch.no_grad()
    def compute_feature_activations(
        self,
        activations: torch.Tensor,
        pooling: str = "max",
    ) -> torch.Tensor:
        """Get SAE feature activations from model activations.

        Args:
            activations: Model activations (batch, seq, hidden) or (batch, hidden).
            pooling: Pooling method for sequence dimension.

        Returns:
            Feature activations (batch, n_features).
        """
        activations = activations.to(self.device)
        features = self.sae.get_feature_activations(activations)

        if features.dim() == 3:
            if pooling == "max":
                features = features.max(dim=1).values
            elif pooling == "mean":
                features = features.mean(dim=1)
            elif pooling == "sum":
                features = features.sum(dim=1)

        return features

    @torch.no_grad()
    def compute_correlations(
        self,
        features: torch.Tensor,
        signals: torch.Tensor,
    ) -> torch.Tensor:
        """Compute correlation between features and signals.

        Args:
            features: Feature activations (n_samples, n_features).
            signals: Signal values (n_samples,) or (n_samples, n_signals).

        Returns:
            Correlations (n_features,) or (n_features, n_signals).
        """
        # Ensure 2D
        if signals.dim() == 1:
            signals = signals.unsqueeze(1)

        # Standardize
        features_std = (features - features.mean(0)) / (features.std(0) + 1e-8)
        signals_std = (signals - signals.mean(0)) / (signals.std(0) + 1e-8)

        # Correlation
        n_samples = features.shape[0]
        corr = (features_std.T @ signals_std) / n_samples

        return corr.squeeze()

    def align_with_atac(
        self,
        activations: torch.Tensor,
        atac_signal: torch.Tensor,
        train_probe: bool = True,
        probe_type: str = "mlp",
        probe_epochs: int = 20,
    ) -> AlignmentResult:
        """Align features with ATAC-seq accessibility.

        Args:
            activations: Model activations.
            atac_signal: ATAC-seq signal (binary or continuous).
            train_probe: Whether to train a probe.
            probe_type: Type of probe to train.
            probe_epochs: Number of training epochs.

        Returns:
            AlignmentResult for ATAC-seq.
        """
        return self._align_with_modality(
            activations=activations,
            signals=atac_signal,
            modality="atac",
            task="classification" if atac_signal.unique().numel() <= 2 else "regression",
            train_probe=train_probe,
            probe_type=probe_type,
            probe_epochs=probe_epochs,
        )

    def align_with_chip(
        self,
        activations: torch.Tensor,
        chip_labels: torch.Tensor,
        tf_name: str = "TF",
        train_probe: bool = True,
        probe_type: str = "mlp",
        probe_epochs: int = 20,
    ) -> AlignmentResult:
        """Align features with ChIP-seq binding.

        Args:
            activations: Model activations.
            chip_labels: ChIP-seq binding labels (binary).
            tf_name: Name of transcription factor.
            train_probe: Whether to train a probe.
            probe_type: Type of probe.
            probe_epochs: Training epochs.

        Returns:
            AlignmentResult for ChIP-seq.
        """
        return self._align_with_modality(
            activations=activations,
            signals=chip_labels,
            modality=f"chip_{tf_name}",
            task="classification",
            train_probe=train_probe,
            probe_type=probe_type,
            probe_epochs=probe_epochs,
        )

    def align_with_expression(
        self,
        activations: torch.Tensor,
        expression: torch.Tensor,
        train_probe: bool = True,
        probe_type: str = "mlp",
        probe_epochs: int = 20,
    ) -> AlignmentResult:
        """Align features with gene expression.

        Args:
            activations: Model activations.
            expression: Expression values (continuous).
            train_probe: Whether to train a probe.
            probe_type: Type of probe.
            probe_epochs: Training epochs.

        Returns:
            AlignmentResult for expression.
        """
        return self._align_with_modality(
            activations=activations,
            signals=expression,
            modality="expression",
            task="regression",
            train_probe=train_probe,
            probe_type=probe_type,
            probe_epochs=probe_epochs,
        )

    def _align_with_modality(
        self,
        activations: torch.Tensor,
        signals: torch.Tensor,
        modality: str,
        task: str,
        train_probe: bool,
        probe_type: str,
        probe_epochs: int,
    ) -> AlignmentResult:
        """Internal method for modality alignment.

        Args:
            activations: Model activations.
            signals: Target signals.
            modality: Modality name.
            task: Task type.
            train_probe: Whether to train probe.
            probe_type: Probe type.
            probe_epochs: Training epochs.

        Returns:
            AlignmentResult.
        """
        # Get feature activations
        features = self.compute_feature_activations(activations)
        signals = signals.to(self.device)

        # Compute correlations
        correlations = self.compute_correlations(features.cpu(), signals.cpu())

        # Find top correlated features
        abs_corr = correlations.abs()
        top_indices = abs_corr.argsort(descending=True)[:100].tolist()

        # Train probe
        probe_metrics = ProbeMetrics()

        if train_probe:
            # Create probe
            if probe_type == "linear":
                probe = LinearProbe(
                    features.shape[-1],
                    output_dim=1,
                    task=task,
                )
            else:
                probe = MLPProbe(
                    features.shape[-1],
                    output_dim=1,
                    hidden_dim=256,
                    num_layers=2,
                    task=task,
                )

            # Prepare data
            dataset = TensorDataset(features.cpu(), signals.cpu())
            train_size = int(0.8 * len(dataset))
            val_size = len(dataset) - train_size

            train_data, val_data = torch.utils.data.random_split(
                dataset, [train_size, val_size]
            )

            def collate(batch):
                feats, labels = zip(*batch)
                return {
                    "features": torch.stack(feats),
                    "labels": torch.stack(labels),
                }

            train_loader = DataLoader(
                train_data, batch_size=256, shuffle=True, collate_fn=collate
            )
            val_loader = DataLoader(
                val_data, batch_size=256, collate_fn=collate
            )

            # Train
            trainer = ProbeTrainer(probe, device=str(self.device))
            probe_metrics = trainer.train(
                train_loader, val_loader, num_epochs=probe_epochs
            )

            self.probes[modality] = probe

        # Create feature alignments
        feature_alignments = []
        for rank, feat_idx in enumerate(top_indices[:50]):
            alignment = FeatureAlignment(
                feature_idx=feat_idx,
                modality=modality,
                correlation=correlations[feat_idx].item(),
                probe_auroc=probe_metrics.auroc,
                probe_auprc=probe_metrics.auprc,
                importance_rank=rank,
            )
            feature_alignments.append(alignment)

        result = AlignmentResult(
            modality=modality,
            num_features=features.shape[-1],
            mean_correlation=correlations.mean().item(),
            max_correlation=correlations.abs().max().item(),
            probe_metrics=probe_metrics,
            feature_alignments=feature_alignments,
            top_features=top_indices[:20],
        )

        self.alignments[modality] = result
        return result

    def get_feature_importance(
        self,
        modality: str,
    ) -> list[tuple[int, float]]:
        """Get feature importance for a modality.

        Args:
            modality: Modality name.

        Returns:
            List of (feature_idx, importance) tuples.
        """
        if modality not in self.probes:
            if modality in self.alignments:
                # Return correlation-based importance
                result = self.alignments[modality]
                return [
                    (a.feature_idx, abs(a.correlation))
                    for a in result.feature_alignments
                ]
            return []

        probe = self.probes[modality]

        # Get weights from linear layer
        if isinstance(probe, LinearProbe):
            weights = probe.linear.weight.data.abs().squeeze()
        elif isinstance(probe, MLPProbe):
            # Use first layer weights
            weights = probe.mlp[0].weight.data.abs().mean(dim=0)
        else:
            return []

        # Sort by importance
        top_vals, top_idx = weights.sort(descending=True)

        return list(zip(top_idx.tolist(), top_vals.tolist()))

    def predict_modality(
        self,
        activations: torch.Tensor,
        modality: str,
    ) -> torch.Tensor:
        """Predict modality signal from activations.

        Args:
            activations: Model activations.
            modality: Target modality.

        Returns:
            Predicted signal.
        """
        if modality not in self.probes:
            raise ValueError(f"No probe trained for {modality}")

        features = self.compute_feature_activations(activations)
        probe = self.probes[modality]

        with torch.no_grad():
            predictions = probe.predict(features)

        return predictions


def align_features_multimodal(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    atac_signal: Optional[torch.Tensor] = None,
    chip_labels: Optional[torch.Tensor] = None,
    expression: Optional[torch.Tensor] = None,
    device: str = "cuda",
) -> dict[str, AlignmentResult]:
    """Convenience function for multi-modal alignment.

    Args:
        sae: Trained SparseAutoencoder.
        activations: Model activations.
        atac_signal: Optional ATAC-seq signal.
        chip_labels: Optional ChIP-seq labels.
        expression: Optional expression values.
        device: Computation device.

    Returns:
        Dictionary of alignment results per modality.
    """
    aligner = MultiModalAligner(sae, device)
    results = {}

    if atac_signal is not None:
        print("Aligning with ATAC-seq...")
        results["atac"] = aligner.align_with_atac(activations, atac_signal)

    if chip_labels is not None:
        print("Aligning with ChIP-seq...")
        results["chip"] = aligner.align_with_chip(activations, chip_labels)

    if expression is not None:
        print("Aligning with expression...")
        results["expression"] = aligner.align_with_expression(activations, expression)

    return results
