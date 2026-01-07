"""Feature Statistics and Analysis for SAE Features.

Provides tools for analyzing SAE feature activations:
- Activation statistics (mean, max, frequency)
- Top-activating sequences
- Feature co-occurrence
- K-mer analysis
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from genomecircuits.models.sae import SparseAutoencoder


@dataclass
class FeatureStats:
    """Statistics for a single SAE feature."""

    feature_idx: int
    activation_frequency: float  # Fraction of tokens where feature is active
    mean_activation: float  # Mean activation when active
    max_activation: float  # Maximum activation seen
    std_activation: float  # Standard deviation of activations
    top_sequences: list[str] = field(default_factory=list)
    top_activations: list[float] = field(default_factory=list)
    top_positions: list[int] = field(default_factory=list)
    kmer_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "feature_idx": self.feature_idx,
            "activation_frequency": self.activation_frequency,
            "mean_activation": self.mean_activation,
            "max_activation": self.max_activation,
            "std_activation": self.std_activation,
            "top_sequences": self.top_sequences,
            "top_activations": self.top_activations,
            "top_positions": self.top_positions,
            "kmer_counts": self.kmer_counts,
        }


@dataclass
class GlobalStats:
    """Global statistics across all features."""

    total_features: int
    dead_features: int
    dead_feature_fraction: float
    mean_l0_sparsity: float
    mean_activation_frequency: float
    feature_correlation_mean: float
    feature_correlation_max: float


class FeatureAnalyzer:
    """Analyzer for SAE feature statistics.

    Collects and computes statistics about SAE feature activations
    across a dataset of sequences.
    """

    def __init__(
        self,
        sae: SparseAutoencoder,
        device: str = "cuda",
    ):
        """Initialize the analyzer.

        Args:
            sae: Trained SparseAutoencoder.
            device: Device for computation.
        """
        self.sae = sae
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sae.to(self.device)
        self.sae.eval()

        self.num_features = sae.hidden_dim

        # Running statistics
        self._activation_sum = torch.zeros(self.num_features, device=self.device)
        self._activation_sq_sum = torch.zeros(self.num_features, device=self.device)
        self._activation_count = torch.zeros(self.num_features, device=self.device)
        self._activation_max = torch.full(
            (self.num_features,), float("-inf"), device=self.device
        )
        self._total_tokens = 0

        # Top activating examples per feature
        self._top_k = 100
        self._top_activations = {i: [] for i in range(self.num_features)}
        self._top_sequences = {i: [] for i in range(self.num_features)}
        self._top_positions = {i: [] for i in range(self.num_features)}

        # K-mer counts
        self._kmer_size = 6
        self._kmer_counts = {i: Counter() for i in range(self.num_features)}

    @torch.no_grad()
    def process_batch(
        self,
        activations: torch.Tensor,
        sequences: Optional[Sequence[str]] = None,
        positions: Optional[torch.Tensor] = None,
    ):
        """Process a batch of activations.

        Args:
            activations: Model activations (batch, seq_len, hidden_dim) or (batch, hidden_dim).
            sequences: Original DNA sequences (optional, for top examples).
            positions: Token positions in original sequences (optional).
        """
        activations = activations.to(self.device)

        # Get SAE feature activations
        if activations.dim() == 3:
            batch_size, seq_len, _ = activations.shape
            activations_flat = activations.view(-1, activations.shape[-1])
        else:
            activations_flat = activations
            batch_size = activations.shape[0]
            seq_len = 1

        # Get sparse feature activations
        features = self.sae.get_feature_activations(activations_flat)

        # Update running statistics
        active_mask = features > 0
        self._activation_sum += features.sum(dim=0)
        self._activation_sq_sum += (features**2).sum(dim=0)
        self._activation_count += active_mask.float().sum(dim=0)
        self._activation_max = torch.maximum(self._activation_max, features.max(dim=0).values)
        self._total_tokens += features.shape[0]

        # Track top activating examples
        if sequences is not None:
            self._update_top_examples(features, sequences, seq_len)

    def _update_top_examples(
        self,
        features: torch.Tensor,
        sequences: Sequence[str],
        seq_len: int,
    ):
        """Update top activating examples for each feature."""
        # Get top activations per feature
        for feat_idx in range(min(self.num_features, 1000)):  # Limit for memory
            feat_acts = features[:, feat_idx]

            # Find top activations
            top_vals, top_idxs = torch.topk(
                feat_acts,
                min(10, len(feat_acts)),
                largest=True,
            )

            for val, idx in zip(top_vals.cpu().tolist(), top_idxs.cpu().tolist()):
                if val <= 0:
                    continue

                # Get sequence and position
                seq_idx = idx // seq_len
                pos_idx = idx % seq_len

                if seq_idx < len(sequences):
                    seq = sequences[seq_idx]

                    # Extract context around position
                    context_start = max(0, pos_idx * 6 - 30)  # Approximate token to bp
                    context_end = min(len(seq), pos_idx * 6 + 30)
                    context = seq[context_start:context_end]

                    # Add to top examples
                    self._top_activations[feat_idx].append(val)
                    self._top_sequences[feat_idx].append(context)
                    self._top_positions[feat_idx].append(pos_idx)

                    # Extract k-mers
                    for k in range(len(context) - self._kmer_size + 1):
                        kmer = context[k : k + self._kmer_size]
                        if len(kmer) == self._kmer_size:
                            self._kmer_counts[feat_idx][kmer] += 1

            # Keep only top-k
            if len(self._top_activations[feat_idx]) > self._top_k:
                sorted_idx = sorted(
                    range(len(self._top_activations[feat_idx])),
                    key=lambda i: self._top_activations[feat_idx][i],
                    reverse=True,
                )[: self._top_k]

                self._top_activations[feat_idx] = [
                    self._top_activations[feat_idx][i] for i in sorted_idx
                ]
                self._top_sequences[feat_idx] = [
                    self._top_sequences[feat_idx][i] for i in sorted_idx
                ]
                self._top_positions[feat_idx] = [
                    self._top_positions[feat_idx][i] for i in sorted_idx
                ]

    def get_feature_stats(self, feature_idx: int) -> FeatureStats:
        """Get statistics for a single feature.

        Args:
            feature_idx: Feature index.

        Returns:
            FeatureStats for the feature.
        """
        count = self._activation_count[feature_idx].item()

        if count > 0:
            mean_act = (self._activation_sum[feature_idx] / count).item()
            var = (self._activation_sq_sum[feature_idx] / count) - mean_act**2
            std_act = var.sqrt().item() if var > 0 else 0.0
        else:
            mean_act = 0.0
            std_act = 0.0

        return FeatureStats(
            feature_idx=feature_idx,
            activation_frequency=count / max(self._total_tokens, 1),
            mean_activation=mean_act,
            max_activation=self._activation_max[feature_idx].item(),
            std_activation=std_act,
            top_sequences=self._top_sequences.get(feature_idx, [])[:20],
            top_activations=self._top_activations.get(feature_idx, [])[:20],
            top_positions=self._top_positions.get(feature_idx, [])[:20],
            kmer_counts=dict(self._kmer_counts.get(feature_idx, Counter()).most_common(50)),
        )

    def get_all_feature_stats(self) -> list[FeatureStats]:
        """Get statistics for all features.

        Returns:
            List of FeatureStats for each feature.
        """
        return [self.get_feature_stats(i) for i in range(self.num_features)]

    def get_global_stats(self) -> GlobalStats:
        """Get global statistics across all features.

        Returns:
            GlobalStats object.
        """
        frequencies = self._activation_count / max(self._total_tokens, 1)
        dead_mask = frequencies < 0.001  # Less than 0.1% activation

        return GlobalStats(
            total_features=self.num_features,
            dead_features=dead_mask.sum().item(),
            dead_feature_fraction=dead_mask.float().mean().item(),
            mean_l0_sparsity=(frequencies > 0).float().sum().item(),
            mean_activation_frequency=frequencies.mean().item(),
            feature_correlation_mean=0.0,  # Computed separately if needed
            feature_correlation_max=0.0,
        )

    def get_top_features_for_sequence(
        self,
        activations: torch.Tensor,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """Get top activated features for a sequence.

        Args:
            activations: Activations for a single sequence.
            top_k: Number of top features to return.

        Returns:
            List of (feature_idx, max_activation) tuples.
        """
        activations = activations.to(self.device)

        with torch.no_grad():
            features = self.sae.get_feature_activations(activations)

            # Max activation per feature across sequence
            if features.dim() > 1:
                max_acts = features.max(dim=0).values
            else:
                max_acts = features

            top_vals, top_idxs = torch.topk(max_acts, top_k)

        return list(zip(top_idxs.cpu().tolist(), top_vals.cpu().tolist()))

    @torch.no_grad()
    def compute_feature_correlations(
        self,
        activations: torch.Tensor,
        sample_size: int = 10000,
    ) -> torch.Tensor:
        """Compute pairwise feature correlations.

        Args:
            activations: Sample activations.
            sample_size: Number of samples to use.

        Returns:
            Correlation matrix of shape (num_features, num_features).
        """
        activations = activations.to(self.device)

        # Sample if needed
        if activations.shape[0] > sample_size:
            idx = torch.randperm(activations.shape[0])[:sample_size]
            activations = activations[idx]

        # Get features
        features = self.sae.get_feature_activations(activations)

        # Compute correlation
        features_centered = features - features.mean(dim=0, keepdim=True)
        features_norm = features_centered / (features_centered.std(dim=0, keepdim=True) + 1e-8)
        correlation = (features_norm.T @ features_norm) / features.shape[0]

        return correlation.cpu()

    def find_similar_features(
        self,
        feature_idx: int,
        correlation_matrix: Optional[torch.Tensor] = None,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """Find features similar to a given feature.

        Args:
            feature_idx: Query feature index.
            correlation_matrix: Pre-computed correlation matrix.
            top_k: Number of similar features to return.

        Returns:
            List of (feature_idx, correlation) tuples.
        """
        if correlation_matrix is None:
            raise ValueError("Must provide correlation_matrix")

        correlations = correlation_matrix[feature_idx]

        # Exclude self
        correlations[feature_idx] = -float("inf")

        top_vals, top_idxs = torch.topk(correlations, top_k)

        return list(zip(top_idxs.tolist(), top_vals.tolist()))


def analyze_features(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    sequences: Optional[Sequence[str]] = None,
    batch_size: int = 512,
    device: str = "cuda",
    show_progress: bool = True,
) -> tuple[list[FeatureStats], GlobalStats]:
    """Analyze all features in an SAE.

    Args:
        sae: Trained SparseAutoencoder.
        activations: Activation tensor.
        sequences: Original DNA sequences.
        batch_size: Processing batch size.
        device: Computation device.
        show_progress: Show progress bar.

    Returns:
        Tuple of (feature_stats_list, global_stats).
    """
    analyzer = FeatureAnalyzer(sae, device=device)

    # Process in batches
    n_samples = activations.shape[0]
    iterator = range(0, n_samples, batch_size)

    if show_progress:
        iterator = tqdm(iterator, desc="Analyzing features")

    for i in iterator:
        batch_acts = activations[i : i + batch_size]
        batch_seqs = sequences[i : i + batch_size] if sequences else None
        analyzer.process_batch(batch_acts, batch_seqs)

    feature_stats = analyzer.get_all_feature_stats()
    global_stats = analyzer.get_global_stats()

    return feature_stats, global_stats
