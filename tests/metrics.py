"""
Quality metrics for GenomeCircuits validation.

This module implements validation metrics for:
- SAE quality (sparsity, reconstruction, dead neurons)
- Feature analysis (coherence, entropy)
- Circuit validation (intervention effects)
- Motif analysis (sequence coherence)
"""

import numpy as np
import torch
from typing import Optional, Tuple, List, Dict, Union
from collections import Counter


# ============================================================================
# SAE Quality Metrics
# ============================================================================

def feature_sparsity(activations: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Compute L0 sparsity (average number of active features per sample).

    Args:
        activations: Feature activations of shape (n_samples, n_features)
        eps: Threshold for considering a feature active

    Returns:
        Average L0 norm (number of non-zero features per sample)
    """
    if activations.dim() == 3:
        # (batch, seq_len, features) -> flatten to (batch*seq_len, features)
        activations = activations.reshape(-1, activations.shape[-1])

    active_features = (activations.abs() > eps).float()
    l0_per_sample = active_features.sum(dim=-1)
    return l0_per_sample.mean().item()


def feature_density(activations: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Compute feature density (fraction of features that are ever active).

    Args:
        activations: Feature activations of shape (n_samples, n_features)
        eps: Threshold for considering a feature active

    Returns:
        Fraction of features that are active at least once
    """
    if activations.dim() == 3:
        activations = activations.reshape(-1, activations.shape[-1])

    ever_active = (activations.abs() > eps).any(dim=0)
    return ever_active.float().mean().item()


def dead_neuron_fraction(activations: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Compute fraction of neurons that are never active (dead neurons).

    Args:
        activations: Feature activations of shape (n_samples, n_features)
        eps: Threshold for considering a feature active

    Returns:
        Fraction of features that are never active
    """
    return 1.0 - feature_density(activations, eps)


def feature_entropy(activations: torch.Tensor, eps: float = 1e-8) -> float:
    """
    Compute entropy of feature activation distribution.

    Higher entropy means more uniform activation across features.
    Lower entropy means some features dominate.

    Args:
        activations: Feature activations of shape (n_samples, n_features)
        eps: Small value for numerical stability

    Returns:
        Entropy in nats
    """
    if activations.dim() == 3:
        activations = activations.reshape(-1, activations.shape[-1])

    # Compute activation frequency per feature
    active = (activations.abs() > eps).float()
    freq = active.mean(dim=0)  # (n_features,)

    # Normalize to probability distribution
    freq = freq / (freq.sum() + eps)

    # Compute entropy
    entropy = -torch.sum(freq * torch.log(freq + eps))
    return entropy.item()


def reconstruction_loss(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    normalize: bool = True
) -> float:
    """
    Compute normalized reconstruction loss (MSE).

    Args:
        original: Original activations
        reconstructed: Reconstructed activations from SAE
        normalize: Whether to normalize by original variance

    Returns:
        Reconstruction loss (normalized MSE if normalize=True)
    """
    mse = torch.nn.functional.mse_loss(reconstructed, original)

    if normalize:
        # Normalize by variance of original
        variance = original.var()
        return (mse / (variance + 1e-8)).item()

    return mse.item()


def explained_variance_ratio(
    original: torch.Tensor,
    reconstructed: torch.Tensor
) -> float:
    """
    Compute explained variance ratio (R^2).

    Args:
        original: Original activations
        reconstructed: Reconstructed activations from SAE

    Returns:
        Explained variance ratio (1 = perfect reconstruction)
    """
    ss_res = ((original - reconstructed) ** 2).sum()
    ss_tot = ((original - original.mean()) ** 2).sum()
    return (1 - ss_res / (ss_tot + 1e-8)).item()


# ============================================================================
# Feature Coherence Metrics
# ============================================================================

def motif_coherence_score(
    sequences: List[str],
    k: int = 6
) -> float:
    """
    Compute coherence of top-activating sequences based on k-mer similarity.

    Higher score means sequences share common k-mers (more interpretable).

    Args:
        sequences: List of DNA sequences
        k: k-mer size for analysis

    Returns:
        Coherence score between 0 and 1
    """
    if len(sequences) < 2:
        return 1.0

    def get_kmers(seq: str, k: int) -> set:
        return set(seq[i:i+k] for i in range(len(seq) - k + 1))

    # Compute pairwise Jaccard similarity
    kmer_sets = [get_kmers(seq, k) for seq in sequences]

    similarities = []
    for i in range(len(kmer_sets)):
        for j in range(i + 1, len(kmer_sets)):
            intersection = len(kmer_sets[i] & kmer_sets[j])
            union = len(kmer_sets[i] | kmer_sets[j])
            if union > 0:
                similarities.append(intersection / union)

    return np.mean(similarities) if similarities else 0.0


def information_content(pwm: np.ndarray) -> np.ndarray:
    """
    Compute information content per position from PWM.

    Args:
        pwm: Position weight matrix of shape (seq_len, 4)

    Returns:
        Information content per position (bits)
    """
    # Add pseudocount for numerical stability
    pwm = pwm + 1e-10
    pwm = pwm / pwm.sum(axis=1, keepdims=True)

    # Compute entropy (log base 2 for bits)
    entropy = -np.sum(pwm * np.log2(pwm), axis=1)

    # Information content = max entropy - observed entropy
    max_entropy = 2.0  # log2(4) for DNA
    ic = max_entropy - entropy
    return ic


def total_information_content(sequences: List[str]) -> float:
    """
    Compute total information content from aligned sequences.

    Args:
        sequences: List of aligned DNA sequences (same length)

    Returns:
        Total information content in bits
    """
    if not sequences:
        return 0.0

    seq_len = len(sequences[0])
    nucleotide_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

    # Build PWM
    pwm = np.zeros((seq_len, 4))
    for seq in sequences:
        for i, nt in enumerate(seq):
            if nt in nucleotide_map:
                pwm[i, nucleotide_map[nt]] += 1

    pwm = pwm / len(sequences)
    ic = information_content(pwm)
    return ic.sum()


# ============================================================================
# Circuit Validation Metrics
# ============================================================================

def intervention_effect_size(
    before: torch.Tensor,
    after: torch.Tensor,
    metric: str = 'cosine'
) -> float:
    """
    Compute effect size of causal intervention.

    Args:
        before: Model output/activations before intervention
        after: Model output/activations after intervention
        metric: 'cosine' for cosine distance, 'l2' for L2 distance

    Returns:
        Effect size (larger = bigger intervention effect)
    """
    before = before.flatten()
    after = after.flatten()

    if metric == 'cosine':
        # Cosine distance (1 - cosine similarity)
        cos_sim = torch.nn.functional.cosine_similarity(
            before.unsqueeze(0), after.unsqueeze(0)
        )
        return (1 - cos_sim).item()
    elif metric == 'l2':
        return torch.norm(after - before).item()
    else:
        raise ValueError(f"Unknown metric: {metric}")


def circuit_faithfulness(
    full_effect: torch.Tensor,
    circuit_effect: torch.Tensor,
    eps: float = 1e-8
) -> float:
    """
    Compute faithfulness of discovered circuit.

    Measures how much of the full model effect is captured by the circuit.

    Args:
        full_effect: Effect of intervention on full model
        circuit_effect: Effect of intervention on circuit alone
        eps: Small value for numerical stability

    Returns:
        Faithfulness score between 0 and 1
    """
    full_norm = torch.norm(full_effect) + eps
    circuit_norm = torch.norm(circuit_effect)

    # Compute correlation
    correlation = torch.nn.functional.cosine_similarity(
        full_effect.flatten().unsqueeze(0),
        circuit_effect.flatten().unsqueeze(0)
    )

    # Faithfulness combines magnitude and direction
    magnitude_ratio = min(circuit_norm / full_norm, 1.0)
    faithfulness = magnitude_ratio * max(correlation.item(), 0)

    return faithfulness


def grammar_test_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor
) -> Dict[str, float]:
    """
    Compute accuracy metrics for grammar tests.

    Args:
        predictions: Model predictions (logits or probabilities)
        labels: Ground truth labels

    Returns:
        Dictionary with accuracy, precision, recall, f1
    """
    if predictions.dim() > 1:
        preds = predictions.argmax(dim=-1)
    else:
        preds = (predictions > 0.5).long()

    correct = (preds == labels).float()
    accuracy = correct.mean().item()

    # For binary classification
    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()

    precision = (tp / (tp + fp + 1e-8)).item()
    recall = (tp / (tp + fn + 1e-8)).item()
    f1 = (2 * precision * recall / (precision + recall + 1e-8))

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


# ============================================================================
# Multi-Modal Alignment Metrics
# ============================================================================

def probe_auroc(
    predictions: np.ndarray,
    labels: np.ndarray
) -> float:
    """
    Compute AUROC for binary probe predictions.

    Args:
        predictions: Predicted probabilities
        labels: Binary labels

    Returns:
        AUROC score
    """
    # Simple implementation without sklearn dependency
    # Sort by predictions
    sorted_indices = np.argsort(predictions)[::-1]
    sorted_labels = labels[sorted_indices]

    # Compute TPR and FPR at each threshold
    tpr = np.cumsum(sorted_labels) / np.sum(sorted_labels)
    fpr = np.cumsum(1 - sorted_labels) / np.sum(1 - sorted_labels)

    # Compute AUC using trapezoidal rule
    auroc = np.trapz(tpr, fpr)
    return auroc


def probe_auprc(
    predictions: np.ndarray,
    labels: np.ndarray
) -> float:
    """
    Compute AUPRC for binary probe predictions.

    Args:
        predictions: Predicted probabilities
        labels: Binary labels

    Returns:
        AUPRC score
    """
    # Sort by predictions
    sorted_indices = np.argsort(predictions)[::-1]
    sorted_labels = labels[sorted_indices]

    # Compute precision and recall at each threshold
    tp_cumsum = np.cumsum(sorted_labels)
    total_positives = np.sum(sorted_labels)

    recall = tp_cumsum / total_positives
    precision = tp_cumsum / np.arange(1, len(sorted_labels) + 1)

    # Compute AUC using trapezoidal rule
    auprc = np.trapz(precision, recall)
    return auprc


def alignment_correlation(
    feature_activations: np.ndarray,
    biological_signal: np.ndarray
) -> float:
    """
    Compute Pearson correlation between feature activations and biological signal.

    Args:
        feature_activations: SAE feature activations
        biological_signal: Biological assay measurements

    Returns:
        Pearson correlation coefficient
    """
    # Flatten if needed
    x = feature_activations.flatten()
    y = biological_signal.flatten()

    # Pearson correlation
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)

    correlation = np.sum(x_centered * y_centered) / (
        np.sqrt(np.sum(x_centered**2)) * np.sqrt(np.sum(y_centered**2)) + 1e-8
    )

    return correlation


# ============================================================================
# Validation Thresholds (for automated testing)
# ============================================================================

VALIDATION_THRESHOLDS = {
    # SAE quality
    'max_reconstruction_loss': 0.1,  # Normalized MSE should be < 0.1
    'min_explained_variance': 0.9,   # R^2 should be > 0.9
    'max_dead_neuron_fraction': 0.1, # < 10% dead neurons
    'min_sparsity': 30,              # At least 30 active features
    'max_sparsity': 80,              # At most 80 active features

    # Probe performance
    'min_auroc': 0.7,                # AUROC > 0.7 for probes
    'min_auprc': 0.5,                # AUPRC > 0.5 for probes

    # Feature coherence
    'min_coherence_score': 0.1,      # Minimum k-mer coherence
    'min_information_content': 4.0,  # Minimum bits of information

    # Circuit validation
    'min_faithfulness': 0.5,         # Circuit should capture 50% of effect
}


def validate_sae_quality(
    activations: torch.Tensor,
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    thresholds: Optional[Dict[str, float]] = None
) -> Tuple[bool, Dict[str, float]]:
    """
    Validate SAE quality against thresholds.

    Args:
        activations: SAE feature activations
        original: Original model activations
        reconstructed: Reconstructed activations from SAE
        thresholds: Custom thresholds (uses defaults if None)

    Returns:
        Tuple of (passed, metrics_dict)
    """
    if thresholds is None:
        thresholds = VALIDATION_THRESHOLDS

    metrics = {
        'reconstruction_loss': reconstruction_loss(original, reconstructed),
        'explained_variance': explained_variance_ratio(original, reconstructed),
        'dead_neuron_fraction': dead_neuron_fraction(activations),
        'sparsity': feature_sparsity(activations),
        'entropy': feature_entropy(activations),
    }

    passed = (
        metrics['reconstruction_loss'] < thresholds['max_reconstruction_loss'] and
        metrics['explained_variance'] > thresholds['min_explained_variance'] and
        metrics['dead_neuron_fraction'] < thresholds['max_dead_neuron_fraction'] and
        thresholds['min_sparsity'] < metrics['sparsity'] < thresholds['max_sparsity']
    )

    return passed, metrics
