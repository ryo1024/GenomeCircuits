#!/usr/bin/env python
"""Evaluate multi-modal probes.

Computes:
- AUROC and AUPRC for classification probes
- R^2 and MSE for regression probes
- Feature importance analysis

Usage:
    python scripts/evaluate_probes.py --sae-path outputs/sae.pt \
        --probe-path outputs/atac_probe.pt \
        --data-path data/test/
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.probes import LinearProbe, MLPProbe


def compute_probe_metrics(
    sae: SparseAutoencoder,
    probe: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    task: str = "classification",
    device: str = "cuda",
) -> dict:
    """Compute probe evaluation metrics.

    Args:
        sae: SAE model for feature extraction.
        probe: Trained probe model.
        features: Input features or activations.
        labels: Ground truth labels.
        task: Task type (classification or regression).
        device: Computation device.

    Returns:
        Dictionary of metrics.
    """
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
        f1_score,
        mean_squared_error,
        r2_score,
    )

    probe = probe.to(device)
    probe.eval()

    # Get predictions
    all_preds = []
    all_labels = []

    with torch.no_grad():
        batch_size = 512
        for i in range(0, len(features), batch_size):
            batch_features = features[i:i + batch_size].to(device)
            batch_labels = labels[i:i + batch_size]

            preds = probe.predict(batch_features)
            all_preds.append(preds.cpu())
            all_labels.append(batch_labels)

    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()

    metrics = {"task": task}

    if task == "classification":
        # Binary classification metrics
        if preds.ndim > 1:
            preds = preds.squeeze()

        binary_preds = (preds > 0.5).astype(int)

        metrics["accuracy"] = float(accuracy_score(labels, binary_preds))
        metrics["f1_score"] = float(f1_score(labels, binary_preds))

        try:
            metrics["auroc"] = float(roc_auc_score(labels, preds))
        except ValueError:
            metrics["auroc"] = 0.5

        try:
            metrics["auprc"] = float(average_precision_score(labels, preds))
        except ValueError:
            metrics["auprc"] = labels.mean()

        # Class distribution
        metrics["positive_rate"] = float(labels.mean())

    else:
        # Regression metrics
        if preds.ndim > 1:
            preds = preds.squeeze()

        metrics["mse"] = float(mean_squared_error(labels, preds))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        metrics["r2"] = float(r2_score(labels, preds))
        metrics["correlation"] = float(np.corrcoef(labels, preds)[0, 1])

    return metrics


def analyze_feature_importance(
    probe: torch.nn.Module,
    feature_names: list[str] = None,
    top_k: int = 20,
) -> list[tuple[str, float]]:
    """Analyze which features are most important for the probe.

    Args:
        probe: Trained probe model.
        feature_names: Optional feature names.
        top_k: Number of top features to return.

    Returns:
        List of (feature_name, importance) tuples.
    """
    # Extract weights
    if isinstance(probe, LinearProbe):
        weights = probe.linear.weight.data.abs().squeeze()
    elif isinstance(probe, MLPProbe):
        weights = probe.mlp[0].weight.data.abs().mean(dim=0)
    else:
        return []

    # Get top features
    top_vals, top_idx = torch.topk(weights, min(top_k, len(weights)))

    results = []
    for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
        name = feature_names[idx] if feature_names else f"feature_{idx}"
        results.append((name, val))

    return results


def evaluate_probes(
    sae_path: str,
    probe_paths: dict[str, str],
    features_path: str,
    labels_path: str,
    output_path: str = None,
    device: str = "cuda",
) -> dict:
    """Evaluate multiple probes.

    Args:
        sae_path: Path to SAE model.
        probe_paths: Dictionary of modality -> probe path.
        features_path: Path to test features.
        labels_path: Path to test labels.
        output_path: Path to save results.
        device: Computation device.

    Returns:
        Evaluation results.
    """
    # Load SAE
    print(f"Loading SAE from {sae_path}...")
    sae = SparseAutoencoder.load(sae_path, map_location=device)

    # Load test data
    print(f"Loading test features from {features_path}...")
    features = torch.load(features_path)

    print(f"Loading test labels from {labels_path}...")
    labels = torch.load(labels_path)

    results = {}

    for modality, probe_path in probe_paths.items():
        print(f"\nEvaluating {modality} probe...")

        # Load probe
        probe = torch.load(probe_path, map_location=device)

        # Determine task type
        task = "classification" if modality in ["atac", "chip"] else "regression"

        # Get labels for this modality
        if isinstance(labels, dict):
            modality_labels = labels[modality]
        else:
            modality_labels = labels

        # Compute metrics
        metrics = compute_probe_metrics(
            sae=sae,
            probe=probe,
            features=features,
            labels=modality_labels,
            task=task,
            device=device,
        )

        # Feature importance
        importance = analyze_feature_importance(probe)
        metrics["top_features"] = importance[:10]

        results[modality] = metrics

        # Print results
        print(f"\n{modality.upper()} Probe Results:")
        if task == "classification":
            print(f"  AUROC: {metrics['auroc']:.3f}")
            print(f"  AUPRC: {metrics['auprc']:.3f}")
            print(f"  Accuracy: {metrics['accuracy']:.3f}")
        else:
            print(f"  R^2: {metrics['r2']:.3f}")
            print(f"  MSE: {metrics['mse']:.4f}")

    # Print summary
    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)

    for modality, metrics in results.items():
        if metrics["task"] == "classification":
            status = "PASS" if metrics["auroc"] > 0.7 else "FAIL"
            print(f"{modality}: AUROC={metrics['auroc']:.3f} [{status}]")
        else:
            status = "PASS" if metrics["r2"] > 0.5 else "FAIL"
            print(f"{modality}: R^2={metrics['r2']:.3f} [{status}]")

    # Save results
    if output_path:
        # Convert tuples to lists for JSON serialization
        for modality in results:
            if "top_features" in results[modality]:
                results[modality]["top_features"] = [
                    {"name": name, "importance": imp}
                    for name, imp in results[modality]["top_features"]
                ]

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-modal probes")
    parser.add_argument("--sae-path", type=str, required=True, help="Path to SAE")
    parser.add_argument("--probe-paths", type=str, nargs="+", help="Modality:path pairs")
    parser.add_argument("--features-path", type=str, required=True, help="Test features")
    parser.add_argument("--labels-path", type=str, required=True, help="Test labels")
    parser.add_argument("--output-path", type=str, help="Output path")
    parser.add_argument("--device", type=str, default="cuda", help="Device")

    args = parser.parse_args()

    # Parse probe paths
    probe_paths = {}
    if args.probe_paths:
        for item in args.probe_paths:
            modality, path = item.split(":")
            probe_paths[modality] = path

    evaluate_probes(
        sae_path=args.sae_path,
        probe_paths=probe_paths,
        features_path=args.features_path,
        labels_path=args.labels_path,
        output_path=args.output_path,
        device=args.device,
    )


if __name__ == "__main__":
    main()
