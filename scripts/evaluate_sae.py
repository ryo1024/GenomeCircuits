#!/usr/bin/env python
"""Evaluate trained SAE quality.

Computes:
- Reconstruction loss
- Feature sparsity (L0)
- Dead neuron fraction
- Feature activation statistics

Usage:
    python scripts/evaluate_sae.py --sae-path outputs/sae.pt --data-path data/test.fa
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from genomecircuits.models.sae import SparseAutoencoder


def compute_sae_metrics(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    batch_size: int = 2048,
    device: str = "cuda",
) -> dict:
    """Compute SAE quality metrics.

    Args:
        sae: Trained SAE model.
        activations: Test activations.
        batch_size: Evaluation batch size.
        device: Computation device.

    Returns:
        Dictionary of metrics.
    """
    sae = sae.to(device)
    sae.eval()

    total_recon_loss = 0.0
    total_l0 = 0.0
    feature_activations = []
    n_batches = 0

    dataset = TensorDataset(activations)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for (batch,) in tqdm(loader, desc="Evaluating"):
            batch = batch.to(device)

            output = sae(batch, return_loss=True)

            total_recon_loss += output.reconstruction_loss.item()
            total_l0 += output.l0_sparsity.item()
            feature_activations.append(output.latents.cpu())
            n_batches += 1

    # Aggregate
    all_features = torch.cat(feature_activations, dim=0)

    # Compute metrics
    metrics = {
        "reconstruction_loss": total_recon_loss / n_batches,
        "mean_l0_sparsity": total_l0 / n_batches,
        "total_features": sae.hidden_dim,
    }

    # Feature-level statistics
    feature_activity = (all_features > 0).float()
    feature_frequencies = feature_activity.mean(dim=0)

    metrics["dead_neurons"] = int((feature_frequencies < 0.001).sum().item())
    metrics["dead_neuron_fraction"] = metrics["dead_neurons"] / sae.hidden_dim
    metrics["mean_feature_frequency"] = feature_frequencies.mean().item()
    metrics["max_feature_frequency"] = feature_frequencies.max().item()
    metrics["min_feature_frequency"] = feature_frequencies.min().item()

    # Activation magnitudes
    active_mask = all_features > 0
    if active_mask.any():
        active_values = all_features[active_mask]
        metrics["mean_activation"] = active_values.mean().item()
        metrics["std_activation"] = active_values.std().item()
        metrics["max_activation"] = active_values.max().item()

    # Explained variance
    original_var = activations.var().item()
    with torch.no_grad():
        batch = activations[:1000].to(device)
        reconstructed = sae.reconstruct(batch)
        residual_var = (batch - reconstructed).var().item()
    metrics["explained_variance"] = 1 - (residual_var / (original_var + 1e-8))

    return metrics


def evaluate_sae(
    sae_path: str,
    activations_path: str = None,
    output_path: str = None,
    device: str = "cuda",
) -> dict:
    """Evaluate a saved SAE.

    Args:
        sae_path: Path to saved SAE.
        activations_path: Path to test activations.
        output_path: Path to save results.
        device: Computation device.

    Returns:
        Evaluation metrics.
    """
    # Load SAE
    print(f"Loading SAE from {sae_path}...")
    sae = SparseAutoencoder.load(sae_path, map_location=device)
    print(f"  Input dim: {sae.input_dim}")
    print(f"  Hidden dim: {sae.hidden_dim}")
    print(f"  Expansion: {sae.hidden_dim / sae.input_dim:.1f}x")

    # Load or generate activations
    if activations_path:
        print(f"Loading activations from {activations_path}...")
        activations = torch.load(activations_path)
    else:
        print("Generating random test activations...")
        activations = torch.randn(10000, sae.input_dim)

    # Compute metrics
    print("Computing metrics...")
    metrics = compute_sae_metrics(sae, activations, device=device)

    # Print results
    print("\n" + "=" * 50)
    print("SAE Evaluation Results")
    print("=" * 50)
    print(f"Reconstruction Loss: {metrics['reconstruction_loss']:.4f}")
    print(f"Mean L0 Sparsity: {metrics['mean_l0_sparsity']:.1f}")
    print(f"Dead Neurons: {metrics['dead_neurons']} ({metrics['dead_neuron_fraction']:.1%})")
    print(f"Explained Variance: {metrics['explained_variance']:.3f}")
    print(f"Mean Feature Frequency: {metrics['mean_feature_frequency']:.4f}")

    # Quality assessment
    print("\n" + "-" * 50)
    print("Quality Assessment")
    print("-" * 50)

    # Check thresholds
    passed = True

    if metrics["reconstruction_loss"] < 0.1:
        print("[PASS] Reconstruction loss < 0.1")
    else:
        print(f"[FAIL] Reconstruction loss {metrics['reconstruction_loss']:.4f} >= 0.1")
        passed = False

    if 30 <= metrics["mean_l0_sparsity"] <= 80:
        print("[PASS] Sparsity in range [30, 80]")
    else:
        print(f"[WARN] Sparsity {metrics['mean_l0_sparsity']:.1f} outside [30, 80]")

    if metrics["dead_neuron_fraction"] < 0.1:
        print("[PASS] Dead neurons < 10%")
    else:
        print(f"[FAIL] Dead neurons {metrics['dead_neuron_fraction']:.1%} >= 10%")
        passed = False

    if metrics["explained_variance"] > 0.9:
        print("[PASS] Explained variance > 90%")
    else:
        print(f"[WARN] Explained variance {metrics['explained_variance']:.1%} < 90%")

    metrics["overall_pass"] = passed

    # Save results
    if output_path:
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained SAE")
    parser.add_argument("--sae-path", type=str, required=True, help="Path to SAE")
    parser.add_argument("--activations-path", type=str, help="Path to test activations")
    parser.add_argument("--output-path", type=str, help="Path to save results")
    parser.add_argument("--device", type=str, default="cuda", help="Device")

    args = parser.parse_args()

    evaluate_sae(
        sae_path=args.sae_path,
        activations_path=args.activations_path,
        output_path=args.output_path,
        device=args.device,
    )


if __name__ == "__main__":
    main()
