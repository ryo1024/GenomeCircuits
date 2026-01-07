"""Causal Intervention Module for Circuit Validation.

Implements activation patching and ablation techniques to validate
discovered circuits through causal interventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable, Sequence, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.circuits.discovery import Circuit, CircuitEdge


@dataclass
class InterventionResult:
    """Result of a causal intervention."""

    intervention_type: str
    target_layer: int
    target_features: list[int]
    original_output: torch.Tensor
    intervened_output: torch.Tensor
    effect_size: float  # Magnitude of change
    kl_divergence: float  # KL(original || intervened)
    details: dict = field(default_factory=dict)


@dataclass
class CircuitValidation:
    """Validation result for a circuit."""

    circuit_id: str
    is_valid: bool
    causal_effect: float  # Effect of intervening on circuit
    ablation_effect: float  # Effect of ablating circuit
    faithfulness_score: float  # How well circuit explains behavior
    completeness_score: float  # Does circuit capture all relevant features
    details: dict = field(default_factory=dict)


class CausalIntervention:
    """Perform causal interventions on DNA language model activations.

    Implements:
    1. Activation patching: Replace activations at specific features
    2. Feature ablation: Zero out specific features
    3. Feature steering: Add scaled feature directions
    4. Circuit validation: Validate discovered circuits causally
    """

    def __init__(
        self,
        backbone: DNABackbone,
        saes: dict[int, SparseAutoencoder],
        device: str = "cuda",
    ):
        """Initialize causal intervention module.

        Args:
            backbone: DNA backbone model.
            saes: Dictionary mapping layer indices to trained SAEs.
            device: Computation device.
        """
        self.backbone = backbone
        self.saes = saes
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Move SAEs to device
        for sae in self.saes.values():
            sae.to(self.device)
            sae.eval()

        # Intervention state
        self._intervention_hooks = []
        self._intervention_layer: Optional[int] = None
        self._intervention_fn: Optional[Callable] = None

    def _create_intervention_hook(
        self,
        intervention_fn: Callable,
    ) -> Callable:
        """Create a forward hook that applies an intervention."""

        def hook(module, input, output):
            if isinstance(output, tuple):
                modified = intervention_fn(output[0])
                return (modified,) + output[1:]
            else:
                return intervention_fn(output)

        return hook

    def _get_layer_module(self, layer_idx: int) -> nn.Module:
        """Get the module for a specific layer."""
        if hasattr(self.backbone, "_layers"):
            return self.backbone._layers[layer_idx]
        raise ValueError(f"Cannot access layer {layer_idx}")

    def clear_interventions(self):
        """Clear all registered interventions."""
        for handle in self._intervention_hooks:
            handle.remove()
        self._intervention_hooks.clear()
        self._intervention_layer = None
        self._intervention_fn = None

    @torch.no_grad()
    def ablate_features(
        self,
        sequences: Sequence[str],
        layer: int,
        features: list[int],
        method: Literal["zero", "mean", "resample"] = "zero",
    ) -> InterventionResult:
        """Ablate specific features and measure effect.

        Args:
            sequences: Input DNA sequences.
            layer: Layer to intervene on.
            features: Feature indices to ablate.
            method: Ablation method (zero, mean, resample).

        Returns:
            InterventionResult with ablation effects.
        """
        if layer not in self.saes:
            raise ValueError(f"No SAE for layer {layer}")

        sae = self.saes[layer]

        # Get original activations
        with self.backbone.hooks_context([layer], ["residual"]):
            original_output = self.backbone.forward(sequences=sequences)
            original_acts = self.backbone._hook_activations[f"layer_{layer}_residual"].clone()

        # Get original SAE features
        original_features = sae.get_feature_activations(original_acts)

        # Create ablation intervention
        def ablation_fn(activations: torch.Tensor) -> torch.Tensor:
            # Get SAE features
            acts_flat = activations.view(-1, activations.shape[-1])
            features_flat = sae.get_feature_activations(acts_flat)

            # Ablate specified features
            modified_features = features_flat.clone()

            if method == "zero":
                modified_features[:, features] = 0
            elif method == "mean":
                mean_val = features_flat[:, features].mean()
                modified_features[:, features] = mean_val
            elif method == "resample":
                # Resample from other positions
                perm = torch.randperm(features_flat.shape[0])
                modified_features[:, features] = features_flat[perm][:, features]

            # Reconstruct activations
            reconstructed = sae.decode(modified_features)
            return reconstructed.view_as(activations)

        # Apply intervention
        layer_module = self._get_layer_module(layer)
        hook = self._create_intervention_hook(ablation_fn)
        handle = layer_module.register_forward_hook(hook)

        try:
            # Get intervened output
            intervened_output = self.backbone.forward(sequences=sequences)

            # Compute effects
            original_logits = original_output.logits
            intervened_logits = intervened_output.logits

            effect_size = (intervened_logits - original_logits).abs().mean().item()

            # KL divergence (treating logits as log-probs)
            kl_div = F.kl_div(
                F.log_softmax(intervened_logits, dim=-1),
                F.softmax(original_logits, dim=-1),
                reduction="batchmean",
            ).item()

        finally:
            handle.remove()

        return InterventionResult(
            intervention_type=f"ablate_{method}",
            target_layer=layer,
            target_features=features,
            original_output=original_logits.cpu(),
            intervened_output=intervened_logits.cpu(),
            effect_size=effect_size,
            kl_divergence=kl_div,
            details={
                "n_features_ablated": len(features),
                "method": method,
            },
        )

    @torch.no_grad()
    def patch_activations(
        self,
        source_sequences: Sequence[str],
        target_sequences: Sequence[str],
        layer: int,
        features: Optional[list[int]] = None,
    ) -> InterventionResult:
        """Patch activations from source to target sequences.

        Args:
            source_sequences: Sequences to get activations from.
            target_sequences: Sequences to patch activations into.
            layer: Layer to patch.
            features: Specific features to patch (None = all).

        Returns:
            InterventionResult with patching effects.
        """
        if layer not in self.saes:
            raise ValueError(f"No SAE for layer {layer}")

        sae = self.saes[layer]

        # Get source activations
        with self.backbone.hooks_context([layer], ["residual"]):
            _ = self.backbone.forward(sequences=source_sequences)
            source_acts = self.backbone._hook_activations[f"layer_{layer}_residual"].clone()

        source_features = sae.get_feature_activations(source_acts)

        # Get original target output
        original_output = self.backbone.forward(sequences=target_sequences)

        # Create patching intervention
        def patch_fn(activations: torch.Tensor) -> torch.Tensor:
            acts_flat = activations.view(-1, activations.shape[-1])
            target_features = sae.get_feature_activations(acts_flat)

            # Patch specified features
            modified_features = target_features.clone()

            if features is None:
                # Patch all features (full activation patching)
                src_flat = source_features.view(-1, source_features.shape[-1])
                min_len = min(modified_features.shape[0], src_flat.shape[0])
                modified_features[:min_len] = src_flat[:min_len]
            else:
                # Patch specific features
                src_flat = source_features.view(-1, source_features.shape[-1])
                min_len = min(modified_features.shape[0], src_flat.shape[0])
                modified_features[:min_len, features] = src_flat[:min_len, features]

            # Reconstruct
            reconstructed = sae.decode(modified_features)
            return reconstructed.view_as(activations)

        # Apply intervention
        layer_module = self._get_layer_module(layer)
        hook = self._create_intervention_hook(patch_fn)
        handle = layer_module.register_forward_hook(hook)

        try:
            intervened_output = self.backbone.forward(sequences=target_sequences)

            original_logits = original_output.logits
            intervened_logits = intervened_output.logits

            effect_size = (intervened_logits - original_logits).abs().mean().item()
            kl_div = F.kl_div(
                F.log_softmax(intervened_logits, dim=-1),
                F.softmax(original_logits, dim=-1),
                reduction="batchmean",
            ).item()

        finally:
            handle.remove()

        return InterventionResult(
            intervention_type="activation_patching",
            target_layer=layer,
            target_features=features or list(range(sae.hidden_dim)),
            original_output=original_logits.cpu(),
            intervened_output=intervened_logits.cpu(),
            effect_size=effect_size,
            kl_divergence=kl_div,
            details={
                "n_features_patched": len(features) if features else sae.hidden_dim,
            },
        )

    @torch.no_grad()
    def steer_feature(
        self,
        sequences: Sequence[str],
        layer: int,
        feature: int,
        strength: float = 1.0,
    ) -> InterventionResult:
        """Steer activations along a feature direction.

        Args:
            sequences: Input DNA sequences.
            layer: Layer to steer.
            feature: Feature index to steer along.
            strength: Steering strength (multiplier).

        Returns:
            InterventionResult with steering effects.
        """
        if layer not in self.saes:
            raise ValueError(f"No SAE for layer {layer}")

        sae = self.saes[layer]

        # Get original output
        original_output = self.backbone.forward(sequences=sequences)

        # Get feature direction from decoder
        feature_direction = sae.get_decoder_directions()[feature]  # (input_dim,)

        # Create steering intervention
        def steer_fn(activations: torch.Tensor) -> torch.Tensor:
            # Add scaled feature direction
            direction = feature_direction.to(activations.device)
            return activations + strength * direction.unsqueeze(0).unsqueeze(0)

        # Apply intervention
        layer_module = self._get_layer_module(layer)
        hook = self._create_intervention_hook(steer_fn)
        handle = layer_module.register_forward_hook(hook)

        try:
            intervened_output = self.backbone.forward(sequences=sequences)

            original_logits = original_output.logits
            intervened_logits = intervened_output.logits

            effect_size = (intervened_logits - original_logits).abs().mean().item()
            kl_div = F.kl_div(
                F.log_softmax(intervened_logits, dim=-1),
                F.softmax(original_logits, dim=-1),
                reduction="batchmean",
            ).item()

        finally:
            handle.remove()

        return InterventionResult(
            intervention_type="feature_steering",
            target_layer=layer,
            target_features=[feature],
            original_output=original_logits.cpu(),
            intervened_output=intervened_logits.cpu(),
            effect_size=effect_size,
            kl_divergence=kl_div,
            details={
                "steering_strength": strength,
            },
        )

    def validate_circuit(
        self,
        circuit: Circuit,
        sequences: Sequence[str],
        n_samples: int = 100,
    ) -> CircuitValidation:
        """Validate a circuit through causal interventions.

        Args:
            circuit: Circuit to validate.
            sequences: Test sequences.
            n_samples: Number of samples for validation.

        Returns:
            CircuitValidation with validation results.
        """
        # Use a subset of sequences
        test_seqs = list(sequences)[:n_samples]

        # Get all layers and features in the circuit
        circuit_layers = set()
        circuit_features = {}  # layer -> features

        for edge in circuit.edges:
            circuit_layers.add(edge.source_layer)
            circuit_layers.add(edge.target_layer)

            if edge.source_layer not in circuit_features:
                circuit_features[edge.source_layer] = set()
            circuit_features[edge.source_layer].add(edge.source_feature)

            if edge.target_layer not in circuit_features:
                circuit_features[edge.target_layer] = set()
            circuit_features[edge.target_layer].add(edge.target_feature)

        # Measure causal effect: ablate circuit features
        total_effect = 0.0
        n_interventions = 0

        for layer in sorted(circuit_layers):
            if layer in self.saes:
                features = list(circuit_features.get(layer, []))
                if features:
                    result = self.ablate_features(
                        test_seqs, layer, features, method="zero"
                    )
                    total_effect += result.effect_size
                    n_interventions += 1

        causal_effect = total_effect / max(n_interventions, 1)

        # Measure completeness: how much of the total effect is captured
        # by the circuit vs. all features
        all_features_effect = 0.0

        for layer in sorted(circuit_layers):
            if layer in self.saes:
                all_features = list(range(self.saes[layer].hidden_dim))
                result = self.ablate_features(
                    test_seqs, layer, all_features, method="zero"
                )
                all_features_effect += result.effect_size

        completeness = causal_effect / max(all_features_effect, 1e-6)

        # Circuit is valid if it has significant causal effect
        is_valid = causal_effect > 0.01 and completeness > 0.1

        return CircuitValidation(
            circuit_id=circuit.circuit_id,
            is_valid=is_valid,
            causal_effect=causal_effect,
            ablation_effect=causal_effect,
            faithfulness_score=min(causal_effect * 10, 1.0),  # Scaled
            completeness_score=min(completeness, 1.0),
            details={
                "n_layers": len(circuit_layers),
                "n_features": sum(len(f) for f in circuit_features.values()),
                "n_edges": len(circuit.edges),
            },
        )


def validate_circuits(
    backbone: DNABackbone,
    saes: dict[int, SparseAutoencoder],
    circuits: list[Circuit],
    sequences: Sequence[str],
    device: str = "cuda",
) -> list[CircuitValidation]:
    """Validate multiple circuits.

    Args:
        backbone: DNA backbone model.
        saes: Dictionary of layer -> SAE.
        circuits: Circuits to validate.
        sequences: Test sequences.
        device: Computation device.

    Returns:
        List of validation results.
    """
    intervention = CausalIntervention(backbone, saes, device)

    results = []
    for circuit in tqdm(circuits, desc="Validating circuits"):
        validation = intervention.validate_circuit(circuit, sequences)
        results.append(validation)

    return results
