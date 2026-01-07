"""Circuit Discovery Module.

Discovers feature circuits - pathways from input features through attention
to output features. Implements correlation-based and intervention-based
circuit detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder


@dataclass
class CircuitEdge:
    """Edge in a feature circuit."""

    source_feature: int
    target_feature: int
    source_layer: int
    target_layer: int
    weight: float  # Correlation or causal effect
    edge_type: str = "correlation"  # correlation, attention, causal


@dataclass
class Circuit:
    """A discovered feature circuit."""

    circuit_id: str
    edges: list[CircuitEdge] = field(default_factory=list)
    input_features: list[int] = field(default_factory=list)
    output_features: list[int] = field(default_factory=list)
    total_effect: float = 0.0
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "circuit_id": self.circuit_id,
            "edges": [
                {
                    "source": e.source_feature,
                    "target": e.target_feature,
                    "source_layer": e.source_layer,
                    "target_layer": e.target_layer,
                    "weight": e.weight,
                    "type": e.edge_type,
                }
                for e in self.edges
            ],
            "input_features": self.input_features,
            "output_features": self.output_features,
            "total_effect": self.total_effect,
            "description": self.description,
        }


class CircuitDiscovery:
    """Discover feature circuits in DNA language models.

    Implements:
    1. Correlation-based circuit detection (fast)
    2. Attention-mediated feature connections
    3. Cross-layer feature co-activation patterns
    """

    def __init__(
        self,
        backbone: DNABackbone,
        saes: dict[int, SparseAutoencoder],  # layer -> SAE
        correlation_threshold: float = 0.3,
        min_activation_frequency: float = 0.01,
        device: str = "cuda",
    ):
        """Initialize circuit discovery.

        Args:
            backbone: DNA backbone model.
            saes: Dictionary mapping layer indices to trained SAEs.
            correlation_threshold: Minimum correlation for edge detection.
            min_activation_frequency: Minimum feature activation frequency.
            device: Computation device.
        """
        self.backbone = backbone
        self.saes = saes
        self.layers = sorted(saes.keys())
        self.correlation_threshold = correlation_threshold
        self.min_activation_frequency = min_activation_frequency
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Move SAEs to device
        for sae in self.saes.values():
            sae.to(self.device)
            sae.eval()

        # Cached feature activations
        self._feature_cache: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def collect_feature_activations(
        self,
        sequences: Sequence[str],
        batch_size: int = 8,
        show_progress: bool = True,
    ) -> dict[int, torch.Tensor]:
        """Collect SAE feature activations for sequences.

        Args:
            sequences: DNA sequences.
            batch_size: Processing batch size.
            show_progress: Show progress bar.

        Returns:
            Dictionary mapping layer to feature activations (n_tokens, n_features).
        """
        all_features = {layer: [] for layer in self.layers}

        iterator = range(0, len(sequences), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Collecting features")

        with self.backbone.hooks_context(self.layers, ["residual"]):
            for i in iterator:
                batch = sequences[i : i + batch_size]
                output = self.backbone.forward(sequences=batch)

                for layer in self.layers:
                    hook_name = f"layer_{layer}_residual"
                    acts = output.hooked_activations[hook_name]

                    # Get SAE features
                    sae = self.saes[layer]
                    features = sae.get_feature_activations(acts)

                    # Flatten to (batch * seq, features)
                    features = features.view(-1, features.shape[-1])
                    all_features[layer].append(features.cpu())

        # Concatenate
        for layer in self.layers:
            all_features[layer] = torch.cat(all_features[layer], dim=0)

        self._feature_cache = all_features
        return all_features

    @torch.no_grad()
    def compute_cross_layer_correlations(
        self,
        source_layer: int,
        target_layer: int,
        features: Optional[dict[int, torch.Tensor]] = None,
        sample_size: int = 50000,
    ) -> torch.Tensor:
        """Compute correlations between features at different layers.

        Args:
            source_layer: Source layer index.
            target_layer: Target layer index.
            features: Pre-computed feature activations.
            sample_size: Number of samples for correlation.

        Returns:
            Correlation matrix (source_features, target_features).
        """
        features = features or self._feature_cache

        source_feats = features[source_layer]
        target_feats = features[target_layer]

        # Sample if needed
        n_samples = min(sample_size, source_feats.shape[0], target_feats.shape[0])
        idx = torch.randperm(min(source_feats.shape[0], target_feats.shape[0]))[:n_samples]

        source_sample = source_feats[idx].float()
        target_sample = target_feats[idx].float()

        # Standardize
        source_std = (source_sample - source_sample.mean(0)) / (source_sample.std(0) + 1e-8)
        target_std = (target_sample - target_sample.mean(0)) / (target_sample.std(0) + 1e-8)

        # Correlation
        corr = (source_std.T @ target_std) / n_samples

        return corr

    def discover_correlation_circuits(
        self,
        features: Optional[dict[int, torch.Tensor]] = None,
        top_k: int = 100,
    ) -> list[CircuitEdge]:
        """Discover circuits based on cross-layer correlations.

        Args:
            features: Pre-computed feature activations.
            top_k: Number of top edges to return per layer pair.

        Returns:
            List of discovered circuit edges.
        """
        features = features or self._feature_cache
        edges = []

        for i, source_layer in enumerate(self.layers[:-1]):
            for target_layer in self.layers[i + 1 :]:
                print(f"Computing correlations: layer {source_layer} -> {target_layer}")

                corr = self.compute_cross_layer_correlations(
                    source_layer, target_layer, features
                )

                # Find strong correlations
                strong_mask = corr.abs() > self.correlation_threshold

                if strong_mask.sum() > 0:
                    # Get top correlations
                    flat_corr = corr.abs().flatten()
                    top_vals, top_idx = torch.topk(
                        flat_corr, min(top_k, flat_corr.numel())
                    )

                    source_dim = corr.shape[0]
                    for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
                        if val < self.correlation_threshold:
                            break

                        source_feat = idx // corr.shape[1]
                        target_feat = idx % corr.shape[1]

                        edges.append(
                            CircuitEdge(
                                source_feature=source_feat,
                                target_feature=target_feat,
                                source_layer=source_layer,
                                target_layer=target_layer,
                                weight=corr[source_feat, target_feat].item(),
                                edge_type="correlation",
                            )
                        )

        return edges

    @torch.no_grad()
    def discover_attention_circuits(
        self,
        sequences: Sequence[str],
        source_layer: int,
        target_layer: int,
        batch_size: int = 4,
        top_k: int = 50,
    ) -> list[CircuitEdge]:
        """Discover circuits mediated by attention patterns.

        Args:
            sequences: DNA sequences to analyze.
            source_layer: Source layer for features.
            target_layer: Target layer (must have attention between).
            batch_size: Processing batch size.
            top_k: Number of top edges to return.

        Returns:
            List of attention-mediated circuit edges.
        """
        if source_layer >= target_layer:
            raise ValueError("source_layer must be < target_layer")

        # We'll look at attention patterns in intermediate layers
        attention_layers = list(range(source_layer + 1, target_layer + 1))

        feature_attn_scores = {}

        for batch_start in range(0, len(sequences), batch_size):
            batch = sequences[batch_start : batch_start + batch_size]

            # Get activations with attention
            output = self.backbone.forward(
                sequences=batch,
                output_attentions=True,
            )

            if output.attentions is None:
                print("Warning: Model does not output attention weights")
                return []

            # Get source features
            with self.backbone.hooks_context([source_layer], ["residual"]):
                _ = self.backbone.forward(sequences=batch)
                source_acts = self.backbone._hook_activations[f"layer_{source_layer}_residual"]

            source_features = self.saes[source_layer].get_feature_activations(source_acts)

            # Get target features
            with self.backbone.hooks_context([target_layer], ["residual"]):
                _ = self.backbone.forward(sequences=batch)
                target_acts = self.backbone._hook_activations[f"layer_{target_layer}_residual"]

            target_features = self.saes[target_layer].get_feature_activations(target_acts)

            # Analyze attention-feature relationships
            # This is a simplified version - full implementation would track
            # how attention routes information between features
            for layer_idx in attention_layers:
                if layer_idx < len(output.attentions):
                    attn = output.attentions[layer_idx]  # (batch, heads, seq, seq)

                    # Average over heads
                    attn_mean = attn.mean(dim=1)  # (batch, seq, seq)

                    # Compute feature-attention-feature scores
                    # This measures how much attention flows from tokens
                    # with active source features to tokens with active target features
                    for b in range(attn_mean.shape[0]):
                        source_active = (source_features[b] > 0).float()  # (seq, feat)
                        target_active = (target_features[b] > 0).float()

                        # Attention-weighted feature flow
                        # attn_mean[b]: (seq_target, seq_source)
                        # We want: how much attention goes from source-active to target-active
                        for sf in range(min(100, source_features.shape[-1])):
                            source_mask = source_active[:, sf]  # (seq,)
                            if source_mask.sum() < 1:
                                continue

                            for tf in range(min(100, target_features.shape[-1])):
                                target_mask = target_active[:, tf]
                                if target_mask.sum() < 1:
                                    continue

                                # Flow score
                                flow = (
                                    attn_mean[b]
                                    * target_mask.unsqueeze(1)
                                    * source_mask.unsqueeze(0)
                                ).sum()

                                key = (sf, tf, source_layer, target_layer)
                                if key not in feature_attn_scores:
                                    feature_attn_scores[key] = 0
                                feature_attn_scores[key] += flow.item()

        # Convert to edges
        edges = []
        sorted_scores = sorted(feature_attn_scores.items(), key=lambda x: -abs(x[1]))

        for (sf, tf, sl, tl), score in sorted_scores[:top_k]:
            if abs(score) > self.correlation_threshold:
                edges.append(
                    CircuitEdge(
                        source_feature=sf,
                        target_feature=tf,
                        source_layer=sl,
                        target_layer=tl,
                        weight=score,
                        edge_type="attention",
                    )
                )

        return edges

    def build_circuits(
        self,
        edges: list[CircuitEdge],
        max_depth: int = 3,
    ) -> list[Circuit]:
        """Build circuits from edges using graph traversal.

        Args:
            edges: List of circuit edges.
            max_depth: Maximum circuit depth.

        Returns:
            List of discovered circuits.
        """
        # Build adjacency list
        adjacency = {}
        for edge in edges:
            key = (edge.source_layer, edge.source_feature)
            if key not in adjacency:
                adjacency[key] = []
            adjacency[key].append(edge)

        circuits = []
        circuit_id = 0

        # Find all paths from early layers to late layers
        for start_edge in edges:
            if start_edge.source_layer == self.layers[0]:
                # Start a circuit from this edge
                paths = self._find_paths(
                    adjacency,
                    start_edge,
                    max_depth=max_depth,
                )

                for path in paths:
                    if len(path) >= 2:  # At least 2 edges
                        circuit = Circuit(
                            circuit_id=f"circuit_{circuit_id}",
                            edges=path,
                            input_features=[path[0].source_feature],
                            output_features=[path[-1].target_feature],
                            total_effect=sum(e.weight for e in path) / len(path),
                        )
                        circuits.append(circuit)
                        circuit_id += 1

        # Sort by effect size
        circuits.sort(key=lambda c: -abs(c.total_effect))

        return circuits

    def _find_paths(
        self,
        adjacency: dict,
        start_edge: CircuitEdge,
        max_depth: int,
        current_path: Optional[list] = None,
    ) -> list[list[CircuitEdge]]:
        """Recursively find paths through the circuit graph."""
        if current_path is None:
            current_path = [start_edge]

        if len(current_path) >= max_depth:
            return [current_path]

        paths = []
        key = (start_edge.target_layer, start_edge.target_feature)

        if key in adjacency:
            for next_edge in adjacency[key]:
                new_path = current_path + [next_edge]
                paths.extend(
                    self._find_paths(adjacency, next_edge, max_depth, new_path)
                )
        else:
            # End of path
            paths.append(current_path)

        return paths


def discover_circuits(
    backbone: DNABackbone,
    saes: dict[int, SparseAutoencoder],
    sequences: Sequence[str],
    method: str = "correlation",
    correlation_threshold: float = 0.3,
    device: str = "cuda",
) -> list[Circuit]:
    """Convenience function for circuit discovery.

    Args:
        backbone: DNA backbone model.
        saes: Dictionary of layer -> SAE.
        sequences: DNA sequences to analyze.
        method: Discovery method (correlation, attention).
        correlation_threshold: Threshold for edge detection.
        device: Computation device.

    Returns:
        List of discovered circuits.
    """
    discovery = CircuitDiscovery(
        backbone=backbone,
        saes=saes,
        correlation_threshold=correlation_threshold,
        device=device,
    )

    # Collect features
    features = discovery.collect_feature_activations(sequences)

    # Discover edges
    if method == "correlation":
        edges = discovery.discover_correlation_circuits(features)
    elif method == "attention":
        layers = sorted(saes.keys())
        edges = discovery.discover_attention_circuits(
            sequences,
            source_layer=layers[0],
            target_layer=layers[-1],
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Build circuits
    circuits = discovery.build_circuits(edges)

    return circuits
