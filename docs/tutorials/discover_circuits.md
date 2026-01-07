# Circuit Discovery Tutorial

This tutorial covers discovering feature circuits - pathways that connect features across layers through attention patterns, revealing how the model processes regulatory information.

## Overview

Circuits are multi-layer pathways: **source feature** (early layer) → **attention heads** → **target feature** (later layer). They capture how the model routes information about DNA sequence patterns.

**Why circuits matter:**
- Reveal regulatory grammar (motif interactions)
- Show information flow through the model
- Enable targeted interventions
- Generate biological hypotheses

## Quick Start

```python
from genomecircuits.circuits.discovery import CircuitDiscovery, discover_circuits
from genomecircuits.circuits.interventions import CausalIntervention, validate_circuits

# Discover circuits
circuits = discover_circuits(
    backbone=backbone,
    saes={6: sae_layer6, 12: sae_layer12, 18: sae_layer18},
    sequences=sequences,
    method="correlation",
    correlation_threshold=0.3,
)

print(f"Discovered {len(circuits)} circuits")
```

## Prerequisites

Before discovering circuits, you need:

1. **Trained SAEs** at multiple layers (see [SAE Training Tutorial](train_sae.md))
2. **DNA sequences** for analysis
3. **Backbone model** loaded

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder

# Load backbone
backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-500m-1000g")

# Load trained SAEs
saes = {
    6: SparseAutoencoder.load("outputs/sae_layer6.pt"),
    12: SparseAutoencoder.load("outputs/sae_layer12.pt"),
    18: SparseAutoencoder.load("outputs/sae_layer18.pt"),
}
```

## Step-by-Step Circuit Discovery

### Step 1: Initialize Circuit Discovery

```python
from genomecircuits.circuits.discovery import CircuitDiscovery

discovery = CircuitDiscovery(
    backbone=backbone,
    saes=saes,
    correlation_threshold=0.3,  # Minimum correlation for edges
    min_activation_frequency=0.01,  # Ignore rarely-active features
    device="cuda",
)
```

### Step 2: Collect Feature Activations

```python
# Collect features across all layers
features = discovery.collect_feature_activations(
    sequences=sequences,
    batch_size=8,
    show_progress=True,
)

# Shape: {layer: (n_tokens, n_features)}
for layer, feats in features.items():
    print(f"Layer {layer}: {feats.shape}")
```

### Step 3: Compute Cross-Layer Correlations

Find features that co-activate across layers:

```python
# Correlations between layer 6 and layer 12
corr_6_12 = discovery.compute_cross_layer_correlations(
    source_layer=6,
    target_layer=12,
    features=features,
    sample_size=50000,  # Sample for efficiency
)

print(f"Correlation matrix shape: {corr_6_12.shape}")
print(f"Max correlation: {corr_6_12.abs().max():.3f}")
```

### Step 4: Discover Correlation-Based Circuits

```python
# Find strongly correlated feature pairs
edges = discovery.discover_correlation_circuits(
    features=features,
    top_k=100,  # Top edges per layer pair
)

print(f"Discovered {len(edges)} circuit edges")

# Examine top edges
for edge in edges[:10]:
    print(f"  Feature {edge.source_feature} (L{edge.source_layer}) "
          f"-> Feature {edge.target_feature} (L{edge.target_layer}): "
          f"r={edge.weight:.3f}")
```

### Step 5: Build Complete Circuits

```python
# Build circuits from edges
circuits = discovery.build_circuits(
    edges=edges,
    max_depth=3,  # Maximum layers in circuit
)

print(f"Built {len(circuits)} complete circuits")

# Examine top circuits
for circuit in circuits[:5]:
    print(f"\n{circuit.circuit_id}:")
    print(f"  Input features: {circuit.input_features}")
    print(f"  Output features: {circuit.output_features}")
    print(f"  Total effect: {circuit.total_effect:.3f}")
    print(f"  Edges: {len(circuit.edges)}")
```

## Attention-Based Circuit Discovery

For more detailed analysis, discover circuits through attention patterns:

```python
# Discover attention-mediated circuits
attention_edges = discovery.discover_attention_circuits(
    sequences=sequences[:500],  # Smaller sample (expensive)
    source_layer=6,
    target_layer=18,
    batch_size=4,
    top_k=50,
)

print(f"Found {len(attention_edges)} attention-mediated edges")
```

## Validating Circuits with Interventions

Validate discovered circuits through causal interventions:

```python
from genomecircuits.circuits.interventions import CausalIntervention, validate_circuits

# Initialize intervention module
intervention = CausalIntervention(
    backbone=backbone,
    saes=saes,
    device="cuda",
)

# Validate a single circuit
validation = intervention.validate_circuit(
    circuit=circuits[0],
    sequences=sequences[:100],
    n_samples=100,
)

print(f"Circuit {validation.circuit_id}:")
print(f"  Valid: {validation.is_valid}")
print(f"  Causal effect: {validation.causal_effect:.4f}")
print(f"  Faithfulness: {validation.faithfulness_score:.3f}")
print(f"  Completeness: {validation.completeness_score:.3f}")
```

### Batch Validation

```python
# Validate all circuits
validations = validate_circuits(
    backbone=backbone,
    saes=saes,
    circuits=circuits,
    sequences=sequences,
)

# Filter valid circuits
valid_circuits = [
    (c, v) for c, v in zip(circuits, validations)
    if v.is_valid
]

print(f"{len(valid_circuits)} / {len(circuits)} circuits are valid")
```

## Intervention Types

### Feature Ablation

Remove specific features and measure the effect:

```python
# Ablate features and measure effect
result = intervention.ablate_features(
    sequences=test_sequences,
    layer=12,
    features=[42, 128, 256],  # Feature indices
    method="zero",  # "zero", "mean", or "resample"
)

print(f"Ablation effect: {result.effect_size:.4f}")
print(f"KL divergence: {result.kl_divergence:.4f}")
```

### Activation Patching

Patch activations from one sequence to another:

```python
# Patch from source to target
result = intervention.patch_activations(
    source_sequences=enhancer_sequences,
    target_sequences=background_sequences,
    layer=12,
    features=[42, 128],  # Patch specific features
)

print(f"Patching effect: {result.effect_size:.4f}")
```

### Feature Steering

Steer activations along a feature direction:

```python
# Steer along feature 42
result = intervention.steer_feature(
    sequences=test_sequences,
    layer=12,
    feature=42,
    strength=2.0,  # Steering multiplier
)

print(f"Steering effect: {result.effect_size:.4f}")
```

## Analyzing Circuit Biology

### Connect Circuits to Grammar

```python
from genomecircuits.circuits.grammar import GrammarTester

# Test if circuit features respect grammar rules
grammar_tester = GrammarTester(sae=saes[12])

# Test spacing sensitivity for a circuit input feature
spacing_result = grammar_tester.spacing_sensitivity(
    motif_a="GATA",
    motif_b="TAL1",
    feature_idx=circuits[0].input_features[0],
)

print(f"Spacing sensitivity: {spacing_result}")
```

### Connect Circuits to Biological Signals

```python
from genomecircuits.alignment.multimodal import MultiModalAligner

# Check if circuit features predict ATAC-seq
aligner = MultiModalAligner(sae=saes[12], device="cuda")

# Get circuit feature activations
circuit_features = circuits[0].input_features + circuits[0].output_features

# Train probe on circuit features only
# (Filter activations to circuit features first)
```

## Saving and Loading Circuits

```python
import json

# Save circuits
circuit_data = [c.to_dict() for c in circuits]
with open("outputs/circuits.json", "w") as f:
    json.dump(circuit_data, f, indent=2)

# Save validation results
validation_data = [
    {
        "circuit_id": v.circuit_id,
        "is_valid": v.is_valid,
        "causal_effect": v.causal_effect,
        "faithfulness": v.faithfulness_score,
    }
    for v in validations
]
with open("outputs/circuit_validations.json", "w") as f:
    json.dump(validation_data, f, indent=2)
```

## Best Practices

### 1. Use Multiple Discovery Methods

Combine correlation and attention-based discovery:

```python
# Correlation-based (fast, broad)
corr_edges = discovery.discover_correlation_circuits(features)

# Attention-based (slow, detailed)
attn_edges = discovery.discover_attention_circuits(sequences[:500], 6, 18)

# Combine
all_edges = corr_edges + attn_edges
circuits = discovery.build_circuits(all_edges)
```

### 2. Validate Before Interpretation

Always validate circuits before biological interpretation:

```python
# Filter to validated circuits
validated = [c for c, v in zip(circuits, validations) if v.is_valid]

# Only interpret validated circuits
for circuit in validated:
    # ... analyze circuit biology
```

### 3. Consider Circuit Depth

- **Shallow circuits** (2 layers): Direct feature relationships
- **Deep circuits** (3+ layers): Complex multi-step processing

```python
# Separate by depth
shallow = [c for c in circuits if len(c.edges) <= 2]
deep = [c for c in circuits if len(c.edges) > 2]
```

### 4. Check Feature Quality

Ensure circuit features aren't dead neurons:

```python
# Check feature activity
for circuit in circuits:
    for edge in circuit.edges:
        feat_freq = features[edge.source_layer][:, edge.source_feature].mean()
        if feat_freq < 0.001:
            print(f"Warning: Low-activity feature {edge.source_feature}")
```

## Troubleshooting

### No Circuits Discovered

1. Lower `correlation_threshold` (try 0.2)
2. Increase `top_k` edges
3. Check SAE quality (dead neurons?)
4. Use more diverse sequences

### Circuits Don't Validate

1. Check sequence diversity
2. Increase `n_samples` for validation
3. Try different ablation methods
4. Verify SAE reconstruction quality

### Memory Issues

1. Reduce `sample_size` for correlations
2. Process in smaller batches
3. Use CPU for correlation computation

## Next Steps

After discovering circuits:

1. **Analyze grammar**: Use `GrammarTester` to understand motif interactions
2. **Align with biology**: Use `MultiModalAligner` to connect to ATAC/ChIP signals
3. **Generate explanations**: Use `ExplainerAgent` for biological interpretation

See the [Multi-Modal Alignment Tutorial](alignment.md) for the next steps.
