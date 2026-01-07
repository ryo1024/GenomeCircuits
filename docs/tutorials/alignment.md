# Multi-Modal Alignment Tutorial

This tutorial covers aligning SAE features with biological signals - ATAC-seq chromatin accessibility, ChIP-seq transcription factor binding, and gene expression data.

## Overview

Multi-modal alignment answers the question: **"What biological function does this feature encode?"**

By training probes to predict biological signals from feature activations, we can:
- Ground features in measurable biology
- Discover cell-type-specific features
- Identify features that predict regulatory activity
- Generate biological hypotheses

## Quick Start

```python
from genomecircuits.alignment.multimodal import align_features_multimodal

# Align features with multiple modalities
results = align_features_multimodal(
    sae=sae,
    activations=activations,
    atac_signal=atac_labels,
    chip_labels=ctcf_labels,
)

print(f"ATAC probe AUROC: {results['atac'].probe_metrics.auroc:.3f}")
print(f"ChIP probe AUROC: {results['chip'].probe_metrics.auroc:.3f}")
```

## Prerequisites

You need:
1. **Trained SAE** (see [SAE Training Tutorial](train_sae.md))
2. **Model activations** for your sequences
3. **Biological labels** (ATAC peaks, ChIP peaks, expression levels)

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder

# Load backbone and SAE
backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-500m-1000g")
sae = SparseAutoencoder.load("outputs/sae_layer12.pt")

# Get activations for your sequences
with backbone.hooks_context([12], ["residual"]):
    _ = backbone.forward(sequences=sequences)
    activations = backbone._hook_activations["layer_12_residual"]
```

## Step-by-Step Multi-Modal Alignment

### Step 1: Initialize the Aligner

```python
from genomecircuits.alignment.multimodal import MultiModalAligner

aligner = MultiModalAligner(sae=sae, device="cuda")
```

### Step 2: Align with ATAC-seq

ATAC-seq reveals chromatin accessibility. Features that predict ATAC signal likely encode regulatory elements.

```python
import torch

# ATAC labels: 1 = accessible, 0 = not accessible
atac_labels = torch.tensor([1, 0, 1, 1, 0, ...])  # Shape: (n_sequences,)

# Align features with ATAC
atac_result = aligner.align_with_atac(
    activations=activations,
    atac_signal=atac_labels,
    train_probe=True,
    probe_type="mlp",  # "linear" or "mlp"
    probe_epochs=20,
)

print(f"ATAC Alignment Results:")
print(f"  Probe AUROC: {atac_result.probe_metrics.auroc:.3f}")
print(f"  Probe AUPRC: {atac_result.probe_metrics.auprc:.3f}")
print(f"  Max correlation: {atac_result.max_correlation:.3f}")
print(f"  Top features: {atac_result.top_features[:10]}")
```

### Step 3: Align with ChIP-seq

ChIP-seq reveals transcription factor binding. Align features with specific TFs:

```python
# ChIP labels for CTCF binding
ctcf_labels = torch.tensor([1, 0, 0, 1, 0, ...])

# Align with ChIP
chip_result = aligner.align_with_chip(
    activations=activations,
    chip_labels=ctcf_labels,
    tf_name="CTCF",
    train_probe=True,
)

print(f"CTCF ChIP Alignment:")
print(f"  Probe AUROC: {chip_result.probe_metrics.auroc:.3f}")
print(f"  Top correlated features: {chip_result.top_features[:5]}")

# Check feature correlations
for alignment in chip_result.feature_alignments[:5]:
    print(f"  Feature {alignment.feature_idx}: r={alignment.correlation:.3f}")
```

### Step 4: Align with Expression

For expression data (continuous values):

```python
# Expression values (e.g., log TPM)
expression = torch.tensor([2.3, 0.1, 5.2, ...])

# Align with expression
expr_result = aligner.align_with_expression(
    activations=activations,
    expression=expression,
    train_probe=True,
)

print(f"Expression Alignment:")
print(f"  MSE: {expr_result.probe_metrics.mse:.4f}")
print(f"  R2: {expr_result.probe_metrics.r2:.3f}")
```

### Step 5: Identify Important Features

Get features ranked by importance for each modality:

```python
# Get feature importance for ATAC
atac_importance = aligner.get_feature_importance("atac")

print("Top features for chromatin accessibility:")
for feat_idx, importance in atac_importance[:10]:
    print(f"  Feature {feat_idx}: importance={importance:.4f}")

# Get feature importance for ChIP
chip_importance = aligner.get_feature_importance("chip_CTCF")

print("\nTop features for CTCF binding:")
for feat_idx, importance in chip_importance[:10]:
    print(f"  Feature {feat_idx}: importance={importance:.4f}")
```

## Motif Analysis

Understand what sequences features detect:

```python
from genomecircuits.alignment.motif import MotifAnalyzer, extract_feature_motifs

# Initialize motif analyzer
motif_analyzer = MotifAnalyzer(sae=sae, kmer_sizes=[6, 8, 10])

# Analyze a specific feature
feature_motif = motif_analyzer.analyze_feature(
    activations=activations,
    sequences=sequences,
    feature_idx=42,  # Top ATAC-associated feature
)

print(f"Feature 42 Motif Analysis:")
print(f"  Consensus: {feature_motif.motifs[0].consensus}")
print(f"  Information content: {feature_motif.motifs[0].information_content:.2f} bits")
print(f"  Top k-mers:")
for kmer, enrichment in feature_motif.top_kmers[:5]:
    print(f"    {kmer}: {enrichment:.2f}")
```

### Compare to Known Motifs

```python
# Get PWM for the feature
pwm = feature_motif.motifs[0].pwm

# Compare to JASPAR database
matches = motif_analyzer.compare_to_jaspar(pwm)

print("Motif matches:")
for motif_name, similarity in matches[:5]:
    print(f"  {motif_name}: {similarity:.3f}")
```

### Batch Motif Analysis

```python
# Analyze top features
feature_motifs = extract_feature_motifs(
    sae=sae,
    activations=activations,
    sequences=sequences,
    max_features=100,
)

# Find features with high information content motifs
informative = [
    fm for fm in feature_motifs
    if fm.motifs and fm.motifs[0].information_content > 5.0
]

print(f"Found {len(informative)} features with informative motifs")
```

## Probe Types

GenomeCircuits provides three probe architectures:

### Linear Probe

Simple, interpretable, but limited expressivity:

```python
from genomecircuits.models.probes import LinearProbe

probe = LinearProbe(
    input_dim=sae.hidden_dim,
    output_dim=1,
    task="classification",
)
```

**Use when:**
- You want interpretable feature weights
- Data is linearly separable
- You have limited training data

### MLP Probe

More expressive, can capture non-linear relationships:

```python
from genomecircuits.models.probes import MLPProbe

probe = MLPProbe(
    input_dim=sae.hidden_dim,
    output_dim=1,
    hidden_dim=256,
    num_layers=2,
    task="classification",
    dropout=0.1,
)
```

**Use when:**
- Relationship is non-linear
- You have sufficient training data (>10K samples)
- Maximum performance is important

### Attention Probe

Best for sequence-level predictions with position importance:

```python
from genomecircuits.models.probes import AttentionProbe

probe = AttentionProbe(
    input_dim=sae.hidden_dim,
    output_dim=1,
    hidden_dim=256,
    num_heads=4,
    task="classification",
)
```

**Use when:**
- You have sequence-level (not pooled) features
- Position matters for prediction
- You want attention weights for interpretation

## Training Probes Manually

For more control over probe training:

```python
from genomecircuits.models.probes import ProbeTrainer, train_probe_on_features

# Get feature activations
features = aligner.compute_feature_activations(activations, pooling="max")

# Train probe
probe, metrics = train_probe_on_features(
    features=features,
    labels=atac_labels,
    probe_type="mlp",
    task="classification",
    hidden_dim=256,
    num_epochs=30,
    batch_size=512,
)

print(f"Probe metrics:")
print(f"  AUROC: {metrics.auroc:.3f}")
print(f"  AUPRC: {metrics.auprc:.3f}")
print(f"  Accuracy: {metrics.accuracy:.3f}")
```

### Class Imbalance

Handle imbalanced data with class weights:

```python
from genomecircuits.models.probes import ProbeTrainer

# Compute class weights
n_pos = atac_labels.sum().item()
n_neg = len(atac_labels) - n_pos
class_weights = torch.tensor([n_neg / n_pos])

# Train with weights
trainer = ProbeTrainer(probe, device="cuda")
trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    class_weights=class_weights,
)
```

## Using Predictions

After training, use probes to predict on new data:

```python
# Get new activations
new_activations = backbone.get_activations(new_sequences, ...)

# Predict ATAC accessibility
predictions = aligner.predict_modality(new_activations, modality="atac")

print(f"Predicted accessibility: {predictions[:5].squeeze()}")
```

## Combining Modalities

Analyze features that predict multiple modalities:

```python
# Find features important for both ATAC and CTCF
atac_top = set(result['atac'].top_features[:50])
chip_top = set(result['chip'].top_features[:50])

shared = atac_top & chip_top

print(f"Features predicting both ATAC and CTCF: {len(shared)}")
print(f"Shared features: {sorted(shared)[:10]}")

# These features likely encode CTCF binding sites
# (which correlate with chromatin accessibility)
```

## Visualization

### Feature-Signal Correlation Matrix

```python
import matplotlib.pyplot as plt
import numpy as np

# Compute correlations for all features
features = aligner.compute_feature_activations(activations)
correlations = aligner.compute_correlations(features.cpu(), atac_labels.cpu())

# Plot histogram
plt.figure(figsize=(10, 4))
plt.hist(correlations.numpy(), bins=50)
plt.xlabel("Correlation with ATAC signal")
plt.ylabel("Number of features")
plt.title("Feature-ATAC Correlations")
plt.savefig("atac_correlations.png")
```

### Top Feature Activations

```python
# Plot activations for top feature
top_feat = atac_result.top_features[0]

# Get feature activations
feat_acts = features[:, top_feat].cpu().numpy()
labels = atac_labels.cpu().numpy()

plt.figure(figsize=(8, 4))
plt.boxplot([feat_acts[labels == 0], feat_acts[labels == 1]],
            labels=["Non-accessible", "Accessible"])
plt.ylabel(f"Feature {top_feat} activation")
plt.title("Top ATAC-associated feature")
plt.savefig("top_feature_atac.png")
```

## Best Practices

### 1. Use Chromosome-Based Splits

Avoid data leakage with chromosome splits:

```python
# Train: chr1-17, Val: chr18-19, Test: chr20-22
train_mask = sequences_df["chrom"].isin([f"chr{i}" for i in range(1, 18)])
val_mask = sequences_df["chrom"].isin(["chr18", "chr19"])
test_mask = sequences_df["chrom"].isin(["chr20", "chr21", "chr22"])
```

### 2. Balance Your Labels

For ChIP-seq, positive examples are often rare:

```python
# Downsample negatives
n_pos = labels.sum()
neg_indices = torch.where(labels == 0)[0]
sampled_neg = neg_indices[torch.randperm(len(neg_indices))[:n_pos * 5]]
balanced_indices = torch.cat([torch.where(labels == 1)[0], sampled_neg])
```

### 3. Start with Linear Probes

Linear probes give cleaner feature attribution:

```python
# Start linear for interpretation
linear_result = aligner.align_with_atac(
    activations, atac_labels, probe_type="linear"
)

# Then MLP for maximum performance
mlp_result = aligner.align_with_atac(
    activations, atac_labels, probe_type="mlp"
)
```

### 4. Validate Across Cell Lines

Test generalization:

```python
# Train on K562
k562_result = aligner.align_with_atac(k562_activations, k562_atac)

# Test on GM12878
gm12878_preds = aligner.predict_modality(gm12878_activations, "atac")
cross_cell_auroc = compute_auroc(gm12878_preds, gm12878_atac)
```

## Troubleshooting

### Low AUROC (<0.6)

1. Check label quality
2. Ensure sufficient positive examples
3. Try MLP instead of linear probe
4. Increase training epochs
5. Verify SAE quality (check reconstruction loss)

### Overfitting

1. Add dropout (0.1-0.3)
2. Use weight decay
3. Enable early stopping
4. Get more training data

### Memory Issues

1. Pool features before training: `pooling="max"`
2. Reduce batch size
3. Train probes per-feature instead of jointly

## Next Steps

After alignment:

1. **Analyze motifs**: Use `MotifAnalyzer` to understand feature sequences
2. **Generate explanations**: Use `ExplainerAgent` for biological interpretation
3. **Validate hypotheses**: Design experiments based on predictions

See the [Explanation Agent Tutorial](explain_features.md) for biological interpretation.
