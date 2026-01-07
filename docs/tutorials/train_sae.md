# Training Sparse Autoencoders (SAEs)

This tutorial covers training Sparse Autoencoders on DNA language model activations to extract interpretable features.

## Overview

Sparse Autoencoders learn to decompose model activations into a sparse set of interpretable features. Each feature ideally corresponds to a single concept or pattern in the DNA sequence.

**Key concepts:**
- **Expansion factor**: SAE hidden dimension is typically 8-16x the input dimension
- **Sparsity**: Only ~50 features active per token (out of thousands)
- **TopK vs L1**: Two methods to enforce sparsity
- **Dead neurons**: Features that never activate (need resampling)

## Quick Start

### Using the Command-Line Script

The fastest way to train an SAE:

```bash
# Basic training on layer 12
python scripts/train_sae.py --layer 12 --epochs 10

# With custom settings
python scripts/train_sae.py \
    --layer 12 \
    --expansion 8 \
    --sparsity topk \
    --k 48 \
    --epochs 10 \
    --batch-size 2048 \
    --lr 1e-4 \
    --output-dir ./outputs/my_experiment

# With WandB logging
python scripts/train_sae.py --layer 12 --wandb --wandb-project my-project

# Using your own sequences
python scripts/train_sae.py \
    --layer 12 \
    --data-path /path/to/sequences.fasta \
    --num-sequences 50000
```

### Using the Python API

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import SAETrainer, train_sae_on_activations
from genomecircuits.models.cache import ActivationCache

# 1. Load backbone and extract activations
backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-500m-1000g")

sequences = ["ATCGATCG..." * 100]  # Your DNA sequences

# Cache activations for efficient training
cache = ActivationCache(cache_dir="./cache")
cache_keys = cache.cache_activations(
    backbone=backbone,
    sequences=sequences,
    layers=[12],
    components=["residual"],
)

activations = cache.load(cache_keys[(12, "residual")])

# 2. Train SAE
sae, state = train_sae_on_activations(
    activations=activations,
    sae_config={"expansion_factor": 8, "sparsity_type": "topk", "k": 48},
    num_epochs=10,
    batch_size=2048,
)

# 3. Save trained SAE
sae.save("./outputs/sae_layer12.pt")
```

## Step-by-Step Guide

### Step 1: Extract Activations

First, we need activations from the DNA language model:

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.cache import ActivationCache

# Load model
backbone = DNABackbone(
    model_name="InstaDeepAI/nucleotide-transformer-500m-1000g",
    device="cuda",
    dtype="float16",
)

print(f"Model: {backbone.config.model_name}")
print(f"Hidden size: {backbone.hidden_size}")
print(f"Layers: {backbone.num_layers}")

# Prepare sequences (1000+ recommended for training)
sequences = load_your_sequences()  # FASTA, BED regions, etc.

# Extract and cache activations
cache = ActivationCache(cache_dir="./activation_cache")

# Target layers: early (6), middle (12), late (18)
target_layers = [6, 12, 18]

cache_keys = cache.cache_activations(
    backbone=backbone,
    sequences=sequences,
    layers=target_layers,
    components=["residual"],  # or "mlp", "attention"
    batch_size=8,
    use_disk=True,
)

# Load activations for training
layer = 12
activations = cache.load(cache_keys[(layer, "residual")])
print(f"Activation shape: {activations.shape}")
# Shape: (num_tokens, hidden_dim) e.g., (500000, 768)
```

### Step 2: Configure the SAE

Choose your SAE architecture:

```python
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.config import SAEConfig

# Option A: Using config object
config = SAEConfig(
    input_dim=768,           # Backbone hidden size
    expansion_factor=8,      # 768 * 8 = 6144 features
    sparsity_type="topk",    # "topk" or "l1"
    k=48,                    # Active features per token
    tied_weights=False,      # Better reconstruction
    normalize_decoder=True,  # Unit-norm feature directions
)

sae = SparseAutoencoder(config)

# Option B: Direct parameters
sae = SparseAutoencoder(
    input_dim=768,
    hidden_dim=6144,
    sparsity_type="topk",
    k=48,
)

print(sae)
# SparseAutoencoder(
#   input_dim=768,
#   hidden_dim=6144,
#   expansion=8.0x,
#   sparsity=topk(k=48),
#   tied_weights=False,
#   dead_neurons=0.0%
# )
```

**Choosing hyperparameters:**

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| `expansion_factor` | 8-16x | Higher = more features, more memory |
| `sparsity_type` | "topk" | More consistent than L1 |
| `k` | 32-64 | ~0.5-1% of features active |
| `tied_weights` | False | Better reconstruction |
| `normalize_decoder` | True | Interpretable feature directions |

### Step 3: Train the SAE

```python
from genomecircuits.models.sae_trainer import SAETrainer
from torch.utils.data import DataLoader, TensorDataset

# Create data loader
dataset = TensorDataset(activations)
train_loader = DataLoader(
    dataset,
    batch_size=2048,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
)

# Create trainer
trainer = SAETrainer(
    sae=sae,
    learning_rate=1e-4,
    batch_size=2048,
    num_epochs=10,
    warmup_steps=1000,
    grad_clip=1.0,
    output_dir="./outputs",
    device="cuda",
    use_wandb=False,  # Set True for logging
)

# Train
state = trainer.train(train_loader)

print(f"Final loss: {state.best_loss:.4f}")
```

**Training tips:**
- Start with 5-10 epochs, check if loss plateaued
- Watch for dead neurons (>10% is concerning)
- L0 sparsity should be close to your target k
- Reconstruction loss should decrease steadily

### Step 4: Analyze Features

After training, analyze what the SAE learned:

```python
from genomecircuits.models.feature_stats import analyze_features, FeatureAnalyzer

# Quick analysis
feature_stats, global_stats = analyze_features(
    sae=sae,
    activations=activations[:10000],
    sequences=sequences[:10000],
    device="cuda",
)

print(f"Total features: {global_stats.total_features}")
print(f"Dead features: {global_stats.dead_features} ({global_stats.dead_feature_fraction:.1%})")
print(f"Mean L0 sparsity: {global_stats.mean_l0_sparsity:.1f}")

# Examine individual features
for i, stats in enumerate(feature_stats[:10]):
    print(f"\nFeature {stats.feature_idx}:")
    print(f"  Activation frequency: {stats.activation_frequency:.4f}")
    print(f"  Mean activation: {stats.mean_activation:.4f}")
    print(f"  Top k-mers: {list(stats.kmer_counts.keys())[:5]}")
```

### Step 5: Use the Trained SAE

```python
# Load trained SAE
sae = SparseAutoencoder.load("./outputs/sae_layer12.pt")

# Get features for new sequences
new_activations = backbone.get_activations(
    sequences=["ATCGATCG..."],
    layers=[12],
    components=["residual"],
)

features = sae.get_feature_activations(new_activations["layer_12_residual"])
print(f"Feature activations shape: {features.shape}")

# Find active features
active_features = (features > 0).sum(dim=-1)
print(f"Active features per token: {active_features.float().mean():.1f}")
```

## Training Multiple Layers

For comprehensive interpretability, train SAEs on multiple layers:

```python
# Train SAEs on early, mid, and late layers
layers = [6, 12, 18]
saes = {}

for layer in layers:
    print(f"\nTraining SAE for layer {layer}")

    # Load cached activations
    activations = cache.load(cache_keys[(layer, "residual")])

    # Train
    sae, state = train_sae_on_activations(
        activations=activations,
        num_epochs=10,
        output_dir=f"./outputs/layer_{layer}",
    )

    saes[layer] = sae
    sae.save(f"./outputs/sae_layer{layer}.pt")
```

## Troubleshooting

### High Dead Neuron Fraction (>10%)

Dead neurons never activate. Solutions:
1. Decrease sparsity (increase k for topk)
2. Increase learning rate slightly
3. Enable periodic resampling (automatic in trainer)

```python
# Manual resampling
sae.reset_dead_neurons(threshold=0.01)
```

### Loss Not Decreasing

1. Check learning rate (try 1e-4 to 5e-4)
2. Ensure activations are properly normalized
3. Increase warmup steps
4. Check for NaN values in activations

### Out of Memory

1. Reduce batch size
2. Use float16 for backbone
3. Cache activations to disk instead of RAM
4. Use gradient checkpointing

```python
# Memory-efficient caching
cache = ActivationCache(cache_dir="./cache")
cache.cache_activations(
    backbone=backbone,
    sequences=sequences,
    use_disk=True,  # Save to disk
    batch_size=4,   # Smaller batches
)
```

## Configuration Reference

### SAE Config

```python
SAEConfig(
    input_dim=768,        # Must match backbone hidden_size
    expansion_factor=8,   # hidden_dim = input_dim * expansion_factor
    hidden_dim=None,      # Override expansion_factor
    sparsity_type="topk", # "topk" or "l1"
    k=48,                 # For topk: number of active features
    l1_coef=1e-3,         # For l1: penalty coefficient
    tied_weights=False,   # Tie encoder/decoder
    normalize_decoder=True,
)
```

### Trainer Config

```python
SAETrainerConfig(
    learning_rate=1e-4,
    batch_size=2048,
    num_epochs=10,
    warmup_steps=1000,
    weight_decay=0.0,
    grad_clip=1.0,
    log_interval=100,
    eval_interval=1000,
    save_interval=5000,
    use_wandb=True,
    wandb_project="genomecircuits-sae",
)
```

## Next Steps

After training your SAE:

1. **Analyze features**: Use `FeatureAnalyzer` to understand what each feature detects
2. **Discover circuits**: Use `CircuitDiscovery` to find feature interactions
3. **Test grammar**: Use `GrammarTester` to validate biological patterns
4. **Generate explanations**: Use the explanation agent for biological hypotheses

See the [Circuit Discovery Tutorial](discover_circuits.md) for the next steps.
