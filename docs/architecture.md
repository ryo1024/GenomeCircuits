# Architecture Overview

This document describes the architecture and design principles of GenomeCircuits.

## System Overview

GenomeCircuits implements a pipeline for mechanistic interpretability of DNA language models:

```
Input Sequence (1-2kb)
        │
        ▼
┌──────────────────────┐
│  DNA Language Model  │  (Nucleotide Transformer, DNABERT-2)
│  + Activation Hooks  │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Sparse Autoencoder  │  → Feature Activations (sparse, interpretable)
└──────────────────────┘
        │
        ├──────────────────┬──────────────────┐
        ▼                  ▼                  ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│   Circuit    │  │  Multi-Modal │  │    Motif     │
│  Discovery   │  │    Probes    │  │   Analysis   │
└──────────────┘  └──────────────┘  └──────────────┘
        │                  │                  │
        └──────────────────┴──────────────────┘
                           │
                           ▼
                ┌──────────────────────┐
                │  Explanation Agent   │
                └──────────────────────┘
                           │
                           ▼
                Biological Hypotheses (JSON)
```

## Core Components

### 1. DNA Backbone (`genomecircuits/models/backbone.py`)

The `DNABackbone` class provides a unified interface for DNA language models.

**Key Features:**
- Automatic model detection (encoder structure, layer count)
- Activation hooks at any layer/component (residual, attention, MLP)
- Context manager for temporary hook registration
- Efficient batched inference with memory management

**Supported Hook Points:**
| Component | Description |
|-----------|-------------|
| `residual` | Full layer output (post-LayerNorm) |
| `attention` | Self-attention input |
| `attention_output` | Self-attention output |
| `mlp` | MLP input |
| `mlp_output` | MLP output |

**Usage Pattern:**
```python
backbone = DNABackbone(config)

# Register hooks and run inference
with backbone.hooks_context(layers=[6, 12, 18], components=["residual"]):
    output = backbone.forward(sequences=["ATCG..."])
    activations = output.hooked_activations
```

### 2. Sparse Autoencoder (`genomecircuits/models/sae.py`)

SAEs extract interpretable features from model activations.

**Architecture:**
```
Input (d_model) → Encoder → ReLU/TopK → Sparse Features (d_hidden)
                                              │
                                              ▼
Output (d_model) ← Decoder ← Sparse Features
```

**Key Hyperparameters:**
| Parameter | Default | Description |
|-----------|---------|-------------|
| `expansion_factor` | 8 | Hidden dim = input_dim × factor |
| `sparsity_type` | "topk" | "topk" or "l1" |
| `k` | 48 | Active features per token (for topk) |
| `l1_coef` | 1e-3 | L1 penalty weight |
| `tied_weights` | False | Share encoder/decoder weights |

**Design Decisions:**
- **TopK over L1**: TopK provides more consistent sparsity
- **Untied weights**: Better reconstruction at cost of 2× parameters
- **Normalized decoder**: Unit-norm decoder columns for interpretability

### 3. Circuit Discovery (`genomecircuits/circuits/discovery.py`)

Identifies feature → attention → feature pathways.

**Circuit Definition:**
A circuit connects a source feature to a target feature through attention heads:

```
Source Feature (layer L)
        │
        ▼
  Attention Head(s) (layers L to L')
        │
        ▼
Target Feature (layer L')
```

**Detection Methods:**

1. **Correlation-based** (fast):
   - Compute correlation between feature activations and attention patterns
   - Filter by threshold (default: r > 0.3)

2. **Intervention-based** (rigorous):
   - Inject/ablate source feature
   - Measure effect on target feature activation
   - Compute effect size with statistical significance

### 4. Grammar Tests (`genomecircuits/circuits/grammar.py`)

Tests whether circuits encode regulatory grammar (spacing, orientation, order).

**Test Types:**
| Test | Description | Output |
|------|-------------|--------|
| `spacing_sensitivity` | Feature activation vs motif distance | Curve |
| `orientation_sensitivity` | Forward/reverse/both strand effects | Dict |
| `order_sensitivity` | Motif ordering effects | Matrix |

**Synthetic Sequence Generation:**
```python
# Generate sequences with controlled grammar
sequence = background + motif_A + spacer(d) + motif_B
```

### 5. Multi-Modal Alignment (`genomecircuits/alignment/multimodal.py`)

Grounds features in functional genomic data.

**Probe Architecture:**
```python
# Linear probe (default)
features → Linear → sigmoid → prediction

# MLP probe (optional)
features → Linear → ReLU → Dropout → Linear → sigmoid → prediction
```

**Supported Modalities:**
| Modality | Task | Metric |
|----------|------|--------|
| ATAC-seq | Peak presence | AUROC, AUPRC |
| ChIP-seq | TF binding | AUROC, AUPRC |
| Expression | Activity level | Spearman |

### 6. Motif Analysis (`genomecircuits/alignment/motif.py`)

Extracts and characterizes motifs from feature activations.

**Analysis Pipeline:**
1. Find top-activating sequences for feature
2. Extract activation windows
3. Compute position weight matrix (PWM)
4. Generate sequence logo
5. Match against known motif databases

**Database Support:**
- JASPAR (transcription factors)
- HOCOMOCO (human/mouse TFs)

### 7. Explanation Agent (`genomecircuits/agents/explainer.py`)

LLM-powered biological interpretation.

**Input Data:**
```python
@dataclass
class FeatureReport:
    feature_idx: int
    activation_stats: Dict
    sequence_logo: SequenceLogo
    top_kmers: List[str]
    motif_matches: List[MotifMatch]
    multimodal_associations: AssociationTable
    intervention_effects: InterventionResult
    grammar_tests: GrammarReport
```

**Output Schema:**
```json
{
  "feature_name": "CTCF-like insulator element",
  "mechanistic_hypothesis": "...",
  "evidence_list": [...],
  "confidence_score": 0.85,
  "known_confounders": [...],
  "failure_modes": [...],
  "suggested_validations": [...]
}
```

## Data Flow

### Training Pipeline

```
1. Genomic Sequences
        │
        ▼
2. DNA LM Forward Pass (with hooks)
        │
        ▼
3. Activation Cache (H5 files)
        │
        ▼
4. SAE Training (batched activations)
        │
        ▼
5. Feature Statistics
```

### Analysis Pipeline

```
1. Trained SAE + Sequences
        │
        ├─────────────────────────────────┐
        ▼                                 ▼
2a. Circuit Discovery              2b. Feature Analysis
    - Correlation                      - Top sequences
    - Interventions                    - K-mer enrichment
    - Grammar tests                    - Motif matching
        │                                 │
        └─────────────────────────────────┘
                        │
                        ▼
3. Multi-Modal Alignment (probes)
                        │
                        ▼
4. Explanation Agent (LLM)
                        │
                        ▼
5. Biological Hypotheses
```

## Configuration System

GenomeCircuits uses nested dataclasses for configuration:

```
Config
├── BackboneConfig    # Model selection, device, dtype
├── SAEConfig         # Architecture, sparsity
├── SAETrainerConfig  # Learning rate, batch size
├── CircuitConfig     # Thresholds, intervention params
├── AlignmentConfig   # Probe architecture
├── AgentConfig       # LLM settings
└── DataConfig        # Paths, workers
```

Configuration can be loaded from YAML or constructed programmatically:

```python
# From YAML
config = load_config("configs/experiment.yaml")

# Programmatic
config = Config(
    backbone=BackboneConfig(model_name="..."),
    sae=SAEConfig(expansion_factor=16)
)
```

## Design Principles

1. **Modularity**: Each component is independent and testable
2. **Configuration-driven**: All hyperparameters in config, not hardcoded
3. **Memory efficiency**: Activation caching, gradient checkpointing
4. **Reproducibility**: Seed management, config serialization
5. **Extensibility**: Easy to add new models, probes, or analysis methods

## File Organization

```
genomecircuits/
├── config.py              # All configuration dataclasses
├── models/
│   ├── backbone.py        # DNA LM wrapper
│   ├── sae.py            # Sparse autoencoder
│   └── probes.py         # Multi-modal probes
├── circuits/
│   ├── discovery.py      # Circuit detection
│   ├── grammar.py        # Grammar tests
│   └── interventions.py  # Causal interventions
├── alignment/
│   ├── multimodal.py     # Feature-assay alignment
│   └── motif.py          # Motif analysis
├── agents/
│   ├── explainer.py      # LLM agent
│   └── prompts.py        # Prompt templates
├── data/
│   ├── loaders.py        # Data loading
│   └── benchmarks.py     # Benchmark datasets
└── utils/
    ├── metrics.py        # Evaluation metrics
    └── visualization.py  # Plotting
```

## Performance Considerations

### Memory Management
- Use `float16` for backbone inference
- Cache activations to disk (H5) for large datasets
- Process SAE training in batches of activations, not sequences

### Compute Optimization
- Batch sequence processing for backbone
- Vectorized SAE operations
- Parallel probe training per feature

### Typical Resource Usage

| Operation | GPU Memory | Time (1000 seqs) |
|-----------|------------|------------------|
| NT-500M forward | 4-6 GB | ~30s |
| SAE training (1 epoch) | 2-4 GB | ~5 min |
| Circuit discovery | 2-4 GB | ~10 min |
| Probe training | 1-2 GB | ~2 min/feature |
