# GenomeCircuits API Documentation

Welcome to the GenomeCircuits API documentation!

## Quick Links

- **[Complete API Reference](reference.md)** - Full documentation of all classes and functions

## Documentation by Module

### Core Components
- [Configuration](reference.md#configuration) - Config management
- [Models](reference.md#models) - Backbone, SAE, caching, training
- [Circuits](reference.md#circuits) - Circuit discovery and validation
- [Data](reference.md#data) - Data loading and benchmarks
- [Alignment](reference.md#alignment) - Multi-modal alignment and motifs
- [Agents](reference.md#agents) - LLM-based explanation generation

## Getting Started

### Basic Workflow

```python
from genomecircuits import DNABackbone, SparseAutoencoder, load_config

# 1. Load configuration
config = load_config("configs/default.yaml")

# 2. Initialize backbone model
backbone = DNABackbone(config=config.backbone)

# 3. Extract activations
sequences = ["ATCGATCG" * 100 for _ in range(1000)]
activations = backbone(sequences)

# 4. Train SAE
from genomecircuits.models.sae_trainer import SAETrainer
sae = SparseAutoencoder(config=config.sae)
trainer = SAETrainer(sae, config=config.training)
trainer.train(train_loader)

# 5. Analyze features
from genomecircuits.models.feature_stats import FeatureAnalyzer
analyzer = FeatureAnalyzer(num_features=sae.hidden_dim)
analyzer.process_batch(sae.encode(activations), sequences)

# 6. Discover circuits
from genomecircuits.circuits.discovery import CircuitDiscovery
discovery = CircuitDiscovery(sae, backbone)
circuits = discovery.discover_circuits(multi_layer_activations)

# 7. Align with biology
from genomecircuits.alignment.multimodal import MultiModalAligner
aligner = MultiModalAligner(num_features=sae.hidden_dim)
aligner.add_signal("ATAC", atac_values)
alignment = aligner.compute_alignment(latents)

# 8. Generate explanations
from genomecircuits.agents.explainer import ExplainerAgent
agent = ExplainerAgent(api_key="...", model="gpt-4")
explanation = agent.explain_feature(stats, motif)
```

## Module Organization

```
genomecircuits/
├── config.py                  # Configuration management
├── models/
│   ├── backbone.py            # DNABackbone - wrap genomic LMs
│   ├── cache.py               # ActivationCache - efficient caching
│   ├── sae.py                 # SparseAutoencoder - feature extraction
│   ├── sae_trainer.py         # SAETrainer - training loop
│   ├── feature_stats.py       # FeatureAnalyzer - statistics
│   ├── probes.py              # Linear/MLP probes
│   └── multigpu.py            # Multi-GPU utilities
├── circuits/
│   ├── discovery.py           # Circuit discovery
│   ├── grammar.py             # Grammar testing
│   └── interventions.py       # Causal interventions
├── data/
│   ├── loaders.py             # FASTA/BED loaders
│   └── benchmarks.py          # Benchmark datasets
├── alignment/
│   ├── multimodal.py          # Multi-modal alignment
│   └── motif.py               # Motif extraction
└── agents/
    ├── explainer.py           # LLM explanation agent
    ├── prompts.py             # Prompt templates
    └── reports.py             # Report generation
```

## Key Concepts

### Sparse Autoencoders (SAEs)

SAEs extract interpretable features from dense neural network representations:

- **Input**: Dense activations from genomic language model (e.g., 1024-dim)
- **Output**: Sparse feature activations (e.g., 16384-dim, only ~64 active)
- **Sparsity**: TopK (keep top k) or L1 (penalty-based)
- **Goal**: Each feature should correspond to an interpretable genomic pattern

### Circuits

Circuits are pathways of information flow through features:

- **Edges**: feature₁ → attention → feature₂
- **Discovery**: Correlation-based or gradient-based
- **Validation**: Causal interventions (ablation, clamping)

### Multi-Modal Alignment

Connect features to biological assays:

- **ATAC-seq**: Chromatin accessibility
- **ChIP-seq**: Transcription factor binding
- **RNA-seq**: Gene expression
- **Method**: Correlate feature activations with assay signals

### Motif Analysis

Extract sequence motifs from highly-activating sequences:

- **PWM**: Position weight matrix
- **Consensus**: Most likely sequence
- **Information content**: Bits of information per position
- **Matching**: Compare to JASPAR database of known TF motifs

## Command-Line Usage

GenomeCircuits provides several CLI scripts:

```bash
# Train SAE
python scripts/train_sae.py --sequences data/seqs.fa --layers 12

# Download ENCODE data
python scripts/download_encode.py --cell-line K562 --reference

# Build benchmarks
python scripts/build_benchmark.py --cell-line K562

# Run full pipeline
python scripts/run_pipeline.py --demo

# Evaluate SAE
python scripts/evaluate_sae.py --sae-path outputs/sae.pt

# Profile performance
python scripts/profile_performance.py --profile all
```

## Additional Resources

- [Installation Guide](../installation.md)
- [Architecture Overview](../architecture.md)
- [Tutorials](../tutorials/)
  - [Training SAEs](../tutorials/train_sae.md)
  - [Discovering Circuits](../tutorials/discover_circuits.md)
  - [Multi-Modal Alignment](../tutorials/alignment.md)
  - [Generating Explanations](../tutorials/explain_features.md)
- [Data Guide](../data/)
  - [Benchmark Setup](../data/benchmark_setup.md)
  - [ENCODE Download](../data/encode_download.md)
- [FAQ](../FAQ.md)
- [Notebooks](../../notebooks/)
  - [Quickstart](../../notebooks/quickstart.ipynb)
  - [K562 Analysis](../../notebooks/K562_analysis.ipynb)

## Need Help?

- Check the [FAQ](../FAQ.md) for common questions
- See [tutorials](../tutorials/) for step-by-step guides
- Run notebooks for interactive examples
- Open an issue on GitHub for bugs or feature requests

---

**Version:** 0.1.0
**Last Updated:** 2026-01-07
