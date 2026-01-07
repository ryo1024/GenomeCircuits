# GenomeCircuits

**Circuit-Level, Multi-Modal Autointerpretability for Genomic Language Models**

GenomeCircuits is a Python library for mechanistic interpretability of DNA language models. It goes beyond motif discovery to reveal how genomic features interact through attention-mediated circuits, grounded in functional genomic data.

## Motivation

Current genomic language model (gLM) interpretability methods primarily recover motif-like features but stop short of explaining *mechanisms*: how motifs interact, how regulatory grammar is encoded, and how sequence representations connect to functional genomic readouts.

GenomeCircuits addresses this gap by providing:

1. **Sparse Feature Extraction** - Extract interpretable, monosemantic features using Sparse Autoencoders (SAEs)
2. **Circuit Discovery** - Identify feature → attention → feature pathways that encode regulatory grammar
3. **Multi-Modal Grounding** - Align features with ATAC-seq, ChIP-seq, and expression data
4. **Automated Explanations** - Generate biological hypotheses via LLM agents

## Features

- **DNA Backbone Wrapper**: Unified interface for Nucleotide Transformer, DNABERT-2, and other HuggingFace models with activation hooking
- **Sparse Autoencoders**: TopK and L1 sparsity, tied/untied weights, dead neuron resampling
- **Circuit Discovery**: Correlation-based detection with intervention validation
- **Grammar Testing**: Sensitivity analysis for motif spacing, orientation, and ordering
- **Multi-Modal Probes**: Linear and MLP probes for ATAC/ChIP/expression prediction
- **Motif Analysis**: K-mer enrichment, sequence logos, JASPAR/HOCOMOCO matching
- **Explanation Agent**: LLM-powered biological hypothesis generation

## Installation

### From Source (Recommended)

```bash
git clone https://github.com/genomecircuits/genomecircuits.git
cd genomecircuits
pip install -e .
```

### With Development Dependencies

```bash
pip install -e ".[dev]"
```

### With Notebook Support

```bash
pip install -e ".[notebooks]"
```

## Requirements

- Python >= 3.9
- PyTorch >= 2.0
- CUDA-capable GPU (recommended for training)

## Quick Start

### 1. Load a DNA Language Model

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.config import BackboneConfig

# Load Nucleotide Transformer
config = BackboneConfig(
    model_name="InstaDeepAI/nucleotide-transformer-500m-1000g",
    device="cuda",
    dtype="float16"
)
backbone = DNABackbone(config)

# Get sequence embeddings
sequences = ["ATCGATCGATCG" * 50, "GCTAGCTAGCTA" * 50]
embeddings = backbone.embed(sequences, pooling="mean")
```

### 2. Extract Activations with Hooks

```python
# Hook specific layers
with backbone.hooks_context(layers=[6, 12, 18], components=["residual"]):
    output = backbone.forward(sequences=sequences)
    activations = output.hooked_activations
    # activations["layer_6_residual"], etc.
```

### 3. Train a Sparse Autoencoder

```python
from genomecircuits.config import SAEConfig

sae_config = SAEConfig(
    input_dim=768,
    expansion_factor=8,
    sparsity_type="topk",
    k=48
)

# Training coming soon...
```

## Project Structure

```
genomecircuits/
├── genomecircuits/
│   ├── config.py           # Configuration dataclasses
│   ├── models/
│   │   ├── backbone.py     # DNA LM wrapper with hooks
│   │   ├── sae.py          # Sparse Autoencoder (coming soon)
│   │   └── probes.py       # Multi-modal probes (coming soon)
│   ├── circuits/
│   │   ├── discovery.py    # Circuit detection
│   │   ├── grammar.py      # Grammar tests
│   │   └── interventions.py # Causal interventions
│   ├── alignment/
│   │   ├── multimodal.py   # Feature-assay alignment
│   │   └── motif.py        # Motif analysis
│   └── agents/
│       ├── explainer.py    # LLM explanation agent
│       └── prompts.py      # Prompt templates
├── scripts/
│   └── train_sae.py        # SAE training script
├── tests/
│   ├── conftest.py         # Test fixtures
│   └── metrics.py          # Quality metrics
├── configs/
│   └── default.yaml        # Default configuration
└── notebooks/
    └── (tutorials coming soon)
```

## Configuration

GenomeCircuits uses YAML configuration files with Python dataclass backing:

```python
from genomecircuits.config import Config, load_config

# Load from file
config = load_config("configs/default.yaml")

# Or use defaults
config = Config()

# Access nested configs
print(config.backbone.model_name)
print(config.sae.expansion_factor)
```

See `genomecircuits/config.py` for all configuration options.

## Supported Models

| Model | HuggingFace ID | Hidden Size | Layers |
|-------|----------------|-------------|--------|
| Nucleotide Transformer 500M | `InstaDeepAI/nucleotide-transformer-500m-1000g` | 768 | 24 |
| Nucleotide Transformer 2.5B | `InstaDeepAI/nucleotide-transformer-2.5b-1000g` | 1280 | 32 |
| DNABERT-2 | `zhihan1996/DNABERT-2-117M` | 768 | 12 |

## Documentation

- [Installation Guide](docs/installation.md)
- [Architecture Overview](docs/architecture.md)
- [API Reference](docs/api/)
- [Tutorials](docs/tutorials/)

## Contributing

We welcome contributions! Please see our contributing guidelines (coming soon).

```bash
# Run tests
pytest tests/

# Format code
black genomecircuits/
ruff check genomecircuits/
```

## Citation

If you use GenomeCircuits in your research, please cite:

```bibtex
@software{genomecircuits2026,
  title={GenomeCircuits: Circuit-Level Interpretability for Genomic Language Models},
  author={GenomeCircuits Team},
  year={2026},
  url={https://github.com/genomecircuits/genomecircuits}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

This project builds on ideas from:
- [Sparse Autoencoders for LLM Interpretability](https://transformer-circuits.pub/)
- [Nucleotide Transformer](https://github.com/instadeepai/nucleotide-transformer)
- [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2)
