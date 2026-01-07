# Release Notes

## Version 0.1.0 - Initial Release (2026-01-06)

We're excited to announce the initial release of **GenomeCircuits** - a Python library for circuit-level, multi-modal interpretability of genomic language models!

### Overview

GenomeCircuits enables mechanistic understanding of DNA language models by:
- Extracting interpretable features with Sparse Autoencoders
- Discovering regulatory circuits through attention analysis
- Grounding features in biological signals (ATAC-seq, ChIP-seq, expression)
- Generating biological explanations with LLM agents

### Key Features

#### 🧬 DNA Language Model Support
- **Nucleotide Transformer** (500M, 2.5B parameters)
- **DNABERT-2** (117M parameters)
- Unified interface with activation hooks at any layer/component
- Efficient batched inference with memory management

#### 🔍 Sparse Autoencoder Training
- TopK and L1 sparsity methods
- Dead neuron resampling
- Activation caching for efficient training
- Feature statistics and quality metrics
- Support for 8-32x expansion factors

#### 🔗 Circuit Discovery
- Correlation-based circuit detection
- Attention-mediated pathway discovery
- Causal intervention validation (ablation, patching, steering)
- Circuit faithfulness scoring

#### 🧪 Multi-Modal Alignment
- ATAC-seq chromatin accessibility probes
- ChIP-seq transcription factor binding probes
- Gene expression prediction
- Linear, MLP, and Attention probe architectures
- Feature importance ranking

#### 📊 Motif Analysis
- K-mer enrichment analysis
- Position weight matrix (PWM) extraction
- Sequence logo generation
- JASPAR/HOCOMOCO motif database matching
- Information content calculation

#### 🤖 LLM-Powered Explanations
- Automated feature interpretation
- Circuit function analysis
- Hypothesis generation
- Support for OpenAI, Anthropic, and Ollama backends

### Installation

```bash
git clone https://github.com/genomecircuits/genomecircuits.git
cd genomecircuits
pip install -e .
```

See [Installation Guide](docs/installation.md) for detailed instructions.

### Quick Start

```python
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import train_sae_on_activations

# Load DNA language model
backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-500m-1000g")

# Extract activations
with backbone.hooks_context([12], ["residual"]):
    output = backbone.forward(sequences=["ATCG..." * 100])
    activations = backbone._hook_activations["layer_12_residual"]

# Train SAE
sae, state = train_sae_on_activations(
    activations=activations,
    sae_config={"expansion_factor": 8, "sparsity_type": "topk", "k": 48},
    num_epochs=10,
)
```

See `notebooks/quickstart.ipynb` for a complete 5-minute demo.

### Documentation

#### Tutorials
- [SAE Training](docs/tutorials/train_sae.md) - Train Sparse Autoencoders
- [Circuit Discovery](docs/tutorials/discover_circuits.md) - Find feature pathways
- [Multi-Modal Alignment](docs/tutorials/alignment.md) - Link features to biology
- [Feature Explanation](docs/tutorials/explain_features.md) - Generate interpretations

#### Data Setup
- [Benchmark Setup](docs/data/benchmark_setup.md) - K562/GM12878/HepG2 data
- [ENCODE Downloads](docs/data/encode_download.md) - Download ATAC/ChIP data

#### Notebooks
- `notebooks/quickstart.ipynb` - 5-minute demo
- `notebooks/K562_analysis.ipynb` - Complete K562 analysis pipeline

#### Reference
- [Architecture](docs/architecture.md) - System design and components
- [Installation](docs/installation.md) - Detailed setup guide

### Benchmarks (K562 Cell Line)

**Target Performance Metrics:**

| Metric | Target | Status |
|--------|--------|--------|
| SAE Reconstruction Loss | < 0.1 | Validation pending |
| SAE L0 Sparsity | 30-80 | Validation pending |
| Dead Neurons | < 10% | Validation pending |
| ATAC-seq Probe AUROC | > 0.75 | Validation pending |
| ChIP-seq Probe AUROC | > 0.70 | Validation pending |
| Motif Recovery Rate | > 80% | Validation pending |

*Note: Benchmark validation on real K562 data is in progress. Results will be updated in subsequent releases.*

### Project Structure

```
genomecircuits/
├── genomecircuits/          # Main package
│   ├── models/             # Backbone, SAE, probes
│   ├── circuits/           # Discovery, grammar, interventions
│   ├── alignment/          # Multi-modal, motif analysis
│   ├── agents/             # LLM explainer
│   ├── data/               # Data loaders, benchmarks
│   └── utils/              # Metrics, visualization
├── scripts/                # Training and evaluation scripts
├── tests/                  # Test suite (400+ tests)
├── notebooks/              # Jupyter tutorials
├── docs/                   # Documentation
└── configs/                # Configuration files
```

### Technical Specifications

**Dependencies:**
- Python >= 3.9
- PyTorch >= 2.0
- transformers >= 4.35.0
- einops >= 0.7.0
- numpy, pandas, scipy, scikit-learn
- biopython >= 1.81

**Hardware Requirements:**
- CPU: Modern multi-core processor
- RAM: 16GB minimum, 32GB+ recommended
- GPU: NVIDIA GPU with 8GB+ VRAM (recommended)
- Storage: 15-20GB for benchmark data

### Known Limitations

1. **Model Support**: Currently supports HuggingFace transformer models only
2. **Species**: Validated on human (hg38) data; other species untested
3. **Sequence Length**: Optimal for 512-2048 bp sequences
4. **LLM Explanations**: Requires API keys for OpenAI/Anthropic (or local Ollama)

### Roadmap (v0.2.0)

Planned features for the next release:
- Pre-trained SAE weights for common models/layers
- Cross-species support (mouse, fly, etc.)
- Additional DNA language models (Enformer, HyenaDNA)
- Web interface for interactive exploration
- Integration with Scanpy/ArchR
- Performance optimizations (multi-GPU, faster inference)

### Breaking Changes

N/A (initial release)

### Bug Fixes

N/A (initial release)

### Contributors

This release was made possible by the GenomeCircuits development team.

### License

GenomeCircuits is released under the MIT License. See [LICENSE](LICENSE) for details.

### Citation

If you use GenomeCircuits in your research, please cite:

```bibtex
@software{genomecircuits2026,
  title={GenomeCircuits: Circuit-Level Interpretability for Genomic Language Models},
  author={GenomeCircuits Team},
  year={2026},
  version={0.1.0},
  url={https://github.com/genomecircuits/genomecircuits}
}
```

### Getting Help

- **Documentation**: https://genomecircuits.readthedocs.io
- **Issues**: https://github.com/genomecircuits/genomecircuits/issues
- **Discussions**: https://github.com/genomecircuits/genomecircuits/discussions

### Acknowledgments

GenomeCircuits builds on ideas from:
- [Sparse Autoencoders for LLM Interpretability](https://transformer-circuits.pub/)
- [Nucleotide Transformer](https://github.com/instadeepai/nucleotide-transformer)
- [DNABERT-2](https://github.com/MAGICS-LAB/DNABERT_2)
- [ENCODE Project](https://www.encodeproject.org/)

---

**Full Changelog**: https://github.com/genomecircuits/genomecircuits/commits/v0.1.0
