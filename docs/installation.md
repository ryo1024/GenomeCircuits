# Installation Guide

This guide covers installation of GenomeCircuits and its dependencies.

## System Requirements

### Hardware
- **CPU**: Modern multi-core processor
- **RAM**: 16GB minimum, 32GB+ recommended for large models
- **GPU**: NVIDIA GPU with CUDA support (required for training, optional for inference)
  - Minimum: 8GB VRAM (for NT-500M with float16)
  - Recommended: 24GB+ VRAM (for larger models or batch processing)

### Software
- **Operating System**: Linux (recommended), macOS, or Windows with WSL2
- **Python**: 3.9, 3.10, or 3.11
- **CUDA**: 11.8+ (if using GPU)

## Installation Methods

### Method 1: From Source (Recommended)

This is the recommended method for development and getting the latest features.

```bash
# Clone the repository
git clone https://github.com/genomecircuits/genomecircuits.git
cd genomecircuits

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install in editable mode
pip install -e .
```

### Method 2: With All Dependencies

Install with development tools (testing, linting) and notebook support:

```bash
pip install -e ".[dev,notebooks]"
```

### Method 3: Minimal Installation

For inference-only usage with minimal dependencies:

```bash
pip install -e .
```

## Dependency Details

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.0.0 | Deep learning framework |
| transformers | >= 4.35.0 | HuggingFace model loading |
| einops | >= 0.7.0 | Tensor operations |
| numpy | >= 1.24.0 | Numerical computing |
| pandas | >= 2.0.0 | Data manipulation |
| scipy | >= 1.10.0 | Scientific computing |
| scikit-learn | >= 1.3.0 | ML utilities |
| pyyaml | >= 6.0 | Configuration files |
| tqdm | >= 4.65.0 | Progress bars |
| wandb | >= 0.15.0 | Experiment tracking |
| h5py | >= 3.9.0 | Activation caching |
| biopython | >= 1.81 | Sequence utilities |

### Development Dependencies

```bash
pip install -e ".[dev]"
```

Includes:
- pytest, pytest-cov: Testing
- black: Code formatting
- ruff: Linting
- mypy: Type checking

### Notebook Dependencies

```bash
pip install -e ".[notebooks]"
```

Includes:
- jupyter: Notebook interface
- matplotlib, seaborn: Plotting
- plotly: Interactive visualizations

## GPU Setup

### CUDA Installation

GenomeCircuits requires CUDA for GPU acceleration. Verify your CUDA installation:

```bash
nvidia-smi  # Check GPU and driver
nvcc --version  # Check CUDA compiler
```

### PyTorch with CUDA

If pip doesn't install the correct PyTorch version for your CUDA:

```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Verifying GPU Access

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

## Model Download

DNA language models are downloaded automatically from HuggingFace on first use. To pre-download:

```python
from transformers import AutoModel, AutoTokenizer

# Nucleotide Transformer 500M
model_name = "InstaDeepAI/nucleotide-transformer-500m-1000g"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
```

Model sizes:
- **NT-500M**: ~2GB download, ~4GB VRAM (float16)
- **NT-2.5B**: ~10GB download, ~20GB VRAM (float16)
- **DNABERT-2**: ~500MB download, ~1GB VRAM

## Verifying Installation

Run the test suite to verify everything is working:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=genomecircuits

# Skip GPU tests if no GPU
pytest tests/ -m "not gpu"
```

Quick sanity check:

```python
from genomecircuits.config import Config
from genomecircuits.models.backbone import DNABackbone

# Load config
config = Config()
print(f"Config loaded: {config.backbone.model_name}")

# Test backbone (requires GPU or patience on CPU)
backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-500m-1000g")
print(f"Backbone loaded: {backbone}")
```

## Troubleshooting

### CUDA Out of Memory

Reduce memory usage by:
1. Using float16: `dtype="float16"` in BackboneConfig
2. Reducing batch size
3. Using gradient checkpointing: `use_gradient_checkpointing=True`

### HuggingFace Authentication

Some models require authentication:

```bash
huggingface-cli login
```

### Import Errors

If you see import errors, ensure you're in the correct environment:

```bash
which python  # Should point to your venv
pip list | grep genomecircuits
```

### Slow Model Loading

First-time model loading downloads weights from HuggingFace. Set a cache directory:

```bash
export HF_HOME=/path/to/cache
export TRANSFORMERS_CACHE=/path/to/cache
```

## Next Steps

After installation:

1. Read the [Quick Start](../README.md#quick-start) guide
2. Explore the [Architecture](architecture.md) documentation
3. Try the tutorial notebooks in `notebooks/`
