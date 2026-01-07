# Frequently Asked Questions (FAQ)

## General Questions

### What is GenomeCircuits?

GenomeCircuits is a Python library for mechanistic interpretability of DNA language models. It helps researchers understand how genomic language models encode regulatory information by extracting interpretable features, discovering circuits, and grounding them in biological signals.

### Who should use GenomeCircuits?

GenomeCircuits is designed for:
- Computational biologists studying gene regulation
- ML researchers working on genomic models
- Bioinformaticians analyzing ATAC/ChIP-seq data
- Anyone interested in interpretable AI for genomics

### What makes GenomeCircuits different from other interpretability tools?

GenomeCircuits is the first tool to apply **circuit-level** interpretability (from LLM research) to genomic language models. Unlike motif-finding tools, it reveals:
- How features interact through attention mechanisms
- Regulatory grammar (motif spacing, orientation, ordering)
- Multi-layer processing pathways
- Connections to functional genomic data

## Installation & Setup

### What are the system requirements?

**Minimum:**
- Python 3.9+
- 16GB RAM
- 15GB storage
- CPU-only (slow)

**Recommended:**
- Python 3.9-3.11
- 32GB+ RAM
- NVIDIA GPU with 8GB+ VRAM
- 20GB storage

### How do I install GenomeCircuits?

```bash
git clone https://github.com/genomecircuits/genomecircuits.git
cd genomecircuits
pip install -e .
```

See [Installation Guide](installation.md) for details.

### Do I need a GPU?

A GPU is **highly recommended** but not strictly required:
- **Training SAEs**: GPU strongly recommended (10-100x faster)
- **Inference**: Can run on CPU with `dtype="float32"` (slower)
- **Small experiments**: CPU is okay for <1000 sequences

### Which Python version should I use?

Python **3.9, 3.10, or 3.11** are supported. Python 3.12+ may have dependency conflicts.

### Installation fails with CUDA errors. What should I do?

1. Check CUDA version: `nvcc --version`
2. Install matching PyTorch:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   ```
3. If still failing, install CPU-only version:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

## Using GenomeCircuits

### What DNA language models are supported?

Currently supported:
- **Nucleotide Transformer** (500M, 2.5B)
- **DNABERT-2** (117M)

Models must be HuggingFace transformers. Custom models may work if they follow the transformer architecture.

### What sequence length should I use?

**Recommended: 512-2048 bp**

- Too short (<200 bp): Limited context for regulatory elements
- Too long (>4kb): Memory issues, diluted signal
- Optimal: 1kb-2kb centered on features of interest

### How long does SAE training take?

Depends on dataset size and hardware:

| Dataset | GPU | Time |
|---------|-----|------|
| 10K sequences | RTX 3090 | ~10 minutes |
| 100K sequences | RTX 3090 | ~1-2 hours |
| 1M sequences | A100 | ~6-12 hours |

Use smaller datasets for quick experiments.

### How many features should my SAE have?

Use **expansion factor 4-16x**:

| Model Hidden Size | Expansion | SAE Features |
|-------------------|-----------|--------------|
| 768 (NT-500M) | 8x | 6,144 |
| 768 (DNABERT-2) | 16x | 12,288 |
| 1280 (NT-2.5B) | 8x | 10,240 |

Start with 8x for most applications.

### What sparsity type should I use?

**TopK is recommended** for most use cases:

| Method | Pros | Cons | When to Use |
|--------|------|------|-------------|
| **TopK** | Consistent sparsity, interpretable | Less flexible | Default choice |
| **L1** | Adaptive sparsity | Variable feature counts | Research/advanced |

Use TopK with k=32-64 for 8x expansion.

### My SAE has high dead neuron fraction (>10%). What should I do?

1. **Decrease sparsity**: Increase k for TopK or decrease l1_coef
2. **Increase learning rate**: Try 2e-4 instead of 1e-4
3. **Longer training**: Dead neurons may activate later
4. **Check data**: Ensure diverse, high-quality sequences

### How do I know if my SAE is good quality?

Check these metrics:

| Metric | Good | Acceptable | Poor |
|--------|------|------------|------|
| Reconstruction loss | < 0.05 | 0.05-0.15 | > 0.15 |
| L0 sparsity | 30-80 | 20-100 | < 20 or > 150 |
| Dead neurons | < 5% | 5-10% | > 10% |
| Explained variance | > 0.9 | 0.8-0.9 | < 0.8 |

## Biological Applications

### What biological signals can I use?

Supported out-of-the-box:
- **ATAC-seq**: Chromatin accessibility (binary or signal)
- **ChIP-seq**: Transcription factor binding (binary peaks)
- **Gene expression**: RNA-seq, microarray (continuous values)

Custom signals can be added with minimal code.

### Where do I get benchmark data?

Use ENCODE:
1. Follow [ENCODE Download Guide](data/encode_download.md)
2. Or use our script:
   ```bash
   python scripts/download_encode.py --cell-line K562
   ```

We provide curated datasets for K562, GM12878, and HepG2.

### What AUROC should I expect for probes?

**Realistic targets:**

| Task | Good | Excellent |
|------|------|-----------|
| ATAC-seq | 0.75-0.85 | > 0.85 |
| ChIP-seq (strong TF) | 0.70-0.80 | > 0.80 |
| ChIP-seq (weak TF) | 0.60-0.70 | > 0.70 |
| Expression | R² > 0.3 | R² > 0.5 |

Lower values may indicate:
- Poor SAE quality
- Misaligned data
- Insufficient training data

### How do I interpret features biologically?

1. **Motif analysis**: Check k-mer enrichment and consensus
2. **Multi-modal alignment**: See which signals correlate
3. **LLM explanation**: Use ExplainerAgent for hypotheses
4. **Known databases**: Match against JASPAR/HOCOMOCO

Features with high information content (>5 bits) and clear motif matches are most interpretable.

### Can I use GenomeCircuits for non-human species?

**Yes, but untested.** You'll need:
1. DNA language model trained on your species
2. Reference genome (FASTA)
3. Functional genomic data (ATAC/ChIP)

The code should work, but hyperparameters may need tuning.

## Circuits & Interpretability

### What is a circuit?

A **circuit** is a pathway connecting features across layers through attention:

```
Feature A (layer 6) → Attention Heads → Feature B (layer 12)
```

Circuits reveal how the model routes information about regulatory elements.

### How many layers do I need SAEs for?

Minimum: **3 layers** (early, middle, late)
- Example: layers 6, 12, 18 for 24-layer model

More layers = better circuit coverage, but higher compute cost.

### How do I validate a discovered circuit?

Use **causal interventions**:

1. **Ablation**: Remove circuit features → measure effect
2. **Patching**: Replace activations → test information flow
3. **Faithfulness**: Compare circuit effect to full model

Valid circuits have faithfulness > 0.5.

## LLM Explanations

### Do I need an LLM API key?

**Optional but recommended:**

- **OpenAI/Anthropic**: Best explanations, requires API key
- **Ollama**: Free, local, lower quality
- **No LLM**: Can still use all other features

Set API key:
```bash
export OPENAI_API_KEY="sk-..."
```

### How much do LLM explanations cost?

Approximate costs (per 100 features):

| Model | Cost |
|-------|------|
| GPT-4 | $6-12 |
| GPT-4o | $1-2 |
| GPT-3.5 | $0.20 |
| Claude Opus | $6-12 |
| Ollama | Free |

Use GPT-3.5 or Ollama for large-scale analysis.

### How accurate are LLM explanations?

LLM explanations are **hypotheses, not ground truth**. Always:
1. Check confidence scores
2. Validate with known biology
3. Test predictions experimentally

High-confidence explanations (with clear motif matches) are usually accurate.

## Performance & Optimization

### GenomeCircuits is slow. How can I speed it up?

1. **Use GPU**: 10-100x faster than CPU
2. **Use float16**: 2x memory, 1.5-2x speed
3. **Batch processing**: Process multiple sequences together
4. **Cache activations**: Save to disk, reuse for multiple experiments
5. **Smaller models**: NT-500M instead of NT-2.5B

### I'm running out of memory. What should I do?

1. **Reduce batch size**: Try 4-8 instead of 32
2. **Use float16**: `dtype="float16"` in BackboneConfig
3. **Cache to disk**: `use_disk=True` in ActivationCache
4. **Process in chunks**: Don't load all sequences at once
5. **Smaller expansion**: Use 4x instead of 16x for SAE

### Can I use multiple GPUs?

**Not yet.** Multi-GPU support (DataParallel/DDP) is planned for v0.2.0.

Current workaround: Run separate experiments on different GPUs manually.

## Troubleshooting

### "CUDA out of memory" error

1. Reduce batch size
2. Use `dtype="float16"`
3. Clear cache: `torch.cuda.empty_cache()`
4. Use smaller model
5. Process fewer sequences

### Model download is very slow

1. Set cache directory:
   ```bash
   export HF_HOME=/path/to/fast/storage
   ```
2. Download manually from HuggingFace
3. Use local model path instead of model name

### Tests are failing

1. Update dependencies: `pip install -e ".[dev]" --upgrade`
2. Check CUDA setup: `python -c "import torch; print(torch.cuda.is_available())"`
3. Run specific test: `pytest tests/test_backbone.py -v`
4. Report issue on GitHub

### Feature activations are all zeros

1. Check if SAE is trained: `sae.training` should be `False`
2. Verify input shape matches: `activations.shape[-1] == sae.input_dim`
3. Check for NaN values: `torch.isnan(activations).any()`
4. Ensure sequences aren't too short

### Probes aren't learning (AUROC ~0.5)

1. **Check labels**: Ensure they're binary (0/1) for classification
2. **Balance dataset**: Too many negatives → downsample or use class weights
3. **Try MLP probe**: More expressive than linear
4. **Increase epochs**: May need 30-50 instead of 20
5. **Check data alignment**: Sequences must match labels exactly

## Best Practices

### How should I organize my experiments?

Recommended structure:
```
experiments/
├── K562_layer12/
│   ├── config.yaml
│   ├── sae.pt
│   ├── features/
│   ├── circuits/
│   └── results.json
├── K562_layer18/
└── GM12878_layer12/
```

### Should I train SAEs on all layers?

**No.** Focus on:
- **Layer 6-8**: Early features (basic motifs)
- **Layer 12-15**: Middle features (motif combinations)
- **Layer 18-20**: Late features (complex patterns)

Training all 24 layers is rarely necessary.

### How do I cite GenomeCircuits?

```bibtex
@software{genomecircuits2026,
  title={GenomeCircuits: Circuit-Level Interpretability for Genomic Language Models},
  author={GenomeCircuits Team},
  year={2026},
  version={0.1.0},
  url={https://github.com/genomecircuits/genomecircuits}
}
```

## Getting Help

### Where can I get more help?

- **Documentation**: Read [tutorials](tutorials/) and [architecture](architecture.md)
- **Examples**: Check `notebooks/` for working examples
- **Issues**: https://github.com/genomecircuits/genomecircuits/issues
- **Discussions**: https://github.com/genomecircuits/genomecircuits/discussions

### How do I report a bug?

1. Check if it's a known issue
2. Create minimal reproducible example
3. Include: Python version, GPU, error message
4. Submit to GitHub Issues

### Can I contribute?

Yes! We welcome:
- Bug fixes
- New features
- Documentation improvements
- Tutorial notebooks
- Benchmark datasets

See CONTRIBUTING.md (coming soon).

---

*Last updated: 2026-01-06 (v0.1.0)*
