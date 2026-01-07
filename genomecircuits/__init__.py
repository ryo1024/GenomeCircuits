"""GenomeCircuits - Circuit-Level Interpretability for Genomic Language Models.

This package provides tools for:
- Extracting sparse, interpretable features from DNA language models using SAEs
- Discovering regulatory circuits (feature -> attention -> feature pathways)
- Grounding features in biological assays (ATAC-seq, ChIP-seq, expression)
- Generating automated biological hypotheses via LLM agents
"""

__version__ = "0.1.0"
__author__ = "GenomeCircuits Team"

from genomecircuits.config import Config, load_config
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.cache import ActivationCache

__all__ = [
    "Config",
    "load_config",
    "DNABackbone",
    "SparseAutoencoder",
    "ActivationCache",
]
