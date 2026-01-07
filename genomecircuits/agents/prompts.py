"""Prompt Templates for LLM-based Feature Explanation.

Contains structured prompts for generating biological interpretations
of SAE features using large language models.
"""

from __future__ import annotations

from typing import Optional

# System prompt for the feature explainer agent
EXPLAINER_SYSTEM_PROMPT = """You are a computational biology expert specializing in DNA sequence analysis and gene regulation. Your task is to analyze features extracted from a DNA language model and provide biological interpretations.

When analyzing features, consider:
1. **Sequence Motifs**: Known transcription factor binding sites, splice sites, regulatory elements
2. **Regulatory Elements**: Promoters, enhancers, silencers, insulators
3. **Structural Features**: DNA shape, GC content, repeat elements
4. **Functional Associations**: Chromatin accessibility, histone modifications, gene expression

Provide concise, scientifically grounded explanations. When uncertain, indicate confidence levels.
Always cite relevant biological knowledge and suggest experimental validations when appropriate."""

# Template for single feature explanation
FEATURE_EXPLANATION_TEMPLATE = """## Feature {feature_idx} Analysis

### Input Data
- **Top-activating k-mers**: {top_kmers}
- **Consensus motif**: {consensus}
- **Information content**: {information_content:.2f} bits
- **Activation frequency**: {activation_frequency:.4f}

### Associated Signals
- **ATAC-seq correlation**: {atac_correlation:.3f}
- **ChIP-seq correlation**: {chip_correlation:.3f}
- **Expression correlation**: {expression_correlation:.3f}

### Example Sequences
{example_sequences}

### Task
Based on the above information, provide:
1. **Biological Interpretation**: What biological element or function does this feature likely represent?
2. **Confidence Level**: High/Medium/Low with justification
3. **Known Motif Match**: Does this match any known motif (JASPAR, HOCOMOCO)?
4. **Functional Hypothesis**: What role might this feature play in gene regulation?
5. **Validation Suggestions**: What experiments could validate this interpretation?

Respond in JSON format:
```json
{{
  "interpretation": "...",
  "confidence": "high|medium|low",
  "confidence_reason": "...",
  "known_motif_match": "motif_name or null",
  "motif_similarity": 0.0-1.0,
  "functional_hypothesis": "...",
  "validation_experiments": ["..."],
  "regulatory_type": "promoter|enhancer|splice_site|repressor|structural|unknown"
}}
```"""

# Template for circuit explanation
CIRCUIT_EXPLANATION_TEMPLATE = """## Circuit {circuit_id} Analysis

### Circuit Structure
- **Input Features**: {input_features}
- **Output Features**: {output_features}
- **Number of Edges**: {n_edges}
- **Total Effect**: {total_effect:.3f}

### Edge Details
{edge_details}

### Feature Interpretations
{feature_interpretations}

### Task
Analyze this regulatory circuit and explain:
1. **Circuit Function**: What regulatory logic does this circuit implement?
2. **Biological Pathway**: What biological process might this represent?
3. **Information Flow**: How does information flow through the circuit?
4. **Regulatory Mechanism**: What mechanism (activation, repression, etc.) does this suggest?

Respond in JSON format:
```json
{{
  "circuit_function": "...",
  "biological_pathway": "...",
  "information_flow": "...",
  "regulatory_mechanism": "activation|repression|modulation|unknown",
  "confidence": "high|medium|low",
  "related_biological_processes": ["..."]
}}
```"""

# Template for comparative analysis
COMPARATIVE_ANALYSIS_TEMPLATE = """## Comparative Feature Analysis

### Features Being Compared
{feature_list}

### Similarities
{similarities}

### Differences
{differences}

### Task
Compare these features and explain:
1. What common biological theme connects these features?
2. How do they differ in their specific roles?
3. Do they form a coherent regulatory module?

Respond in JSON format:
```json
{{
  "common_theme": "...",
  "role_differences": ["..."],
  "forms_module": true|false,
  "module_function": "...",
  "confidence": "high|medium|low"
}}
```"""

# Template for generating hypotheses
HYPOTHESIS_GENERATION_TEMPLATE = """## Hypothesis Generation

### Feature Summary
- **Feature {feature_idx}**
- **Interpretation**: {interpretation}
- **Top motifs**: {top_motifs}
- **Correlated signals**: {correlated_signals}

### Context
{biological_context}

### Task
Generate testable biological hypotheses about this feature:
1. Primary hypothesis about the feature's function
2. Prediction for knockout/perturbation experiments
3. Expected tissue/cell-type specificity
4. Potential disease associations

Respond in JSON format:
```json
{{
  "primary_hypothesis": "...",
  "knockout_prediction": "...",
  "tissue_specificity": ["..."],
  "disease_associations": ["..."],
  "confidence": "high|medium|low",
  "key_evidence": ["..."]
}}
```"""


def format_feature_prompt(
    feature_idx: int,
    top_kmers: list[tuple[str, float]],
    consensus: str,
    information_content: float,
    activation_frequency: float,
    example_sequences: list[str],
    atac_correlation: float = 0.0,
    chip_correlation: float = 0.0,
    expression_correlation: float = 0.0,
) -> str:
    """Format prompt for feature explanation.

    Args:
        feature_idx: Feature index.
        top_kmers: List of (kmer, enrichment) tuples.
        consensus: Consensus sequence.
        information_content: PWM information content.
        activation_frequency: How often feature activates.
        example_sequences: Example sequences.
        atac_correlation: ATAC-seq correlation.
        chip_correlation: ChIP-seq correlation.
        expression_correlation: Expression correlation.

    Returns:
        Formatted prompt string.
    """
    kmer_str = ", ".join(f"{k} ({e:.2f})" for k, e in top_kmers[:10])
    seq_str = "\n".join(f"- `{seq}`" for seq in example_sequences[:5])

    return FEATURE_EXPLANATION_TEMPLATE.format(
        feature_idx=feature_idx,
        top_kmers=kmer_str,
        consensus=consensus,
        information_content=information_content,
        activation_frequency=activation_frequency,
        example_sequences=seq_str,
        atac_correlation=atac_correlation,
        chip_correlation=chip_correlation,
        expression_correlation=expression_correlation,
    )


def format_circuit_prompt(
    circuit_id: str,
    input_features: list[int],
    output_features: list[int],
    edges: list[dict],
    feature_interpretations: dict[int, str],
) -> str:
    """Format prompt for circuit explanation.

    Args:
        circuit_id: Circuit identifier.
        input_features: Input feature indices.
        output_features: Output feature indices.
        edges: List of edge dictionaries.
        feature_interpretations: Mapping of feature idx to interpretation.

    Returns:
        Formatted prompt string.
    """
    edge_str = "\n".join(
        f"- Feature {e['source']} (layer {e['source_layer']}) -> "
        f"Feature {e['target']} (layer {e['target_layer']}), "
        f"weight={e['weight']:.3f}"
        for e in edges[:10]
    )

    interp_str = "\n".join(
        f"- **Feature {idx}**: {interp}"
        for idx, interp in list(feature_interpretations.items())[:10]
    )

    return CIRCUIT_EXPLANATION_TEMPLATE.format(
        circuit_id=circuit_id,
        input_features=input_features,
        output_features=output_features,
        n_edges=len(edges),
        total_effect=sum(e.get("weight", 0) for e in edges) / max(len(edges), 1),
        edge_details=edge_str,
        feature_interpretations=interp_str,
    )


def format_hypothesis_prompt(
    feature_idx: int,
    interpretation: str,
    top_motifs: list[str],
    correlated_signals: dict[str, float],
    biological_context: str = "",
) -> str:
    """Format prompt for hypothesis generation.

    Args:
        feature_idx: Feature index.
        interpretation: Current interpretation.
        top_motifs: Top associated motifs.
        correlated_signals: Mapping of signal name to correlation.
        biological_context: Additional context.

    Returns:
        Formatted prompt string.
    """
    motif_str = ", ".join(top_motifs[:5])
    signal_str = ", ".join(
        f"{name}: {corr:.3f}"
        for name, corr in list(correlated_signals.items())[:5]
    )

    return HYPOTHESIS_GENERATION_TEMPLATE.format(
        feature_idx=feature_idx,
        interpretation=interpretation,
        top_motifs=motif_str,
        correlated_signals=signal_str,
        biological_context=biological_context or "No additional context provided.",
    )


# Specialized prompts for specific feature types
PROMOTER_ANALYSIS_PROMPT = """Analyze this potential promoter element:
- Motif: {motif}
- Position relative to TSS: {position}
- Associated expression correlation: {expression_corr}

Identify:
1. Is this a core promoter element (TATA, Inr, DPE, etc.)?
2. What transcription machinery might it recruit?
3. In what contexts is this promoter likely active?"""


ENHANCER_ANALYSIS_PROMPT = """Analyze this potential enhancer element:
- Motif: {motif}
- ATAC-seq signal: {atac_signal}
- H3K27ac correlation: {h3k27ac_corr}

Identify:
1. What transcription factors might bind here?
2. Is this a tissue-specific or constitutive enhancer?
3. What genes might this enhancer regulate?"""


SPLICE_SITE_ANALYSIS_PROMPT = """Analyze this potential splice site:
- Motif: {motif}
- Consensus match: {consensus_match}
- Position pattern: {position_pattern}

Identify:
1. Is this a 5' donor, 3' acceptor, or branch point?
2. Does this follow canonical splice site rules?
3. Might this be an alternative splice site?"""
