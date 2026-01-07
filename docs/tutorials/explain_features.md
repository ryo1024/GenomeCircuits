# Feature Explanation Tutorial

This tutorial covers using the LLM-powered Explainer Agent to generate biological interpretations of SAE features and discovered circuits.

## Overview

The Explainer Agent uses large language models to:
- Interpret what biological elements features detect
- Generate functional hypotheses
- Suggest validation experiments
- Explain circuit mechanisms

**Supported LLM backends:**
- OpenAI GPT-4 / GPT-4o
- Anthropic Claude
- Local models via Ollama

## Quick Start

```python
from genomecircuits.agents.explainer import ExplainerAgent, explain_features

# Quick explanation for all features
explanations = explain_features(
    feature_stats_list=feature_stats[:10],
    model="gpt-4",
    backend="openai",
)

for exp in explanations:
    print(f"Feature {exp.feature_idx}: {exp.interpretation}")
    print(f"  Confidence: {exp.confidence}")
    print(f"  Type: {exp.regulatory_type}")
```

## Prerequisites

1. **API key** for your chosen LLM backend:
   ```bash
   export OPENAI_API_KEY="sk-..."
   # or
   export ANTHROPIC_API_KEY="..."
   ```

2. **Feature analysis results** from previous steps:
   - `FeatureStats` from SAE analysis
   - `FeatureMotif` from motif analysis (optional)
   - Alignment correlations (optional)

```python
from genomecircuits.models.feature_stats import analyze_features
from genomecircuits.alignment.motif import extract_feature_motifs

# Get feature statistics
feature_stats, global_stats = analyze_features(
    sae=sae,
    activations=activations,
    sequences=sequences,
)

# Get motif analysis
feature_motifs = extract_feature_motifs(
    sae=sae,
    activations=activations,
    sequences=sequences,
)
```

## Step-by-Step Feature Explanation

### Step 1: Initialize the Agent

```python
from genomecircuits.agents.explainer import ExplainerAgent

# OpenAI backend
agent = ExplainerAgent(
    model="gpt-4",
    backend="openai",
    temperature=0.7,
    max_tokens=2048,
)

# Anthropic backend
agent = ExplainerAgent(
    model="claude-3-opus-20240229",
    backend="anthropic",
)

# Local Ollama
agent = ExplainerAgent(
    model="llama2",
    backend="ollama",
)
```

### Step 2: Explain a Single Feature

```python
# Get feature stats and motif
stats = feature_stats[42]
motif = feature_motifs_dict.get(42)  # Optional

# Get alignment correlations (from previous tutorial)
atac_corr = atac_result.feature_alignments[42].correlation
chip_corr = chip_result.feature_alignments[42].correlation

# Generate explanation
explanation = agent.explain_feature(
    feature_stats=stats,
    feature_motif=motif,
    atac_correlation=atac_corr,
    chip_correlation=chip_corr,
    expression_correlation=0.0,
)

print(f"Feature {explanation.feature_idx}")
print(f"=" * 40)
print(f"Interpretation: {explanation.interpretation}")
print(f"Confidence: {explanation.confidence} ({explanation.confidence_reason})")
print(f"Regulatory type: {explanation.regulatory_type}")
print(f"Motif match: {explanation.known_motif_match}")
print(f"Hypothesis: {explanation.functional_hypothesis}")
print(f"Validation experiments:")
for exp in explanation.validation_experiments:
    print(f"  - {exp}")
```

### Step 3: Batch Explain Features

```python
# Explain multiple features
explanations = agent.batch_explain_features(
    feature_stats_list=feature_stats[:100],  # Top 100 features
    feature_motifs=feature_motifs_dict,  # Optional
    show_progress=True,
)

# Filter by confidence
high_confidence = [e for e in explanations if e.confidence == "high"]
print(f"High confidence explanations: {len(high_confidence)}")

# Filter by regulatory type
enhancers = [e for e in explanations if e.regulatory_type == "enhancer"]
print(f"Enhancer-like features: {len(enhancers)}")
```

### Step 4: Generate Hypotheses

Go deeper with testable hypotheses:

```python
# Generate hypothesis for a well-characterized feature
hypothesis = agent.generate_hypothesis(
    feature_explanation=explanations[0],
    feature_motif=feature_motifs_dict.get(0),
    correlated_signals={
        "ATAC": 0.45,
        "CTCF_ChIP": 0.62,
        "H3K27ac": 0.38,
    },
    biological_context="K562 leukemia cell line, enhancer regions",
)

print(f"Primary hypothesis: {hypothesis.primary_hypothesis}")
print(f"Knockout prediction: {hypothesis.knockout_prediction}")
print(f"Tissue specificity: {hypothesis.tissue_specificity}")
print(f"Disease associations: {hypothesis.disease_associations}")
print(f"Key evidence:")
for evidence in hypothesis.key_evidence:
    print(f"  - {evidence}")
```

## Explaining Circuits

### Explain a Discovered Circuit

```python
# First, get explanations for component features
feature_explanations = {
    exp.feature_idx: exp
    for exp in explanations
}

# Explain the circuit
circuit_explanation = agent.explain_circuit(
    circuit=circuits[0],
    feature_explanations=feature_explanations,
)

print(f"Circuit: {circuit_explanation.circuit_id}")
print(f"Function: {circuit_explanation.circuit_function}")
print(f"Pathway: {circuit_explanation.biological_pathway}")
print(f"Information flow: {circuit_explanation.information_flow}")
print(f"Mechanism: {circuit_explanation.regulatory_mechanism}")
print(f"Related processes: {circuit_explanation.related_processes}")
```

## Generating Reports

Generate comprehensive reports:

```python
from genomecircuits.agents.reports import FeatureReportGenerator

# Initialize report generator
reporter = FeatureReportGenerator(
    explainer=agent,
    output_dir="reports/",
)

# Generate report for top features
reporter.generate_feature_report(
    feature_stats=feature_stats[:20],
    feature_motifs=feature_motifs_dict,
    alignments=alignment_results,
    output_format="markdown",  # "markdown", "json", or "html"
)

# Generate circuit report
reporter.generate_circuit_report(
    circuits=valid_circuits,
    feature_explanations=feature_explanations,
    output_format="markdown",
)
```

## Customizing Prompts

### Using Custom System Prompts

```python
from genomecircuits.agents.prompts import EXPLAINER_SYSTEM_PROMPT

# Customize for your domain
custom_system = EXPLAINER_SYSTEM_PROMPT + """

Additionally, focus on:
- Leukemia-specific regulatory elements
- Hematopoietic transcription factors
- Enhancer-promoter interactions
"""

agent = ExplainerAgent(
    model="gpt-4",
    backend="openai",
    # Custom system prompt used internally
)
```

### Analyzing Specific Element Types

```python
from genomecircuits.agents.prompts import (
    PROMOTER_ANALYSIS_PROMPT,
    ENHANCER_ANALYSIS_PROMPT,
    SPLICE_SITE_ANALYSIS_PROMPT,
)

# Use specialized prompts for known element types
promoter_prompt = PROMOTER_ANALYSIS_PROMPT.format(
    motif="TATAAA",
    position="-30 bp",
    expression_corr=0.65,
)
```

## Confidence Calibration

The agent assigns confidence levels:

| Level | Meaning | Typical Criteria |
|-------|---------|------------------|
| **High** | Strong evidence | Clear motif match, >0.3 correlation, known TF |
| **Medium** | Reasonable interpretation | Partial motif, moderate correlation |
| **Low** | Speculative | Weak signal, no clear match |

### Filtering by Confidence

```python
# Only report high-confidence interpretations
reliable = [e for e in explanations if e.confidence == "high"]

# Include medium for exploratory analysis
exploratory = [e for e in explanations if e.confidence in ["high", "medium"]]
```

## Working with Different LLM Backends

### OpenAI

```python
# GPT-4 (best quality)
agent = ExplainerAgent(model="gpt-4", backend="openai")

# GPT-4o (faster, cheaper)
agent = ExplainerAgent(model="gpt-4o", backend="openai")

# GPT-3.5 (fastest, cheapest)
agent = ExplainerAgent(model="gpt-3.5-turbo", backend="openai")
```

### Anthropic

```python
# Claude 3 Opus (best quality)
agent = ExplainerAgent(
    model="claude-3-opus-20240229",
    backend="anthropic",
)

# Claude 3 Sonnet (balanced)
agent = ExplainerAgent(
    model="claude-3-sonnet-20240229",
    backend="anthropic",
)
```

### Local with Ollama

```python
# Install Ollama and pull a model first:
# ollama pull llama2
# ollama pull mixtral

agent = ExplainerAgent(
    model="mixtral",
    backend="ollama",
)
```

## Best Practices

### 1. Provide Rich Context

Better context = better explanations:

```python
# Include all available data
explanation = agent.explain_feature(
    feature_stats=stats,
    feature_motif=motif,  # Include motif analysis
    atac_correlation=atac_corr,  # Include all correlations
    chip_correlation=chip_corr,
    expression_correlation=expr_corr,
)
```

### 2. Validate Interpretations

Cross-check LLM outputs:

```python
# Compare LLM interpretation with motif database
if explanation.known_motif_match:
    # Verify match in JASPAR
    db_match = lookup_jaspar(explanation.known_motif_match)
    if db_match:
        print(f"Verified: {db_match.name}")
```

### 3. Use Temperature Appropriately

```python
# Lower temperature for consistent results
agent = ExplainerAgent(model="gpt-4", temperature=0.3)

# Higher temperature for creative hypotheses
hypothesis_agent = ExplainerAgent(model="gpt-4", temperature=0.8)
```

### 4. Batch for Efficiency

```python
# Don't call API for each feature individually
# Use batch methods instead
explanations = agent.batch_explain_features(feature_stats_list)
```

### 5. Cache Results

```python
import json

# Save explanations
data = [
    {
        "feature_idx": e.feature_idx,
        "interpretation": e.interpretation,
        "confidence": e.confidence,
        "regulatory_type": e.regulatory_type,
        "raw_response": e.raw_response,
    }
    for e in explanations
]

with open("explanations.json", "w") as f:
    json.dump(data, f, indent=2)
```

## Troubleshooting

### Rate Limits

```python
import time

# Add delays for rate limits
explanations = []
for stats in feature_stats:
    exp = agent.explain_feature(stats)
    explanations.append(exp)
    time.sleep(1)  # 1 second delay
```

### API Errors

The agent falls back to mock responses when API fails:

```python
# Check for mock responses
if "mock" in explanation.raw_response.lower():
    print("Warning: Using mock response - check API connection")
```

### JSON Parsing Errors

```python
# Check raw response if parsing fails
if not explanation.interpretation:
    print(f"Raw response: {explanation.raw_response}")
    # Manually extract information
```

## Cost Estimation

| Model | ~Cost per Feature | 1000 Features |
|-------|-------------------|---------------|
| GPT-4 | $0.06-0.12 | $60-120 |
| GPT-4o | $0.01-0.02 | $10-20 |
| GPT-3.5 | $0.002 | $2 |
| Claude Opus | $0.06-0.12 | $60-120 |
| Ollama | Free | Free |

## Example Output

```json
{
  "feature_idx": 42,
  "interpretation": "This feature appears to recognize a CTCF binding motif,
    a key insulator element involved in chromatin domain organization.",
  "confidence": "high",
  "confidence_reason": "Strong match to CTCF consensus (CCGCGNGGNGGCAG),
    high ChIP-seq correlation (r=0.62), and typical CTCF-associated ATAC signal.",
  "known_motif_match": "CTCF (MA0139.1)",
  "motif_similarity": 0.85,
  "functional_hypothesis": "This feature detects CTCF-bound insulator elements
    that form topologically associated domain (TAD) boundaries.",
  "validation_experiments": [
    "ChIP-seq for CTCF in target cell type",
    "Hi-C to confirm TAD boundaries at high-activation regions",
    "CRISPR deletion of predicted binding sites"
  ],
  "regulatory_type": "insulator"
}
```

## Next Steps

After generating explanations:

1. **Export reports** for publication/collaboration
2. **Design validation experiments** based on predictions
3. **Compare across cell types** to find conserved/specific features
4. **Build regulatory networks** from circuit explanations

For benchmark validation, see [Benchmark Data Guide](../data/benchmark_setup.md).
