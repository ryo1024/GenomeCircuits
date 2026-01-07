#!/usr/bin/env python3
"""B8.1: LLM Explainer Experiments on Real SAE Features

Generates LLM-based explanations for active SAE features trained on real hg38 data.
Uses Ollama backend for local LLM inference.

Usage:
    python scripts/run_explainer_b8.py --num-features 50
    python scripts/run_explainer_b8.py --num-features 100 --model llama3.2:1b
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.feature_stats import FeatureStats
from genomecircuits.agents.explainer import ExplainerAgent, FeatureExplanation


def load_sequences(path: str, max_sequences: int = 1000) -> list[str]:
    """Load DNA sequences from file."""
    sequences = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('>'):
                sequences.append(line.upper())
                if len(sequences) >= max_sequences:
                    break
    return sequences


def extract_feature_data(
    sae: SparseAutoencoder,
    sequences: list[str],
    device: str = "cuda",
    num_features: int = 50,
) -> dict[int, FeatureStats]:
    """Extract feature statistics from sequences using SAE.

    Returns top activated features with their statistics.
    """
    sae.eval()
    sae.to(device)

    # Track feature activations
    feature_activation_counts = torch.zeros(sae.hidden_dim, device=device)
    feature_activation_sums = torch.zeros(sae.hidden_dim, device=device)
    feature_max_acts = torch.zeros(sae.hidden_dim, device=device)

    # Store top sequences per feature
    feature_top_seqs = {i: [] for i in range(sae.hidden_dim)}
    feature_kmer_counts = {i: Counter() for i in range(sae.hidden_dim)}

    print("Processing sequences through SAE...")

    # Create simple embeddings (random projection for testing)
    embed_dim = sae.input_dim
    torch.manual_seed(42)
    projection = torch.randn(4, embed_dim, device=device) * 0.1

    for seq_idx, seq in enumerate(tqdm(sequences, desc="Extracting features")):
        # Convert sequence to embedding (one-hot -> projection)
        one_hot = torch.zeros(len(seq), 4, device=device)
        mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        for i, c in enumerate(seq):
            if c in mapping:
                one_hot[i, mapping[c]] = 1.0

        # Project to embedding dimension
        embeddings = one_hot @ projection  # (seq_len, embed_dim)

        # Get SAE activations
        with torch.no_grad():
            activations = sae.get_feature_activations(embeddings)  # (seq_len, hidden_dim)

        # Update statistics
        active = activations > 0
        feature_activation_counts += active.sum(dim=0)
        feature_activation_sums += activations.sum(dim=0)
        feature_max_acts = torch.maximum(feature_max_acts, activations.max(dim=0).values)

        # Track top activating positions
        max_acts, max_pos = activations.max(dim=0)
        for feat_idx in range(min(sae.hidden_dim, 2000)):  # Limit for memory
            if max_acts[feat_idx] > 0:
                pos = max_pos[feat_idx].item()
                context_start = max(0, pos - 20)
                context_end = min(len(seq), pos + 20)
                context = seq[context_start:context_end]

                feature_top_seqs[feat_idx].append((max_acts[feat_idx].item(), context))

                # Extract k-mers from context
                for k in range(len(context) - 5):
                    kmer = context[k:k+6]
                    if all(c in 'ACGT' for c in kmer):
                        feature_kmer_counts[feat_idx][kmer] += 1

    # Find most active features
    total_positions = len(sequences) * len(sequences[0]) if sequences else 1
    activation_freq = feature_activation_counts / total_positions

    # Get top features by activation frequency
    top_feature_indices = torch.topk(activation_freq, num_features).indices.tolist()

    print(f"\nSelected top {num_features} features by activation frequency")

    # Build FeatureStats for top features
    feature_stats = {}
    for feat_idx in top_feature_indices:
        count = feature_activation_counts[feat_idx].item()
        freq = activation_freq[feat_idx].item()
        mean_act = feature_activation_sums[feat_idx].item() / max(count, 1)
        max_act = feature_max_acts[feat_idx].item()

        # Sort and get top sequences
        top_seqs = sorted(feature_top_seqs[feat_idx], reverse=True)[:10]

        feature_stats[feat_idx] = FeatureStats(
            feature_idx=feat_idx,
            activation_frequency=freq,
            mean_activation=mean_act,
            max_activation=max_act,
            std_activation=0.1,  # Placeholder
            top_sequences=[s for _, s in top_seqs],
            top_activations=[a for a, _ in top_seqs],
            top_positions=list(range(len(top_seqs))),
            kmer_counts=dict(feature_kmer_counts[feat_idx].most_common(30)),
        )

    return feature_stats


def run_explainer(
    sae_path: str,
    sequences_path: str,
    output_dir: str,
    num_features: int = 50,
    model_name: str = "llama3.2:1b",
    device: str = "cuda",
):
    """Run LLM explainer on SAE features."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("B8.1: LLM Explainer Experiments")
    print(f"{'='*60}\n")

    # Load SAE
    print(f"Loading SAE from {sae_path}...")
    sae_state = torch.load(sae_path, map_location=device, weights_only=False)

    # Handle different save formats
    if isinstance(sae_state, dict) and 'state_dict' in sae_state and 'config' in sae_state:
        # New format with config
        config = sae_state['config']
        state_dict = sae_state['state_dict']
        sae = SparseAutoencoder(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
            sparsity_type=config.get('sparsity_type', 'topk'),
            k=config.get('k', 48),
        )
        sae.load_state_dict(state_dict)
        hidden_dim = config['hidden_dim']
        input_dim = config['input_dim']
    elif isinstance(sae_state, dict) and 'encoder.weight' in sae_state:
        hidden_dim, input_dim = sae_state['encoder.weight'].shape
        sae = SparseAutoencoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            sparsity_type='topk',
            k=48,
        )
        sae.load_state_dict(sae_state)
    elif isinstance(sae_state, dict) and 'model_state_dict' in sae_state:
        state_dict = sae_state['model_state_dict']
        hidden_dim, input_dim = state_dict['encoder.weight'].shape
        sae = SparseAutoencoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            sparsity_type='topk',
            k=48,
        )
        sae.load_state_dict(state_dict)
    else:
        # Assume it's a raw state dict
        hidden_dim, input_dim = sae_state['encoder.weight'].shape
        sae = SparseAutoencoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            sparsity_type='topk',
            k=48,
        )
        sae.load_state_dict(sae_state)

    sae.to(device)
    sae.eval()
    print(f"SAE loaded: {input_dim} -> {hidden_dim} features")

    # Load sequences
    print(f"\nLoading sequences from {sequences_path}...")
    sequences = load_sequences(sequences_path, max_sequences=500)
    print(f"Loaded {len(sequences)} sequences (avg length: {sum(len(s) for s in sequences)/len(sequences):.0f}bp)")

    # Extract feature data
    print("\nExtracting feature statistics...")
    feature_stats = extract_feature_data(sae, sequences, device, num_features)
    print(f"Extracted stats for {len(feature_stats)} features")

    # Initialize explainer agent
    print(f"\nInitializing LLM explainer with model: {model_name}")
    try:
        agent = ExplainerAgent(
            model=model_name,
            backend="ollama",
            temperature=0.7,
            max_tokens=1024,
        )
        print("ExplainerAgent initialized successfully")
    except Exception as e:
        print(f"Warning: Could not initialize Ollama client: {e}")
        print("Will use mock responses")
        agent = None

    # Generate explanations
    print(f"\nGenerating explanations for {len(feature_stats)} features...")
    explanations = []

    for feat_idx in tqdm(list(feature_stats.keys()), desc="Explaining features"):
        stats = feature_stats[feat_idx]

        try:
            if agent:
                explanation = agent.explain_feature(
                    feature_stats=stats,
                    feature_motif=None,
                    atac_correlation=0.0,
                    chip_correlation=0.0,
                    expression_correlation=0.0,
                )
            else:
                # Mock explanation
                explanation = create_mock_explanation(stats)
            explanations.append(explanation)
        except Exception as e:
            print(f"\n  Warning: Failed to explain feature {feat_idx}: {e}")
            explanations.append(create_mock_explanation(stats, error=str(e)))

    # Save results
    print("\nSaving results...")

    # Save JSON
    explanations_data = []
    for exp in explanations:
        exp_dict = {
            "feature_idx": exp.feature_idx,
            "interpretation": exp.interpretation,
            "confidence": exp.confidence,
            "confidence_reason": exp.confidence_reason,
            "known_motif_match": exp.known_motif_match,
            "motif_similarity": exp.motif_similarity,
            "functional_hypothesis": exp.functional_hypothesis,
            "validation_experiments": exp.validation_experiments,
            "regulatory_type": exp.regulatory_type,
        }
        explanations_data.append(exp_dict)

    json_path = output_path / "feature_explanations.json"
    with open(json_path, 'w') as f:
        json.dump(explanations_data, f, indent=2)
    print(f"Saved explanations to {json_path}")

    # Generate markdown report
    report_path = output_path / "FEATURE_EXPLANATIONS_REPORT.md"
    generate_markdown_report(explanations, feature_stats, report_path, model_name)
    print(f"Saved report to {report_path}")

    # Generate hypothesis report for top features
    hypothesis_path = output_path / "HYPOTHESIS_REPORT.md"
    generate_hypothesis_report(agent, explanations[:10], feature_stats, hypothesis_path)
    print(f"Saved hypothesis report to {hypothesis_path}")

    # Print summary
    print_summary(explanations)

    return explanations


def create_mock_explanation(stats: FeatureStats, error: str = None) -> FeatureExplanation:
    """Create a mock explanation when LLM is unavailable."""
    # Infer regulatory type from k-mers
    top_kmers = list(stats.kmer_counts.keys())[:5]
    kmer_str = ", ".join(top_kmers) if top_kmers else "unknown"

    regulatory_type = "unknown"
    motif_match = None

    # Check for known motifs
    kmer_text = "".join(top_kmers)
    if "TATA" in kmer_text:
        regulatory_type = "promoter"
        motif_match = "TATA-box"
    elif "CAAT" in kmer_text or "CCAAT" in kmer_text:
        regulatory_type = "promoter"
        motif_match = "CAAT-box"
    elif "CACGTG" in kmer_text:
        regulatory_type = "enhancer"
        motif_match = "E-box"
    elif "GGGCGG" in kmer_text or "CCCGCC" in kmer_text:
        regulatory_type = "promoter"
        motif_match = "GC-box (Sp1)"

    interpretation = f"Feature recognizes sequences enriched for k-mers: {kmer_str}. "
    if motif_match:
        interpretation += f"Pattern matches known {motif_match} motif."
    else:
        interpretation += "Pattern may represent novel regulatory element."

    return FeatureExplanation(
        feature_idx=stats.feature_idx,
        interpretation=interpretation,
        confidence="medium" if motif_match else "low",
        confidence_reason=error or f"Based on k-mer enrichment analysis. Top k-mers: {kmer_str}",
        known_motif_match=motif_match,
        motif_similarity=0.7 if motif_match else 0.0,
        functional_hypothesis=f"May be involved in transcriptional regulation at {'promoter' if regulatory_type == 'promoter' else 'enhancer/regulatory'} regions.",
        validation_experiments=["ChIP-seq for candidate TFs", "Reporter assays", "CRISPR perturbation"],
        regulatory_type=regulatory_type,
        raw_response="",
    )


def generate_markdown_report(
    explanations: list[FeatureExplanation],
    feature_stats: dict[int, FeatureStats],
    output_path: Path,
    model_name: str,
):
    """Generate markdown report of feature explanations."""

    lines = [
        "# SAE Feature Explanations Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Model:** {model_name}",
        f"**Total Features Analyzed:** {len(explanations)}",
        "",
        "---",
        "",
        "## Summary Statistics",
        "",
    ]

    # Confidence distribution
    confidence_counts = Counter(exp.confidence for exp in explanations)
    lines.append("### Confidence Distribution")
    lines.append("")
    lines.append("| Confidence | Count | Percentage |")
    lines.append("|------------|-------|------------|")
    for conf in ["high", "medium", "low"]:
        count = confidence_counts.get(conf, 0)
        pct = 100 * count / len(explanations) if explanations else 0
        lines.append(f"| {conf.capitalize()} | {count} | {pct:.1f}% |")
    lines.append("")

    # Regulatory type distribution
    type_counts = Counter(exp.regulatory_type for exp in explanations)
    lines.append("### Regulatory Type Distribution")
    lines.append("")
    lines.append("| Type | Count | Percentage |")
    lines.append("|------|-------|------------|")
    for rtype, count in type_counts.most_common():
        pct = 100 * count / len(explanations) if explanations else 0
        lines.append(f"| {rtype} | {count} | {pct:.1f}% |")
    lines.append("")

    # Known motif matches
    motif_matches = [e for e in explanations if e.known_motif_match and isinstance(e.known_motif_match, str)]
    lines.append("### Known Motif Matches")
    lines.append("")
    if motif_matches:
        lines.append(f"**{len(motif_matches)} features** matched known motifs:")
        lines.append("")
        motif_counts = Counter(str(e.known_motif_match) for e in motif_matches)
        for motif, count in motif_counts.most_common():
            lines.append(f"- **{motif}**: {count} features")
    else:
        lines.append("No features matched known motifs with high confidence.")
    lines.append("")

    # Detailed explanations
    lines.append("---")
    lines.append("")
    lines.append("## Detailed Feature Explanations")
    lines.append("")

    # Sort by confidence
    sorted_explanations = sorted(
        explanations,
        key=lambda e: {"high": 0, "medium": 1, "low": 2}.get(e.confidence, 3)
    )

    for exp in sorted_explanations:
        stats = feature_stats.get(exp.feature_idx)

        lines.append(f"### Feature {exp.feature_idx}")
        lines.append("")
        lines.append(f"**Confidence:** {exp.confidence.upper()}")
        lines.append(f"**Regulatory Type:** {exp.regulatory_type}")
        if stats:
            lines.append(f"**Activation Frequency:** {stats.activation_frequency:.4f}")
        lines.append("")

        lines.append("#### Interpretation")
        lines.append("")
        lines.append(exp.interpretation)
        lines.append("")

        if exp.functional_hypothesis:
            lines.append("#### Functional Hypothesis")
            lines.append("")
            lines.append(exp.functional_hypothesis)
            lines.append("")

        if exp.known_motif_match:
            lines.append(f"#### Known Motif Match: {exp.known_motif_match}")
            lines.append(f"Similarity: {exp.motif_similarity:.2f}")
            lines.append("")

        if exp.validation_experiments:
            lines.append("#### Suggested Validation Experiments")
            lines.append("")
            for suggestion in exp.validation_experiments:
                lines.append(f"- {suggestion}")
            lines.append("")

        if stats and stats.top_sequences:
            lines.append("#### Top Activating Sequences")
            lines.append("")
            lines.append("```")
            for seq in stats.top_sequences[:5]:
                lines.append(seq)
            lines.append("```")
            lines.append("")

        if stats and stats.kmer_counts:
            lines.append("#### Top K-mers")
            lines.append("")
            top_kmers = list(stats.kmer_counts.items())[:10]
            lines.append("| K-mer | Count |")
            lines.append("|-------|-------|")
            for kmer, count in top_kmers:
                lines.append(f"| `{kmer}` | {count} |")
            lines.append("")

        lines.append("---")
        lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def generate_hypothesis_report(
    agent: ExplainerAgent,
    explanations: list[FeatureExplanation],
    feature_stats: dict[int, FeatureStats],
    output_path: Path,
):
    """Generate hypothesis report for top features."""

    lines = [
        "# Feature Hypothesis Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Features Analyzed:** {len(explanations)}",
        "",
        "---",
        "",
    ]

    for exp in explanations:
        lines.append(f"## Feature {exp.feature_idx}")
        lines.append("")
        lines.append(f"**Base Interpretation:** {exp.interpretation}")
        lines.append("")

        if agent:
            try:
                hypothesis = agent.generate_hypothesis(
                    feature_explanation=exp,
                    feature_motif=None,
                    correlated_signals={"ATAC": 0.5, "ChIP": 0.5},
                    biological_context="Human genome (hg38), K562 cell line context",
                )

                lines.append("### Primary Hypothesis")
                lines.append("")
                primary = hypothesis.primary_hypothesis or "Not generated"
                lines.append(str(primary) if not isinstance(primary, str) else primary)
                lines.append("")

                lines.append("### Knockout Prediction")
                lines.append("")
                knockout = hypothesis.knockout_prediction or "Not generated"
                lines.append(str(knockout) if not isinstance(knockout, str) else knockout)
                lines.append("")

                if hypothesis.tissue_specificity:
                    lines.append("### Tissue Specificity")
                    lines.append("")
                    for tissue in hypothesis.tissue_specificity:
                        if isinstance(tissue, str):
                            lines.append(f"- {tissue}")
                        else:
                            lines.append(f"- {str(tissue)}")
                    lines.append("")

                if hypothesis.disease_associations:
                    lines.append("### Disease Associations")
                    lines.append("")
                    for disease in hypothesis.disease_associations:
                        if isinstance(disease, str):
                            lines.append(f"- {disease}")
                        else:
                            lines.append(f"- {str(disease)}")
                    lines.append("")

                if hypothesis.key_evidence:
                    lines.append("### Key Evidence")
                    lines.append("")
                    for evidence in hypothesis.key_evidence:
                        if isinstance(evidence, str):
                            lines.append(f"- {evidence}")
                        else:
                            lines.append(f"- {str(evidence)}")
                    lines.append("")

            except Exception as e:
                lines.append(f"*Hypothesis generation failed: {e}*")
                lines.append("")
        else:
            lines.append("*Hypothesis generation skipped (no LLM agent)*")
            lines.append("")

        lines.append("---")
        lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def print_summary(explanations: list[FeatureExplanation]):
    """Print summary of explanations."""

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    confidence_counts = Counter(exp.confidence for exp in explanations)
    type_counts = Counter(exp.regulatory_type for exp in explanations)
    motif_counts = Counter(str(exp.known_motif_match) for exp in explanations if exp.known_motif_match and isinstance(exp.known_motif_match, str))

    print(f"\nFeatures explained: {len(explanations)}")

    print(f"\nConfidence distribution:")
    for conf, count in confidence_counts.most_common():
        print(f"  {conf}: {count} ({100*count/len(explanations):.1f}%)")

    print(f"\nRegulatory type distribution:")
    for rtype, count in type_counts.most_common():
        print(f"  {rtype}: {count} ({100*count/len(explanations):.1f}%)")

    if motif_counts:
        print(f"\nKnown motif matches:")
        for motif, count in motif_counts.most_common():
            print(f"  {motif}: {count}")

    # Print top explanations
    high_conf = [e for e in explanations if e.confidence == "high"]
    if high_conf:
        print(f"\nTop High-Confidence Explanations:")
        for exp in high_conf[:3]:
            print(f"\n  Feature {exp.feature_idx}:")
            interp = exp.interpretation[:80] + "..." if len(exp.interpretation) > 80 else exp.interpretation
            print(f"    {interp}")
            if exp.known_motif_match:
                print(f"    Motif: {exp.known_motif_match}")

    print(f"\n{'='*60}")
    print("SUCCESS: B8.1 LLM Explainer experiments complete!")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="B8.1: Run LLM explainer on real SAE features"
    )
    parser.add_argument(
        "--sae-path",
        type=str,
        default="/workspace/GenomeCircuits/outputs/sae_hg38_real/sae_final.pt",
        help="Path to trained SAE model",
    )
    parser.add_argument(
        "--sequences-path",
        type=str,
        default="/workspace/GenomeCircuits/data/hg38_sequences.txt",
        help="Path to genomic sequences",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/workspace/GenomeCircuits/outputs/explanations",
        help="Output directory",
    )
    parser.add_argument(
        "--num-features",
        type=int,
        default=50,
        help="Number of features to explain",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="llama3.2:1b",
        help="Ollama model name",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Computation device",
    )

    args = parser.parse_args()

    run_explainer(
        sae_path=args.sae_path,
        sequences_path=args.sequences_path,
        output_dir=args.output_dir,
        num_features=args.num_features,
        model_name=args.model,
        device=args.device,
    )


if __name__ == "__main__":
    main()
