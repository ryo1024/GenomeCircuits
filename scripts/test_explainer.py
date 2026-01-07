#!/usr/bin/env python
"""Test ExplainerAgent with different backends.

Usage:
    # Test with mock (no LLM needed)
    python scripts/test_explainer.py --backend mock

    # Test with Ollama (free, local)
    python scripts/test_explainer.py --backend ollama --model llama3.1:8b

    # Test with OpenAI (requires API key)
    python scripts/test_explainer.py --backend openai --model gpt-4o --api-key sk-...

    # Test with Anthropic (requires API key)
    python scripts/test_explainer.py --backend anthropic --model claude-3-5-sonnet-20241022
"""

import argparse
import json
from collections import Counter

from genomecircuits.agents import ExplainerAgent
from genomecircuits.models.feature_stats import FeatureStats
from genomecircuits.alignment.motif import FeatureMotif, Motif


def create_mock_feature_stats(feature_idx: int = 42) -> FeatureStats:
    """Create mock feature statistics for testing."""
    return FeatureStats(
        feature_idx=feature_idx,
        mean_activation=0.23,
        max_activation=2.45,
        std_activation=0.18,
        activation_frequency=0.15,
        kmer_counts=Counter({
            "TATAAA": 145,
            "TATAAT": 98,
            "CTATAA": 76,
            "TATAAG": 65,
            "ATATAA": 54,
        }),
        top_sequences=[
            "GCTATAAAGGCTGAC",
            "ATTATAAAGCCGTA",
            "CATATAAATGCCAA",
        ],
        top_activations=[2.45, 2.31, 2.18],
        top_positions=[12, 45, 78],
    )


def create_mock_motif() -> FeatureMotif:
    """Create mock motif for testing."""
    import numpy as np

    return FeatureMotif(
        feature_idx=42,
        motifs=[
            Motif(
                consensus="TATAAA",
                pwm=np.array([[0.1, 0.1, 0.1, 0.7]] * 6),  # Mock PWM
                information_content=8.5,
                frequency=0.58,
                n_occurrences=250,
                example_sequences=["GCTATAAAGGCTGAC", "ATTATAAAGCCGTA"],
            )
        ],
        top_kmers=[("TATAAA", 145), ("TATAAT", 98), ("CTATAA", 76)],
        enriched_bases={0: "T", 1: "A", 2: "T", 3: "A", 4: "A", 5: "A"},
    )


def test_explainer(
    backend: str = "mock",
    model: str = "gpt-4o",
    api_key: str = None,
):
    """Test ExplainerAgent with specified backend.

    Args:
        backend: LLM backend ("mock", "ollama", "openai", "anthropic")
        model: Model name
        api_key: API key (for openai/anthropic)
    """
    print("=" * 60)
    print(f"Testing ExplainerAgent")
    print("=" * 60)
    print(f"Backend: {backend}")
    print(f"Model: {model}")
    print()

    # Create mock data
    print("Creating mock feature data...")
    feature_stats = create_mock_feature_stats()
    feature_motif = create_mock_motif()

    print(f"  Feature Index: {feature_stats.feature_idx}")
    print(f"  Top k-mer: TATAAA (145 occurrences)")
    print(f"  Consensus: {feature_motif.motifs[0].consensus}")
    print(f"  Information content: {feature_motif.motifs[0].information_content}")
    print()

    # Initialize agent
    print(f"Initializing ExplainerAgent with {backend} backend...")

    if backend == "mock":
        # Mock mode - no LLM needed
        agent = ExplainerAgent(
            model="mock",
            backend="openai",  # Will use mock since no API key
        )
    elif backend == "ollama":
        agent = ExplainerAgent(
            model=model,
            backend="ollama",
            temperature=0.7,
        )
    elif backend == "openai":
        agent = ExplainerAgent(
            model=model,
            backend="openai",
            api_key=api_key,
            temperature=0.7,
        )
    elif backend == "anthropic":
        agent = ExplainerAgent(
            model=model,
            backend="anthropic",
            api_key=api_key,
            temperature=0.7,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")

    print("✅ Agent initialized")
    print()

    # Test feature explanation
    print("Explaining feature...")
    explanation = agent.explain_feature(
        feature_stats=feature_stats,
        feature_motif=feature_motif,
        atac_correlation=0.85,
        chip_correlation=0.72,
    )

    print("=" * 60)
    print("FEATURE EXPLANATION")
    print("=" * 60)
    print(f"Feature Index: {explanation.feature_idx}")
    print(f"Interpretation: {explanation.interpretation}")
    print(f"Confidence: {explanation.confidence}")
    print(f"Confidence Reason: {explanation.confidence_reason}")
    print(f"Regulatory Type: {explanation.regulatory_type}")
    print(f"Known Motif Match: {explanation.known_motif_match}")
    print(f"Functional Hypothesis: {explanation.functional_hypothesis}")

    if explanation.validation_experiments:
        print("\nValidation Experiments:")
        for exp in explanation.validation_experiments:
            print(f"  - {exp}")

    print()
    print("=" * 60)
    print("RAW LLM RESPONSE")
    print("=" * 60)
    print(explanation.raw_response)
    print()

    # Test hypothesis generation
    print("=" * 60)
    print("Generating hypothesis...")
    print("=" * 60)

    hypothesis = agent.generate_hypothesis(
        feature_explanation=explanation,
        feature_motif=feature_motif,
        correlated_signals={"ATAC": 0.85, "CTCF": 0.72},
        biological_context="K562 cell line (chronic myeloid leukemia)",
    )

    print(f"Primary Hypothesis: {hypothesis.primary_hypothesis}")
    print(f"Knockout Prediction: {hypothesis.knockout_prediction}")
    print(f"Confidence: {hypothesis.confidence}")

    if hypothesis.tissue_specificity:
        print(f"\nTissue Specificity:")
        for tissue in hypothesis.tissue_specificity:
            print(f"  - {tissue}")

    if hypothesis.disease_associations:
        print(f"\nDisease Associations:")
        for disease in hypothesis.disease_associations:
            print(f"  - {disease}")

    if hypothesis.key_evidence:
        print(f"\nKey Evidence:")
        for evidence in hypothesis.key_evidence:
            print(f"  - {evidence}")

    print()
    print("=" * 60)
    print("✅ Test Complete!")
    print("=" * 60)

    return explanation, hypothesis


def main():
    parser = argparse.ArgumentParser(
        description="Test ExplainerAgent with different LLM backends"
    )

    parser.add_argument(
        "--backend",
        type=str,
        default="mock",
        choices=["mock", "ollama", "openai", "anthropic"],
        help="LLM backend to use",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="Model name (e.g., llama3.1:8b, gpt-4o, claude-3-5-sonnet-20241022)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (for openai/anthropic). Can also use env variables.",
    )

    args = parser.parse_args()

    # Run test
    test_explainer(
        backend=args.backend,
        model=args.model,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
