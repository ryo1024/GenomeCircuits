"""Explainer Agent for Automated Feature Interpretation.

Uses LLMs to generate biological interpretations of SAE features
and discovered circuits.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional, Literal

from genomecircuits.agents.prompts import (
    EXPLAINER_SYSTEM_PROMPT,
    format_feature_prompt,
    format_circuit_prompt,
    format_hypothesis_prompt,
)
from genomecircuits.models.feature_stats import FeatureStats
from genomecircuits.alignment.motif import FeatureMotif
from genomecircuits.circuits.discovery import Circuit


@dataclass
class FeatureExplanation:
    """Explanation for a single SAE feature."""

    feature_idx: int
    interpretation: str
    confidence: Literal["high", "medium", "low"]
    confidence_reason: str
    known_motif_match: Optional[str] = None
    motif_similarity: float = 0.0
    functional_hypothesis: str = ""
    validation_experiments: list[str] = field(default_factory=list)
    regulatory_type: str = "unknown"
    raw_response: str = ""


@dataclass
class CircuitExplanation:
    """Explanation for a feature circuit."""

    circuit_id: str
    circuit_function: str
    biological_pathway: str
    information_flow: str
    regulatory_mechanism: str
    confidence: Literal["high", "medium", "low"]
    related_processes: list[str] = field(default_factory=list)
    raw_response: str = ""


@dataclass
class FeatureHypothesis:
    """Generated hypothesis for a feature."""

    feature_idx: int
    primary_hypothesis: str
    knockout_prediction: str
    tissue_specificity: list[str]
    disease_associations: list[str]
    confidence: Literal["high", "medium", "low"]
    key_evidence: list[str] = field(default_factory=list)


class ExplainerAgent:
    """LLM-based agent for explaining SAE features.

    Supports multiple LLM backends:
    - OpenAI GPT-4
    - Anthropic Claude
    - Local models via Ollama
    """

    def __init__(
        self,
        model: str = "gpt-4",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        backend: Literal["openai", "anthropic", "ollama"] = "openai",
    ):
        """Initialize explainer agent.

        Args:
            model: Model name/identifier.
            api_key: API key (defaults to env variable).
            temperature: Generation temperature.
            max_tokens: Maximum tokens to generate.
            backend: LLM backend to use.
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.backend = backend

        # Set up API client
        if backend == "openai":
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
            self._setup_openai()
        elif backend == "anthropic":
            self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            self._setup_anthropic()
        elif backend == "ollama":
            self._setup_ollama()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _setup_openai(self):
        """Set up OpenAI client."""
        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            print("OpenAI package not installed. Using mock responses.")
            self.client = None

    def _setup_anthropic(self):
        """Set up Anthropic client."""
        try:
            import anthropic

            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            print("Anthropic package not installed. Using mock responses.")
            self.client = None

    def _setup_ollama(self):
        """Set up Ollama client."""
        try:
            import ollama

            self.client = ollama
        except ImportError:
            print("Ollama package not installed. Using mock responses.")
            self.client = None

    def _call_llm(self, prompt: str, system_prompt: str = EXPLAINER_SYSTEM_PROMPT) -> str:
        """Call the LLM with a prompt.

        Args:
            prompt: User prompt.
            system_prompt: System prompt.

        Returns:
            LLM response text.
        """
        if self.client is None:
            return self._mock_response(prompt)

        try:
            if self.backend == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content

            elif self.backend == "anthropic":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text

            elif self.backend == "ollama":
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                return response["message"]["content"]

        except Exception as e:
            print(f"LLM call failed: {e}")
            return self._mock_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        """Generate mock response when LLM is unavailable."""
        return json.dumps({
            "interpretation": "Feature appears to recognize a regulatory sequence motif.",
            "confidence": "medium",
            "confidence_reason": "Based on k-mer enrichment patterns.",
            "known_motif_match": None,
            "motif_similarity": 0.0,
            "functional_hypothesis": "May be involved in transcriptional regulation.",
            "validation_experiments": ["ChIP-seq for candidate TFs", "Reporter assays"],
            "regulatory_type": "unknown",
        })

    def _parse_json_response(self, response: str) -> dict:
        """Parse JSON from LLM response."""
        # Find JSON block in response
        try:
            # Try to find JSON block
            start = response.find("{")
            end = response.rfind("}") + 1

            if start >= 0 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Return empty dict on failure
        return {}

    def explain_feature(
        self,
        feature_stats: FeatureStats,
        feature_motif: Optional[FeatureMotif] = None,
        atac_correlation: float = 0.0,
        chip_correlation: float = 0.0,
        expression_correlation: float = 0.0,
    ) -> FeatureExplanation:
        """Generate explanation for a feature.

        Args:
            feature_stats: Statistics for the feature.
            feature_motif: Motif analysis results.
            atac_correlation: ATAC-seq correlation.
            chip_correlation: ChIP-seq correlation.
            expression_correlation: Expression correlation.

        Returns:
            FeatureExplanation with interpretation.
        """
        # Prepare prompt inputs
        top_kmers = list(feature_stats.kmer_counts.items())[:10]
        top_kmers = [(k, float(v)) for k, v in top_kmers]

        consensus = ""
        information_content = 0.0

        if feature_motif and feature_motif.motifs:
            consensus = feature_motif.motifs[0].consensus
            information_content = feature_motif.motifs[0].information_content

        # Format prompt
        prompt = format_feature_prompt(
            feature_idx=feature_stats.feature_idx,
            top_kmers=top_kmers,
            consensus=consensus,
            information_content=information_content,
            activation_frequency=feature_stats.activation_frequency,
            example_sequences=feature_stats.top_sequences[:5],
            atac_correlation=atac_correlation,
            chip_correlation=chip_correlation,
            expression_correlation=expression_correlation,
        )

        # Call LLM
        response = self._call_llm(prompt)
        parsed = self._parse_json_response(response)

        return FeatureExplanation(
            feature_idx=feature_stats.feature_idx,
            interpretation=parsed.get("interpretation", "Unknown"),
            confidence=parsed.get("confidence", "low"),
            confidence_reason=parsed.get("confidence_reason", ""),
            known_motif_match=parsed.get("known_motif_match"),
            motif_similarity=parsed.get("motif_similarity", 0.0),
            functional_hypothesis=parsed.get("functional_hypothesis", ""),
            validation_experiments=parsed.get("validation_experiments", []),
            regulatory_type=parsed.get("regulatory_type", "unknown"),
            raw_response=response,
        )

    def explain_circuit(
        self,
        circuit: Circuit,
        feature_explanations: dict[int, FeatureExplanation],
    ) -> CircuitExplanation:
        """Generate explanation for a circuit.

        Args:
            circuit: Circuit to explain.
            feature_explanations: Explanations for component features.

        Returns:
            CircuitExplanation with interpretation.
        """
        # Convert edges to dict format
        edges = [
            {
                "source": e.source_feature,
                "target": e.target_feature,
                "source_layer": e.source_layer,
                "target_layer": e.target_layer,
                "weight": e.weight,
            }
            for e in circuit.edges
        ]

        # Get feature interpretations
        interpretations = {
            idx: exp.interpretation
            for idx, exp in feature_explanations.items()
            if idx in circuit.input_features + circuit.output_features
        }

        # Format prompt
        prompt = format_circuit_prompt(
            circuit_id=circuit.circuit_id,
            input_features=circuit.input_features,
            output_features=circuit.output_features,
            edges=edges,
            feature_interpretations=interpretations,
        )

        # Call LLM
        response = self._call_llm(prompt)
        parsed = self._parse_json_response(response)

        return CircuitExplanation(
            circuit_id=circuit.circuit_id,
            circuit_function=parsed.get("circuit_function", "Unknown"),
            biological_pathway=parsed.get("biological_pathway", "Unknown"),
            information_flow=parsed.get("information_flow", ""),
            regulatory_mechanism=parsed.get("regulatory_mechanism", "unknown"),
            confidence=parsed.get("confidence", "low"),
            related_processes=parsed.get("related_biological_processes", []),
            raw_response=response,
        )

    def generate_hypothesis(
        self,
        feature_explanation: FeatureExplanation,
        feature_motif: Optional[FeatureMotif] = None,
        correlated_signals: Optional[dict[str, float]] = None,
        biological_context: str = "",
    ) -> FeatureHypothesis:
        """Generate testable hypothesis for a feature.

        Args:
            feature_explanation: Current explanation.
            feature_motif: Motif analysis results.
            correlated_signals: Signal correlations.
            biological_context: Additional context.

        Returns:
            FeatureHypothesis with predictions.
        """
        top_motifs = []
        if feature_motif:
            top_motifs = [m.consensus for m in feature_motif.motifs[:3]]

        prompt = format_hypothesis_prompt(
            feature_idx=feature_explanation.feature_idx,
            interpretation=feature_explanation.interpretation,
            top_motifs=top_motifs,
            correlated_signals=correlated_signals or {},
            biological_context=biological_context,
        )

        response = self._call_llm(prompt)
        parsed = self._parse_json_response(response)

        return FeatureHypothesis(
            feature_idx=feature_explanation.feature_idx,
            primary_hypothesis=parsed.get("primary_hypothesis", ""),
            knockout_prediction=parsed.get("knockout_prediction", ""),
            tissue_specificity=parsed.get("tissue_specificity", []),
            disease_associations=parsed.get("disease_associations", []),
            confidence=parsed.get("confidence", "low"),
            key_evidence=parsed.get("key_evidence", []),
        )

    def batch_explain_features(
        self,
        feature_stats_list: list[FeatureStats],
        feature_motifs: Optional[dict[int, FeatureMotif]] = None,
        show_progress: bool = True,
    ) -> list[FeatureExplanation]:
        """Explain multiple features.

        Args:
            feature_stats_list: List of feature statistics.
            feature_motifs: Optional motif analysis results.
            show_progress: Show progress bar.

        Returns:
            List of FeatureExplanation objects.
        """
        explanations = []

        iterator = feature_stats_list
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Explaining features")

        for stats in iterator:
            motif = feature_motifs.get(stats.feature_idx) if feature_motifs else None
            explanation = self.explain_feature(stats, motif)
            explanations.append(explanation)

        return explanations


def explain_features(
    feature_stats_list: list[FeatureStats],
    model: str = "gpt-4",
    backend: str = "openai",
    api_key: Optional[str] = None,
) -> list[FeatureExplanation]:
    """Convenience function for feature explanation.

    Args:
        feature_stats_list: List of feature statistics.
        model: LLM model to use.
        backend: LLM backend.
        api_key: API key.

    Returns:
        List of FeatureExplanation objects.
    """
    agent = ExplainerAgent(model=model, backend=backend, api_key=api_key)
    return agent.batch_explain_features(feature_stats_list)
