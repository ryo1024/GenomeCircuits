"""Tests for LLM Agent Components.

Tests cover:
- Prompt templates and formatting functions
- ExplainerAgent with mocked LLM backends
- FeatureExplanation, CircuitExplanation, FeatureHypothesis dataclasses
- ReportGenerator (JSON, Markdown, HTML formats)
- generate_full_report convenience function
"""

import pytest
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
from dataclasses import fields

from genomecircuits.agents.prompts import (
    EXPLAINER_SYSTEM_PROMPT,
    FEATURE_EXPLANATION_TEMPLATE,
    CIRCUIT_EXPLANATION_TEMPLATE,
    COMPARATIVE_ANALYSIS_TEMPLATE,
    HYPOTHESIS_GENERATION_TEMPLATE,
    PROMOTER_ANALYSIS_PROMPT,
    ENHANCER_ANALYSIS_PROMPT,
    SPLICE_SITE_ANALYSIS_PROMPT,
    format_feature_prompt,
    format_circuit_prompt,
    format_hypothesis_prompt,
)

from genomecircuits.agents.explainer import (
    FeatureExplanation,
    CircuitExplanation,
    FeatureHypothesis,
    ExplainerAgent,
    explain_features,
)

from genomecircuits.agents.reports import (
    ReportGenerator,
    generate_full_report,
)

from genomecircuits.models.feature_stats import FeatureStats, GlobalStats
from genomecircuits.circuits.discovery import Circuit, CircuitEdge


# ============================================================================
# Test Prompt Templates
# ============================================================================

class TestPromptTemplates:
    """Tests for prompt template constants."""

    def test_system_prompt_exists(self):
        """Test system prompt is defined."""
        assert EXPLAINER_SYSTEM_PROMPT is not None
        assert len(EXPLAINER_SYSTEM_PROMPT) > 100
        assert "computational biology" in EXPLAINER_SYSTEM_PROMPT.lower()

    def test_system_prompt_contains_key_concepts(self):
        """Test system prompt mentions key biological concepts."""
        assert "motif" in EXPLAINER_SYSTEM_PROMPT.lower()
        assert "regulatory" in EXPLAINER_SYSTEM_PROMPT.lower()

    def test_feature_explanation_template(self):
        """Test feature explanation template structure."""
        assert "{feature_idx}" in FEATURE_EXPLANATION_TEMPLATE
        assert "{top_kmers}" in FEATURE_EXPLANATION_TEMPLATE
        assert "{consensus}" in FEATURE_EXPLANATION_TEMPLATE
        assert "{information_content}" in FEATURE_EXPLANATION_TEMPLATE
        assert "JSON" in FEATURE_EXPLANATION_TEMPLATE

    def test_circuit_explanation_template(self):
        """Test circuit explanation template structure."""
        assert "{circuit_id}" in CIRCUIT_EXPLANATION_TEMPLATE
        assert "{input_features}" in CIRCUIT_EXPLANATION_TEMPLATE
        assert "{output_features}" in CIRCUIT_EXPLANATION_TEMPLATE
        assert "{edge_details}" in CIRCUIT_EXPLANATION_TEMPLATE
        assert "JSON" in CIRCUIT_EXPLANATION_TEMPLATE

    def test_comparative_analysis_template(self):
        """Test comparative analysis template structure."""
        assert "{feature_list}" in COMPARATIVE_ANALYSIS_TEMPLATE
        assert "{similarities}" in COMPARATIVE_ANALYSIS_TEMPLATE
        assert "{differences}" in COMPARATIVE_ANALYSIS_TEMPLATE

    def test_hypothesis_generation_template(self):
        """Test hypothesis generation template structure."""
        assert "{feature_idx}" in HYPOTHESIS_GENERATION_TEMPLATE
        assert "{interpretation}" in HYPOTHESIS_GENERATION_TEMPLATE
        assert "{top_motifs}" in HYPOTHESIS_GENERATION_TEMPLATE
        assert "knockout" in HYPOTHESIS_GENERATION_TEMPLATE.lower()

    def test_specialized_prompts_exist(self):
        """Test specialized prompts are defined."""
        assert "{motif}" in PROMOTER_ANALYSIS_PROMPT
        assert "{motif}" in ENHANCER_ANALYSIS_PROMPT
        assert "{motif}" in SPLICE_SITE_ANALYSIS_PROMPT


# ============================================================================
# Test Prompt Formatting Functions
# ============================================================================

class TestFormatFeaturePrompt:
    """Tests for format_feature_prompt function."""

    def test_basic_formatting(self):
        """Test basic prompt formatting."""
        prompt = format_feature_prompt(
            feature_idx=42,
            top_kmers=[("ATCGAT", 5.0), ("GCTAGC", 3.0)],
            consensus="ATCGATCG",
            information_content=8.5,
            activation_frequency=0.05,
            example_sequences=["ATCGATCGATCG", "GCTAGCTAGCTA"],
        )

        assert "42" in prompt
        assert "ATCGAT" in prompt
        assert "ATCGATCG" in prompt
        assert "8.50" in prompt  # Information content formatted

    def test_with_correlations(self):
        """Test prompt with correlation values."""
        prompt = format_feature_prompt(
            feature_idx=0,
            top_kmers=[],
            consensus="",
            information_content=0.0,
            activation_frequency=0.1,
            example_sequences=[],
            atac_correlation=0.75,
            chip_correlation=0.50,
            expression_correlation=0.25,
        )

        assert "0.750" in prompt  # ATAC correlation
        assert "0.500" in prompt  # ChIP correlation
        assert "0.250" in prompt  # Expression correlation

    def test_truncates_long_lists(self):
        """Test that long lists are truncated."""
        many_kmers = [(f"KMER{i:02d}", float(i)) for i in range(20)]
        many_seqs = [f"SEQ{i}" for i in range(20)]

        prompt = format_feature_prompt(
            feature_idx=0,
            top_kmers=many_kmers,
            consensus="",
            information_content=0.0,
            activation_frequency=0.1,
            example_sequences=many_seqs,
        )

        # Should truncate to 10 k-mers and 5 sequences
        assert "KMER09" in prompt
        assert "KMER10" not in prompt
        assert "SEQ4" in prompt


class TestFormatCircuitPrompt:
    """Tests for format_circuit_prompt function."""

    def test_basic_formatting(self):
        """Test basic circuit prompt formatting."""
        prompt = format_circuit_prompt(
            circuit_id="circuit_001",
            input_features=[0, 1, 2],
            output_features=[10, 11],
            edges=[
                {"source": 0, "target": 10, "source_layer": 1, "target_layer": 2, "weight": 0.8},
                {"source": 1, "target": 10, "source_layer": 1, "target_layer": 2, "weight": 0.5},
            ],
            feature_interpretations={0: "TATA box", 1: "GC-rich region", 10: "Promoter"},
        )

        assert "circuit_001" in prompt
        assert "[0, 1, 2]" in prompt
        assert "TATA box" in prompt
        assert "0.800" in prompt

    def test_truncates_edges(self):
        """Test that edges are truncated to 10."""
        many_edges = [
            {"source": i, "target": i + 10, "source_layer": 0, "target_layer": 1, "weight": 0.5}
            for i in range(20)
        ]

        prompt = format_circuit_prompt(
            circuit_id="test",
            input_features=[],
            output_features=[],
            edges=many_edges,
            feature_interpretations={},
        )

        # Should only show first 10 edges
        assert "Feature 9" in prompt
        assert "Feature 15" not in prompt


class TestFormatHypothesisPrompt:
    """Tests for format_hypothesis_prompt function."""

    def test_basic_formatting(self):
        """Test basic hypothesis prompt formatting."""
        prompt = format_hypothesis_prompt(
            feature_idx=5,
            interpretation="TATA box binding",
            top_motifs=["TATAAAA", "TATAAAT"],
            correlated_signals={"ATAC": 0.8, "H3K4me3": 0.7},
        )

        assert "5" in prompt
        assert "TATA box binding" in prompt
        assert "TATAAAA" in prompt
        assert "0.800" in prompt

    def test_with_biological_context(self):
        """Test with additional biological context."""
        prompt = format_hypothesis_prompt(
            feature_idx=0,
            interpretation="test",
            top_motifs=[],
            correlated_signals={},
            biological_context="Found in promoter regions of housekeeping genes",
        )

        assert "housekeeping genes" in prompt

    def test_without_context(self):
        """Test default context when none provided."""
        prompt = format_hypothesis_prompt(
            feature_idx=0,
            interpretation="test",
            top_motifs=[],
            correlated_signals={},
        )

        assert "No additional context provided" in prompt


# ============================================================================
# Test FeatureExplanation Dataclass
# ============================================================================

class TestFeatureExplanation:
    """Tests for FeatureExplanation dataclass."""

    def test_creation(self):
        """Test basic creation."""
        exp = FeatureExplanation(
            feature_idx=10,
            interpretation="TATA box element",
            confidence="high",
            confidence_reason="Strong sequence match",
        )

        assert exp.feature_idx == 10
        assert exp.interpretation == "TATA box element"
        assert exp.confidence == "high"

    def test_default_values(self):
        """Test default values."""
        exp = FeatureExplanation(
            feature_idx=0,
            interpretation="test",
            confidence="low",
            confidence_reason="",
        )

        assert exp.known_motif_match is None
        assert exp.motif_similarity == 0.0
        assert exp.functional_hypothesis == ""
        assert exp.validation_experiments == []
        assert exp.regulatory_type == "unknown"
        assert exp.raw_response == ""

    def test_with_all_fields(self):
        """Test with all fields populated."""
        exp = FeatureExplanation(
            feature_idx=5,
            interpretation="GATA binding site",
            confidence="high",
            confidence_reason="JASPAR match",
            known_motif_match="GATA1",
            motif_similarity=0.95,
            functional_hypothesis="Erythroid-specific enhancer",
            validation_experiments=["ChIP-seq", "Reporter assay"],
            regulatory_type="enhancer",
            raw_response='{"test": "response"}',
        )

        assert exp.known_motif_match == "GATA1"
        assert exp.motif_similarity == 0.95
        assert len(exp.validation_experiments) == 2


# ============================================================================
# Test CircuitExplanation Dataclass
# ============================================================================

class TestCircuitExplanation:
    """Tests for CircuitExplanation dataclass."""

    def test_creation(self):
        """Test basic creation."""
        exp = CircuitExplanation(
            circuit_id="circuit_001",
            circuit_function="Signal integration",
            biological_pathway="TF binding cascade",
            information_flow="Layer 1 -> Layer 2",
            regulatory_mechanism="activation",
            confidence="medium",
        )

        assert exp.circuit_id == "circuit_001"
        assert exp.circuit_function == "Signal integration"
        assert exp.regulatory_mechanism == "activation"

    def test_default_values(self):
        """Test default values."""
        exp = CircuitExplanation(
            circuit_id="test",
            circuit_function="test",
            biological_pathway="test",
            information_flow="test",
            regulatory_mechanism="unknown",
            confidence="low",
        )

        assert exp.related_processes == []
        assert exp.raw_response == ""


# ============================================================================
# Test FeatureHypothesis Dataclass
# ============================================================================

class TestFeatureHypothesis:
    """Tests for FeatureHypothesis dataclass."""

    def test_creation(self):
        """Test basic creation."""
        hyp = FeatureHypothesis(
            feature_idx=10,
            primary_hypothesis="Regulates cell cycle genes",
            knockout_prediction="Reduced proliferation",
            tissue_specificity=["liver", "kidney"],
            disease_associations=["cancer", "diabetes"],
            confidence="medium",
        )

        assert hyp.feature_idx == 10
        assert "cell cycle" in hyp.primary_hypothesis
        assert len(hyp.tissue_specificity) == 2

    def test_default_values(self):
        """Test default values."""
        hyp = FeatureHypothesis(
            feature_idx=0,
            primary_hypothesis="",
            knockout_prediction="",
            tissue_specificity=[],
            disease_associations=[],
            confidence="low",
        )

        assert hyp.key_evidence == []


# ============================================================================
# Test ExplainerAgent
# ============================================================================

class TestExplainerAgentInit:
    """Tests for ExplainerAgent initialization."""

    def test_init_openai_backend(self):
        """Test initialization with OpenAI backend."""
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test_key"}):
            agent = ExplainerAgent(model="gpt-4", backend="openai")

            assert agent.model == "gpt-4"
            assert agent.backend == "openai"
            assert agent.temperature == 0.7
            assert agent.max_tokens == 2048

    def test_init_anthropic_backend(self):
        """Test initialization with Anthropic backend."""
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test_key"}):
            agent = ExplainerAgent(model="claude-3", backend="anthropic")

            assert agent.backend == "anthropic"

    def test_init_ollama_backend(self):
        """Test initialization with Ollama backend."""
        agent = ExplainerAgent(model="llama2", backend="ollama")

        assert agent.backend == "ollama"

    def test_invalid_backend_raises(self):
        """Test invalid backend raises ValueError."""
        with pytest.raises(ValueError, match="Unknown backend"):
            ExplainerAgent(backend="invalid")

    def test_custom_parameters(self):
        """Test custom parameters."""
        agent = ExplainerAgent(
            model="gpt-4-turbo",
            temperature=0.5,
            max_tokens=4096,
            backend="openai",
        )

        assert agent.temperature == 0.5
        assert agent.max_tokens == 4096


class TestExplainerAgentMockResponse:
    """Tests for ExplainerAgent mock response generation."""

    def test_mock_response_is_valid_json(self):
        """Test mock response is valid JSON."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None  # Force mock mode

        response = agent._mock_response("test prompt")

        parsed = json.loads(response)
        assert "interpretation" in parsed
        assert "confidence" in parsed

    def test_mock_response_structure(self):
        """Test mock response has expected structure."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None

        response = agent._mock_response("test")
        parsed = json.loads(response)

        assert parsed["confidence"] in ["high", "medium", "low"]
        assert isinstance(parsed["validation_experiments"], list)


class TestExplainerAgentParseJson:
    """Tests for JSON parsing."""

    @pytest.fixture
    def agent(self):
        """Create agent for testing."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None
        return agent

    def test_parse_valid_json(self, agent):
        """Test parsing valid JSON."""
        response = '{"key": "value", "number": 42}'
        result = agent._parse_json_response(response)

        assert result["key"] == "value"
        assert result["number"] == 42

    def test_parse_json_in_text(self, agent):
        """Test parsing JSON embedded in text."""
        response = 'Some text before {"key": "value"} some text after'
        result = agent._parse_json_response(response)

        assert result["key"] == "value"

    def test_parse_json_with_markdown(self, agent):
        """Test parsing JSON in markdown code block."""
        response = '```json\n{"key": "value"}\n```'
        result = agent._parse_json_response(response)

        assert result["key"] == "value"

    def test_parse_invalid_json(self, agent):
        """Test parsing invalid JSON returns empty dict."""
        response = "This is not valid JSON"
        result = agent._parse_json_response(response)

        assert result == {}


class TestExplainerAgentExplainFeature:
    """Tests for explain_feature method."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked client."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None
        return agent

    @pytest.fixture
    def feature_stats(self):
        """Create mock feature stats."""
        return FeatureStats(
            feature_idx=5,
            activation_frequency=0.05,
            mean_activation=1.5,
            max_activation=5.0,
            std_activation=0.8,
            top_sequences=["ATCGATCG", "GCTAGCTA"],
            top_activations=[5.0, 4.5],
            top_positions=[10, 20],
            kmer_counts={"ATCGAT": 100, "GCTAGC": 50},
        )

    def test_returns_feature_explanation(self, agent, feature_stats):
        """Test returns FeatureExplanation."""
        result = agent.explain_feature(feature_stats)

        assert isinstance(result, FeatureExplanation)
        assert result.feature_idx == 5

    def test_explanation_has_required_fields(self, agent, feature_stats):
        """Test explanation has all required fields."""
        result = agent.explain_feature(feature_stats)

        assert result.interpretation is not None
        assert result.confidence in ["high", "medium", "low"]

    def test_with_correlations(self, agent, feature_stats):
        """Test with correlation values."""
        result = agent.explain_feature(
            feature_stats,
            atac_correlation=0.8,
            chip_correlation=0.6,
            expression_correlation=0.4,
        )

        assert isinstance(result, FeatureExplanation)


class TestExplainerAgentExplainCircuit:
    """Tests for explain_circuit method."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked client."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None
        return agent

    @pytest.fixture
    def circuit(self):
        """Create mock circuit."""
        edges = [
            CircuitEdge(
                source_feature=0,
                target_feature=10,
                source_layer=1,
                target_layer=2,
                weight=0.8,
                edge_type="correlation",
            ),
        ]
        return Circuit(
            circuit_id="test_circuit",
            edges=edges,
            input_features=[0],
            output_features=[10],
        )

    @pytest.fixture
    def feature_explanations(self):
        """Create mock feature explanations."""
        return {
            0: FeatureExplanation(
                feature_idx=0,
                interpretation="Input motif",
                confidence="high",
                confidence_reason="test",
            ),
            10: FeatureExplanation(
                feature_idx=10,
                interpretation="Output element",
                confidence="medium",
                confidence_reason="test",
            ),
        }

    def test_returns_circuit_explanation(self, agent, circuit, feature_explanations):
        """Test returns CircuitExplanation."""
        result = agent.explain_circuit(circuit, feature_explanations)

        assert isinstance(result, CircuitExplanation)
        assert result.circuit_id == "test_circuit"


class TestExplainerAgentGenerateHypothesis:
    """Tests for generate_hypothesis method."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked client."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None
        return agent

    @pytest.fixture
    def feature_explanation(self):
        """Create mock feature explanation."""
        return FeatureExplanation(
            feature_idx=5,
            interpretation="TATA box",
            confidence="high",
            confidence_reason="test",
        )

    def test_returns_hypothesis(self, agent, feature_explanation):
        """Test returns FeatureHypothesis."""
        result = agent.generate_hypothesis(feature_explanation)

        assert isinstance(result, FeatureHypothesis)
        assert result.feature_idx == 5

    def test_with_correlated_signals(self, agent, feature_explanation):
        """Test with correlated signals."""
        result = agent.generate_hypothesis(
            feature_explanation,
            correlated_signals={"ATAC": 0.8, "H3K4me3": 0.7},
        )

        assert isinstance(result, FeatureHypothesis)


class TestExplainerAgentBatchExplain:
    """Tests for batch_explain_features method."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked client."""
        agent = ExplainerAgent(backend="openai")
        agent.client = None
        return agent

    @pytest.fixture
    def feature_stats_list(self):
        """Create list of feature stats."""
        return [
            FeatureStats(
                feature_idx=i,
                activation_frequency=0.05,
                mean_activation=1.0,
                max_activation=3.0,
                std_activation=0.5,
                kmer_counts={},
            )
            for i in range(5)
        ]

    def test_returns_list_of_explanations(self, agent, feature_stats_list):
        """Test returns list of explanations."""
        results = agent.batch_explain_features(
            feature_stats_list, show_progress=False
        )

        assert len(results) == 5
        assert all(isinstance(r, FeatureExplanation) for r in results)


class TestExplainFeaturesFunction:
    """Tests for explain_features convenience function."""

    def test_returns_explanations(self):
        """Test convenience function returns explanations."""
        stats_list = [
            FeatureStats(
                feature_idx=0,
                activation_frequency=0.1,
                mean_activation=1.0,
                max_activation=2.0,
                std_activation=0.5,
                kmer_counts={},
            )
        ]

        # Mock will be used since no API key
        results = explain_features(stats_list, model="gpt-4", backend="openai")

        assert len(results) == 1
        assert isinstance(results[0], FeatureExplanation)


# ============================================================================
# Test ReportGenerator
# ============================================================================

class TestReportGeneratorInit:
    """Tests for ReportGenerator initialization."""

    def test_creates_output_dir(self, tmp_path):
        """Test output directory is created."""
        output_dir = tmp_path / "reports"
        generator = ReportGenerator(output_dir=str(output_dir))

        assert output_dir.exists()

    def test_uses_existing_dir(self, tmp_path):
        """Test works with existing directory."""
        output_dir = tmp_path / "reports"
        output_dir.mkdir()

        generator = ReportGenerator(output_dir=str(output_dir))

        assert output_dir.exists()


class TestReportGeneratorFeatureReport:
    """Tests for feature report generation."""

    @pytest.fixture
    def generator(self, tmp_path):
        """Create generator for testing."""
        return ReportGenerator(output_dir=str(tmp_path / "reports"))

    @pytest.fixture
    def feature_stats(self):
        """Create feature stats for testing."""
        return [
            FeatureStats(
                feature_idx=i,
                activation_frequency=0.1 - i * 0.01,
                mean_activation=1.0,
                max_activation=3.0,
                std_activation=0.5,
                top_sequences=["ATCGATCG"],
                kmer_counts={"ATCGAT": 10},
            )
            for i in range(5)
        ]

    @pytest.fixture
    def global_stats(self):
        """Create global stats for testing."""
        return GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=48.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.8,
        )

    def test_generate_json_report(self, generator, feature_stats, global_stats, tmp_path):
        """Test JSON report generation."""
        path = generator.generate_feature_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            format="json",
            filename="test_report",
        )

        assert Path(path).exists()
        assert path.endswith(".json")

        with open(path) as f:
            data = json.load(f)

        assert "metadata" in data
        assert "global_stats" in data
        assert "features" in data

    def test_generate_markdown_report(self, generator, feature_stats, global_stats, tmp_path):
        """Test Markdown report generation."""
        path = generator.generate_feature_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            format="markdown",
            filename="test_report",
        )

        assert Path(path).exists()
        assert path.endswith(".md")

        with open(path) as f:
            content = f.read()

        assert "# GenomeCircuits" in content
        assert "Summary Statistics" in content

    def test_generate_html_report(self, generator, feature_stats, global_stats, tmp_path):
        """Test HTML report generation."""
        path = generator.generate_feature_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            format="html",
            filename="test_report",
        )

        assert Path(path).exists()
        assert path.endswith(".html")

        with open(path) as f:
            content = f.read()

        assert "<!DOCTYPE html>" in content
        assert "GenomeCircuits" in content

    def test_invalid_format_raises(self, generator, feature_stats, global_stats):
        """Test invalid format raises ValueError."""
        with pytest.raises(ValueError, match="Unknown format"):
            generator.generate_feature_report(
                feature_stats=feature_stats,
                global_stats=global_stats,
                format="invalid",
            )

    def test_with_explanations(self, generator, feature_stats, global_stats):
        """Test report with explanations."""
        explanations = [
            FeatureExplanation(
                feature_idx=0,
                interpretation="Test interpretation",
                confidence="high",
                confidence_reason="test",
                regulatory_type="promoter",
            )
        ]

        path = generator.generate_feature_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            explanations=explanations,
            format="json",
        )

        with open(path) as f:
            data = json.load(f)

        # Check explanation was included
        assert "explanation" in data["features"][0]
        assert data["features"][0]["explanation"]["interpretation"] == "Test interpretation"


class TestReportGeneratorCircuitReport:
    """Tests for circuit report generation."""

    @pytest.fixture
    def generator(self, tmp_path):
        """Create generator for testing."""
        return ReportGenerator(output_dir=str(tmp_path / "reports"))

    @pytest.fixture
    def circuits(self):
        """Create circuits for testing."""
        return [
            Circuit(
                circuit_id=f"circuit_{i}",
                edges=[
                    CircuitEdge(
                        source_feature=0,
                        target_feature=10,
                        source_layer=1,
                        target_layer=2,
                        weight=0.8,
                        edge_type="correlation",
                    )
                ],
                input_features=[0],
                output_features=[10],
            )
            for i in range(3)
        ]

    def test_generate_circuit_report(self, generator, circuits):
        """Test circuit report generation."""
        path = generator.generate_circuit_report(
            circuits=circuits,
            filename="test_circuits",
        )

        assert Path(path).exists()

        with open(path) as f:
            data = json.load(f)

        assert "circuits" in data
        assert len(data["circuits"]) == 3

    def test_with_explanations(self, generator, circuits):
        """Test circuit report with explanations."""
        explanations = [
            CircuitExplanation(
                circuit_id="circuit_0",
                circuit_function="Test function",
                biological_pathway="Test pathway",
                information_flow="Layer 1 -> Layer 2",
                regulatory_mechanism="activation",
                confidence="high",
            )
        ]

        path = generator.generate_circuit_report(
            circuits=circuits,
            explanations=explanations,
        )

        with open(path) as f:
            data = json.load(f)

        # First circuit should have explanation
        assert "explanation" in data["circuits"][0]


class TestGenerateFullReport:
    """Tests for generate_full_report convenience function."""

    @pytest.fixture
    def feature_stats(self):
        """Create feature stats for testing."""
        return [
            FeatureStats(
                feature_idx=i,
                activation_frequency=0.05,
                mean_activation=1.0,
                max_activation=3.0,
                std_activation=0.5,
                kmer_counts={},
            )
            for i in range(3)
        ]

    @pytest.fixture
    def global_stats(self):
        """Create global stats for testing."""
        return GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=48.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.8,
        )

    def test_generates_all_formats(self, feature_stats, global_stats, tmp_path):
        """Test generates reports in all formats."""
        outputs = generate_full_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            output_dir=str(tmp_path / "reports"),
        )

        assert "features_json" in outputs
        assert "features_markdown" in outputs
        assert "features_html" in outputs

        for path in outputs.values():
            assert Path(path).exists()

    def test_with_circuits(self, feature_stats, global_stats, tmp_path):
        """Test with circuits included."""
        circuits = [
            Circuit(
                circuit_id="test",
                edges=[],
                input_features=[0],
                output_features=[1],
            )
        ]

        outputs = generate_full_report(
            feature_stats=feature_stats,
            global_stats=global_stats,
            output_dir=str(tmp_path / "reports"),
            circuits=circuits,
        )

        assert "circuits_json" in outputs
        assert Path(outputs["circuits_json"]).exists()


# ============================================================================
# Integration Tests
# ============================================================================

class TestAgentIntegration:
    """Integration tests for agent components."""

    def test_full_explanation_pipeline(self, tmp_path):
        """Test full explanation and report pipeline."""
        # Create feature stats
        stats = FeatureStats(
            feature_idx=0,
            activation_frequency=0.1,
            mean_activation=2.0,
            max_activation=5.0,
            std_activation=1.0,
            top_sequences=["TATAAAA", "TATAAAT"],
            kmer_counts={"TATAA": 50, "ATAAA": 30},
        )

        global_stats = GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=48.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.8,
        )

        # Generate explanation
        agent = ExplainerAgent(backend="openai")
        agent.client = None  # Force mock mode
        explanation = agent.explain_feature(stats)

        # Generate report with explanation
        outputs = generate_full_report(
            feature_stats=[stats],
            global_stats=global_stats,
            output_dir=str(tmp_path / "reports"),
            explanations=[explanation],
        )

        # Verify reports were created
        assert len(outputs) >= 3
        for path in outputs.values():
            assert Path(path).exists()

    def test_prompt_to_explanation_flow(self):
        """Test prompts produce valid explanations."""
        # Create formatted prompt
        prompt = format_feature_prompt(
            feature_idx=5,
            top_kmers=[("TATAAAA", 10.0)],
            consensus="TATAAAA",
            information_content=8.0,
            activation_frequency=0.1,
            example_sequences=["GTATAAAAGC"],
        )

        # Verify prompt is well-formed
        assert "Feature 5" in prompt
        assert "TATAAAA" in prompt

        # Create agent and get explanation
        agent = ExplainerAgent(backend="openai")
        agent.client = None

        stats = FeatureStats(
            feature_idx=5,
            activation_frequency=0.1,
            mean_activation=2.0,
            max_activation=5.0,
            std_activation=1.0,
            kmer_counts={"TATAAAA": 10},
        )

        explanation = agent.explain_feature(stats)

        # Mock response should parse correctly
        assert explanation.feature_idx == 5
        assert explanation.confidence in ["high", "medium", "low"]


class TestReportFormatsConsistency:
    """Tests for consistency across report formats."""

    @pytest.fixture
    def test_data(self):
        """Create test data."""
        stats = [
            FeatureStats(
                feature_idx=0,
                activation_frequency=0.1,
                mean_activation=2.0,
                max_activation=5.0,
                std_activation=1.0,
                kmer_counts={"ATCG": 10},
            )
        ]

        global_stats = GlobalStats(
            total_features=256,
            dead_features=10,
            dead_feature_fraction=0.039,
            mean_l0_sparsity=48.0,
            mean_activation_frequency=0.05,
            feature_correlation_mean=0.1,
            feature_correlation_max=0.8,
        )

        return stats, global_stats

    def test_all_formats_contain_key_info(self, test_data, tmp_path):
        """Test all formats contain key information."""
        stats, global_stats = test_data
        generator = ReportGenerator(output_dir=str(tmp_path))

        for fmt in ["json", "markdown", "html"]:
            path = generator.generate_feature_report(
                feature_stats=stats,
                global_stats=global_stats,
                format=fmt,
            )

            with open(path) as f:
                content = f.read()

            # All formats should mention total features
            assert "256" in content  # Total features
