"""Grammar Tests for DNA Sequence Features.

Implements tests to verify that discovered features and circuits
respect biological grammar rules - the combinatorial rules that
govern DNA sequence structure and regulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable, Sequence
import re

import torch
import numpy as np

from genomecircuits.models.sae import SparseAutoencoder


@dataclass
class GrammarRule:
    """A biological grammar rule to test."""

    name: str
    description: str
    pattern: Optional[str] = None  # Regex pattern
    test_fn: Optional[Callable] = None  # Custom test function
    expected_features: list[int] = field(default_factory=list)


@dataclass
class GrammarTestResult:
    """Result of a grammar test."""

    rule_name: str
    passed: bool
    score: float  # 0-1, higher is better
    details: dict = field(default_factory=dict)
    matched_features: list[int] = field(default_factory=list)


# Common DNA grammar patterns
DNA_GRAMMAR_RULES = {
    # Transcription Factor Binding Sites
    "TATA_box": GrammarRule(
        name="TATA_box",
        description="TATA box promoter element",
        pattern=r"TATA[AT]A[AT]",
    ),
    "GC_box": GrammarRule(
        name="GC_box",
        description="GC box (Sp1 binding site)",
        pattern=r"GGGCGG",
    ),
    "CAAT_box": GrammarRule(
        name="CAAT_box",
        description="CAAT box enhancer element",
        pattern=r"GG[CT]CAATCT",
    ),
    "E_box": GrammarRule(
        name="E_box",
        description="E-box (bHLH binding site)",
        pattern=r"CA[ACGT]{2}TG",
    ),

    # Splice Sites
    "donor_splice": GrammarRule(
        name="donor_splice",
        description="5' splice donor site",
        pattern=r"[ACGT]AG[GT][AT]AGT",
    ),
    "acceptor_splice": GrammarRule(
        name="acceptor_splice",
        description="3' splice acceptor site",
        pattern=r"[CT]{10,}[ACGT]AG[GT]",
    ),
    "branch_point": GrammarRule(
        name="branch_point",
        description="Branch point sequence",
        pattern=r"[CT]T[ACGT]A[CT]",
    ),

    # Structural Elements
    "poly_A_signal": GrammarRule(
        name="poly_A_signal",
        description="Polyadenylation signal",
        pattern=r"AATAAA",
    ),
    "kozak_sequence": GrammarRule(
        name="kozak_sequence",
        description="Kozak consensus sequence",
        pattern=r"[AG]CCATGG",
    ),

    # Repeat Elements
    "dinucleotide_repeat": GrammarRule(
        name="dinucleotide_repeat",
        description="Dinucleotide repeat (microsatellite)",
        pattern=r"(CA){5,}|(GT){5,}|(AT){5,}|(GC){5,}",
    ),
    "trinucleotide_repeat": GrammarRule(
        name="trinucleotide_repeat",
        description="Trinucleotide repeat",
        pattern=r"(CAG){3,}|(CTG){3,}|(CGG){3,}",
    ),
}


class GrammarTester:
    """Test features and circuits against biological grammar rules.

    Verifies that discovered features correspond to known biological
    patterns and that circuits respect regulatory logic.
    """

    def __init__(
        self,
        sae: SparseAutoencoder,
        rules: Optional[dict[str, GrammarRule]] = None,
        device: str = "cuda",
    ):
        """Initialize the grammar tester.

        Args:
            sae: Trained SparseAutoencoder.
            rules: Dictionary of grammar rules to test. Defaults to DNA_GRAMMAR_RULES.
            device: Computation device.
        """
        self.sae = sae
        self.rules = rules or DNA_GRAMMAR_RULES
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sae.to(self.device)
        self.sae.eval()

        # Cache for pattern-feature associations
        self._pattern_features: dict[str, list[int]] = {}

    def generate_test_sequences(
        self,
        rule: GrammarRule,
        n_positive: int = 100,
        n_negative: int = 100,
        context_length: int = 100,
    ) -> tuple[list[str], list[str]]:
        """Generate positive and negative test sequences for a rule.

        Args:
            rule: Grammar rule to test.
            n_positive: Number of positive examples.
            n_negative: Number of negative examples.
            context_length: Length of surrounding context.

        Returns:
            Tuple of (positive_sequences, negative_sequences).
        """
        import random

        bases = "ACGT"

        positive_seqs = []
        negative_seqs = []

        # Generate pattern instances
        if rule.pattern:
            pattern_re = re.compile(rule.pattern)

            # Generate sequences with the pattern
            for _ in range(n_positive * 10):  # Generate extra, filter later
                # Random context
                prefix = "".join(random.choices(bases, k=context_length // 2))
                suffix = "".join(random.choices(bases, k=context_length // 2))

                # Try to generate a matching pattern
                candidate = self._generate_matching_sequence(rule.pattern)
                if candidate:
                    seq = prefix + candidate + suffix
                    if pattern_re.search(seq):
                        positive_seqs.append(seq)

                if len(positive_seqs) >= n_positive:
                    break

            # Generate negative sequences (without pattern)
            for _ in range(n_negative * 2):
                seq = "".join(random.choices(bases, k=context_length + 20))
                if not pattern_re.search(seq):
                    negative_seqs.append(seq)

                if len(negative_seqs) >= n_negative:
                    break

        return positive_seqs[:n_positive], negative_seqs[:n_negative]

    def _generate_matching_sequence(self, pattern: str) -> Optional[str]:
        """Generate a sequence matching a regex pattern."""
        import random

        # Simple pattern generation - handles basic patterns
        result = []
        i = 0

        while i < len(pattern):
            c = pattern[i]

            if c == "[":
                # Character class
                end = pattern.find("]", i)
                chars = pattern[i + 1 : end]
                result.append(random.choice(chars.replace("ACGT", "ACGT")))
                i = end + 1

            elif c == "(":
                # Group - find matching paren
                depth = 1
                end = i + 1
                while depth > 0 and end < len(pattern):
                    if pattern[end] == "(":
                        depth += 1
                    elif pattern[end] == ")":
                        depth -= 1
                    end += 1

                group = pattern[i + 1 : end - 1]

                # Check for repetition
                if end < len(pattern) and pattern[end] == "{":
                    rep_end = pattern.find("}", end)
                    rep = pattern[end + 1 : rep_end]
                    if "," in rep:
                        min_rep, max_rep = rep.split(",")
                        n_rep = random.randint(int(min_rep), int(max_rep or min_rep))
                    else:
                        n_rep = int(rep)
                    result.append(group * n_rep)
                    i = rep_end + 1
                else:
                    result.append(group)
                    i = end

            elif c in "ACGT":
                result.append(c)
                i += 1

            elif c == ".":
                result.append(random.choice("ACGT"))
                i += 1

            elif c in "+*?{}|":
                i += 1  # Skip quantifiers (simplified)

            else:
                i += 1

        return "".join(result) if result else None

    @torch.no_grad()
    def test_rule(
        self,
        rule: GrammarRule,
        positive_seqs: list[str],
        negative_seqs: list[str],
        activations_positive: torch.Tensor,
        activations_negative: torch.Tensor,
    ) -> GrammarTestResult:
        """Test a grammar rule against feature activations.

        Args:
            rule: Grammar rule to test.
            positive_seqs: Sequences containing the pattern.
            negative_seqs: Sequences without the pattern.
            activations_positive: Backbone activations for positive seqs.
            activations_negative: Backbone activations for negative seqs.

        Returns:
            GrammarTestResult with test results.
        """
        # Get SAE features for positive and negative
        pos_features = self.sae.get_feature_activations(
            activations_positive.to(self.device)
        )
        neg_features = self.sae.get_feature_activations(
            activations_negative.to(self.device)
        )

        # Aggregate features (max over sequence)
        if pos_features.dim() == 3:
            pos_max = pos_features.max(dim=1).values
            neg_max = neg_features.max(dim=1).values
        else:
            pos_max = pos_features
            neg_max = neg_features

        # Find discriminative features
        pos_mean = pos_max.mean(dim=0)
        neg_mean = neg_max.mean(dim=0)

        # Compute effect size for each feature
        pooled_std = ((pos_max.var(dim=0) + neg_max.var(dim=0)) / 2).sqrt() + 1e-8
        effect_size = (pos_mean - neg_mean) / pooled_std

        # Find features strongly associated with the pattern
        threshold = 1.0  # Effect size threshold
        matched_features = (effect_size > threshold).nonzero().squeeze(-1).tolist()
        if isinstance(matched_features, int):
            matched_features = [matched_features]

        # Compute classification accuracy using top features
        if matched_features:
            top_feature = effect_size.argmax().item()
            pos_scores = pos_max[:, top_feature]
            neg_scores = neg_max[:, top_feature]

            # Simple threshold-based accuracy
            threshold_val = (pos_scores.mean() + neg_scores.mean()) / 2
            pos_correct = (pos_scores > threshold_val).float().mean().item()
            neg_correct = (neg_scores <= threshold_val).float().mean().item()
            accuracy = (pos_correct + neg_correct) / 2
        else:
            accuracy = 0.5

        # Determine if test passed
        passed = accuracy > 0.7 and len(matched_features) > 0

        return GrammarTestResult(
            rule_name=rule.name,
            passed=passed,
            score=accuracy,
            details={
                "accuracy": accuracy,
                "top_effect_size": effect_size.max().item(),
                "n_matched_features": len(matched_features),
                "top_feature": effect_size.argmax().item(),
            },
            matched_features=matched_features[:10],
        )

    def test_all_rules(
        self,
        backbone,
        batch_size: int = 16,
        n_samples: int = 100,
    ) -> dict[str, GrammarTestResult]:
        """Test all grammar rules.

        Args:
            backbone: DNA backbone model for getting activations.
            batch_size: Processing batch size.
            n_samples: Number of samples per rule.

        Returns:
            Dictionary mapping rule names to test results.
        """
        results = {}

        for rule_name, rule in self.rules.items():
            print(f"Testing rule: {rule_name}")

            # Generate test sequences
            pos_seqs, neg_seqs = self.generate_test_sequences(
                rule, n_positive=n_samples, n_negative=n_samples
            )

            if not pos_seqs or not neg_seqs:
                print(f"  Skipping {rule_name}: could not generate sequences")
                continue

            # Get activations
            pos_acts = []
            neg_acts = []

            target_layer = max(self.sae.input_dim // 768, 1) * 6  # Heuristic

            for i in range(0, len(pos_seqs), batch_size):
                batch = pos_seqs[i : i + batch_size]
                output = backbone.forward(sequences=batch, output_hidden_states=True)
                if output.hidden_states:
                    acts = output.hidden_states[min(target_layer, len(output.hidden_states) - 1)]
                else:
                    acts = output.logits
                pos_acts.append(acts.cpu())

            for i in range(0, len(neg_seqs), batch_size):
                batch = neg_seqs[i : i + batch_size]
                output = backbone.forward(sequences=batch, output_hidden_states=True)
                if output.hidden_states:
                    acts = output.hidden_states[min(target_layer, len(output.hidden_states) - 1)]
                else:
                    acts = output.logits
                neg_acts.append(acts.cpu())

            pos_acts = torch.cat(pos_acts, dim=0)
            neg_acts = torch.cat(neg_acts, dim=0)

            # Test rule
            result = self.test_rule(rule, pos_seqs, neg_seqs, pos_acts, neg_acts)
            results[rule_name] = result

            status = "PASS" if result.passed else "FAIL"
            print(f"  {status}: accuracy={result.score:.3f}, features={len(result.matched_features)}")

        return results

    def find_feature_grammar(
        self,
        feature_idx: int,
        top_sequences: list[str],
    ) -> list[str]:
        """Identify grammar patterns associated with a feature.

        Args:
            feature_idx: Feature index.
            top_sequences: Top activating sequences for the feature.

        Returns:
            List of grammar patterns found in the sequences.
        """
        found_patterns = []

        for rule_name, rule in self.rules.items():
            if rule.pattern:
                pattern_re = re.compile(rule.pattern)
                matches = sum(1 for seq in top_sequences if pattern_re.search(seq))
                frequency = matches / len(top_sequences) if top_sequences else 0

                if frequency > 0.3:  # Present in >30% of top sequences
                    found_patterns.append(f"{rule_name} ({frequency:.0%})")

        return found_patterns
