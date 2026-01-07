"""Motif Analysis Module.

Analyzes sequence motifs associated with SAE features:
- K-mer enrichment analysis
- Position weight matrix extraction
- Motif comparison with known databases
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from genomecircuits.models.sae import SparseAutoencoder


@dataclass
class Motif:
    """A sequence motif."""

    consensus: str
    pwm: np.ndarray  # (length, 4) position weight matrix
    information_content: float
    frequency: float
    n_occurrences: int
    example_sequences: list[str] = field(default_factory=list)


@dataclass
class FeatureMotif:
    """Motif associated with an SAE feature."""

    feature_idx: int
    motifs: list[Motif]
    top_kmers: list[tuple[str, float]]
    enriched_bases: dict[int, str]  # Position -> enriched base


class MotifAnalyzer:
    """Analyze motifs associated with SAE features.

    Extracts sequence motifs from top-activating sequences
    for each feature.
    """

    def __init__(
        self,
        sae: SparseAutoencoder,
        kmer_sizes: list[int] = [6, 8, 10],
        device: str = "cuda",
    ):
        """Initialize motif analyzer.

        Args:
            sae: Trained SparseAutoencoder.
            kmer_sizes: K-mer sizes to analyze.
            device: Computation device.
        """
        self.sae = sae
        self.kmer_sizes = kmer_sizes
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sae.to(self.device)
        self.sae.eval()

        # Base encoding
        self.base_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
        self.idx_to_base = {v: k for k, v in self.base_to_idx.items() if v < 4}

    def extract_top_sequences(
        self,
        activations: torch.Tensor,
        sequences: Sequence[str],
        feature_idx: int,
        top_k: int = 100,
        context_size: int = 20,
    ) -> list[str]:
        """Extract top-activating sequences for a feature.

        Args:
            activations: Model activations.
            sequences: DNA sequences.
            feature_idx: Feature index.
            top_k: Number of top sequences.
            context_size: Context around activation peak.

        Returns:
            List of top-activating sequence contexts.
        """
        activations = activations.to(self.device)

        with torch.no_grad():
            features = self.sae.get_feature_activations(activations)

        # Get feature activations
        feat_acts = features[:, :, feature_idx] if features.dim() == 3 else features[:, feature_idx]

        if feat_acts.dim() == 1:
            # Just batch dimension - get top samples
            top_vals, top_idx = torch.topk(feat_acts, min(top_k, len(feat_acts)))
            return [sequences[i] for i in top_idx.cpu().tolist()]

        # Has sequence dimension - get top positions
        contexts = []

        for batch_idx in range(feat_acts.shape[0]):
            seq = sequences[batch_idx]
            batch_acts = feat_acts[batch_idx]

            # Find peak positions
            top_vals, top_pos = torch.topk(
                batch_acts,
                min(5, batch_acts.shape[0])
            )

            for val, pos in zip(top_vals.cpu().tolist(), top_pos.cpu().tolist()):
                if val <= 0:
                    continue

                # Approximate base position (assuming 6-mer tokenization)
                base_pos = pos * 6

                # Extract context
                start = max(0, base_pos - context_size)
                end = min(len(seq), base_pos + context_size)
                context = seq[start:end]

                if len(context) >= context_size:
                    contexts.append(context)

                if len(contexts) >= top_k:
                    break

            if len(contexts) >= top_k:
                break

        return contexts[:top_k]

    def compute_kmer_enrichment(
        self,
        foreground: list[str],
        background: Optional[list[str]] = None,
        k: int = 6,
    ) -> list[tuple[str, float]]:
        """Compute k-mer enrichment in foreground vs background.

        Args:
            foreground: Foreground sequences.
            background: Background sequences (None = uniform).
            k: K-mer size.

        Returns:
            List of (kmer, enrichment_score) tuples, sorted by enrichment.
        """
        # Count foreground k-mers
        fg_counts = Counter()
        for seq in foreground:
            for i in range(len(seq) - k + 1):
                kmer = seq[i : i + k]
                if "N" not in kmer:
                    fg_counts[kmer] += 1

        fg_total = sum(fg_counts.values())
        if fg_total == 0:
            return []

        # Background frequencies
        if background:
            bg_counts = Counter()
            for seq in background:
                for i in range(len(seq) - k + 1):
                    kmer = seq[i : i + k]
                    if "N" not in kmer:
                        bg_counts[kmer] += 1
            bg_total = sum(bg_counts.values())
        else:
            # Uniform background
            n_kmers = 4**k
            bg_total = n_kmers

        # Compute enrichment
        enrichments = []
        for kmer, fg_count in fg_counts.items():
            fg_freq = fg_count / fg_total

            if background:
                bg_freq = (bg_counts.get(kmer, 0) + 1) / (bg_total + 4**k)  # Smoothing
            else:
                bg_freq = 1 / (4**k)

            enrichment = np.log2((fg_freq + 1e-10) / (bg_freq + 1e-10))
            enrichments.append((kmer, enrichment))

        # Sort by enrichment
        enrichments.sort(key=lambda x: -x[1])

        return enrichments

    def build_pwm(
        self,
        sequences: list[str],
        align_center: bool = True,
    ) -> np.ndarray:
        """Build position weight matrix from sequences.

        Args:
            sequences: Aligned sequences.
            align_center: Align sequences by center.

        Returns:
            PWM of shape (length, 4).
        """
        if not sequences:
            return np.zeros((1, 4))

        # Find common length
        if align_center:
            min_len = min(len(s) for s in sequences)
            # Trim to common length, centered
            aligned = []
            for seq in sequences:
                start = (len(seq) - min_len) // 2
                aligned.append(seq[start : start + min_len])
            sequences = aligned

        length = len(sequences[0])
        counts = np.zeros((length, 4))

        for seq in sequences:
            for i, base in enumerate(seq[:length]):
                if base in self.base_to_idx and self.base_to_idx[base] < 4:
                    counts[i, self.base_to_idx[base]] += 1

        # Add pseudocounts
        counts += 0.1

        # Normalize to frequencies
        pwm = counts / counts.sum(axis=1, keepdims=True)

        return pwm

    def pwm_to_consensus(self, pwm: np.ndarray, threshold: float = 0.5) -> str:
        """Convert PWM to consensus sequence.

        Args:
            pwm: Position weight matrix.
            threshold: Threshold for calling a base.

        Returns:
            Consensus sequence (IUPAC codes).
        """
        iupac = {
            (0,): "A",
            (1,): "C",
            (2,): "G",
            (3,): "T",
            (0, 1): "M",
            (0, 2): "R",
            (0, 3): "W",
            (1, 2): "S",
            (1, 3): "Y",
            (2, 3): "K",
            (0, 1, 2): "V",
            (0, 1, 3): "H",
            (0, 2, 3): "D",
            (1, 2, 3): "B",
            (0, 1, 2, 3): "N",
        }

        consensus = []
        for pos in pwm:
            # Get bases above threshold
            above_threshold = tuple(i for i, p in enumerate(pos) if p >= threshold)

            if not above_threshold:
                # Just use max
                above_threshold = (np.argmax(pos),)

            code = iupac.get(above_threshold, "N")
            consensus.append(code)

        return "".join(consensus)

    def compute_information_content(self, pwm: np.ndarray) -> float:
        """Compute information content of PWM.

        Args:
            pwm: Position weight matrix.

        Returns:
            Total information content in bits.
        """
        # Shannon entropy
        entropy = -np.sum(pwm * np.log2(pwm + 1e-10), axis=1)

        # Max entropy for 4 bases = 2 bits
        ic = 2 - entropy

        return float(ic.sum())

    def analyze_feature(
        self,
        activations: torch.Tensor,
        sequences: Sequence[str],
        feature_idx: int,
        background_seqs: Optional[list[str]] = None,
    ) -> FeatureMotif:
        """Analyze motifs for a single feature.

        Args:
            activations: Model activations.
            sequences: DNA sequences.
            feature_idx: Feature index to analyze.
            background_seqs: Background sequences for enrichment.

        Returns:
            FeatureMotif with analysis results.
        """
        # Get top sequences
        top_seqs = self.extract_top_sequences(
            activations, sequences, feature_idx, top_k=100
        )

        if not top_seqs:
            return FeatureMotif(
                feature_idx=feature_idx,
                motifs=[],
                top_kmers=[],
                enriched_bases={},
            )

        # K-mer enrichment
        all_kmers = []
        for k in self.kmer_sizes:
            kmers = self.compute_kmer_enrichment(top_seqs, background_seqs, k)
            all_kmers.extend(kmers[:10])

        # Sort by enrichment
        all_kmers.sort(key=lambda x: -x[1])
        top_kmers = all_kmers[:20]

        # Build PWM from top sequences
        pwm = self.build_pwm(top_seqs[:50])
        consensus = self.pwm_to_consensus(pwm)
        ic = self.compute_information_content(pwm)

        motif = Motif(
            consensus=consensus,
            pwm=pwm,
            information_content=ic,
            frequency=len(top_seqs) / len(sequences),
            n_occurrences=len(top_seqs),
            example_sequences=top_seqs[:10],
        )

        # Find enriched bases per position
        enriched_bases = {}
        for pos in range(pwm.shape[0]):
            max_idx = np.argmax(pwm[pos])
            if pwm[pos, max_idx] > 0.5:
                enriched_bases[pos] = self.idx_to_base[max_idx]

        return FeatureMotif(
            feature_idx=feature_idx,
            motifs=[motif],
            top_kmers=top_kmers,
            enriched_bases=enriched_bases,
        )

    def analyze_all_features(
        self,
        activations: torch.Tensor,
        sequences: Sequence[str],
        max_features: int = 100,
        background_seqs: Optional[list[str]] = None,
        show_progress: bool = True,
    ) -> list[FeatureMotif]:
        """Analyze motifs for all features.

        Args:
            activations: Model activations.
            sequences: DNA sequences.
            max_features: Maximum features to analyze.
            background_seqs: Background sequences.
            show_progress: Show progress bar.

        Returns:
            List of FeatureMotif results.
        """
        n_features = min(max_features, self.sae.hidden_dim)

        results = []
        iterator = range(n_features)

        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="Analyzing motifs")

        for feat_idx in iterator:
            result = self.analyze_feature(
                activations, sequences, feat_idx, background_seqs
            )
            results.append(result)

        return results

    def compare_to_jaspar(
        self,
        pwm: np.ndarray,
        jaspar_path: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """Compare PWM to JASPAR database motifs.

        Args:
            pwm: Position weight matrix to compare.
            jaspar_path: Path to JASPAR database file.

        Returns:
            List of (motif_name, similarity_score) tuples.
        """
        # Simplified - would load JASPAR in production
        # Using some common TF binding motifs as examples

        known_motifs = {
            "TATA_box": np.array([
                [0.1, 0.1, 0.1, 0.7],  # T
                [0.7, 0.1, 0.1, 0.1],  # A
                [0.1, 0.1, 0.1, 0.7],  # T
                [0.7, 0.1, 0.1, 0.1],  # A
                [0.4, 0.1, 0.1, 0.4],  # W
                [0.7, 0.1, 0.1, 0.1],  # A
            ]),
            "Sp1_GC_box": np.array([
                [0.1, 0.1, 0.7, 0.1],  # G
                [0.1, 0.1, 0.7, 0.1],  # G
                [0.1, 0.7, 0.1, 0.1],  # C
                [0.1, 0.1, 0.7, 0.1],  # G
                [0.1, 0.1, 0.7, 0.1],  # G
            ]),
            "E_box": np.array([
                [0.1, 0.7, 0.1, 0.1],  # C
                [0.7, 0.1, 0.1, 0.1],  # A
                [0.25, 0.25, 0.25, 0.25],  # N
                [0.25, 0.25, 0.25, 0.25],  # N
                [0.1, 0.1, 0.1, 0.7],  # T
                [0.1, 0.1, 0.7, 0.1],  # G
            ]),
        }

        matches = []

        for name, ref_pwm in known_motifs.items():
            # Compute similarity (Pearson correlation of flattened PWMs)
            min_len = min(len(pwm), len(ref_pwm))
            pwm_flat = pwm[:min_len].flatten()
            ref_flat = ref_pwm[:min_len].flatten()

            # Pearson correlation
            corr = np.corrcoef(pwm_flat, ref_flat)[0, 1]
            matches.append((name, float(corr)))

        # Sort by similarity
        matches.sort(key=lambda x: -x[1])

        return matches


def extract_feature_motifs(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    sequences: Sequence[str],
    max_features: int = 100,
    device: str = "cuda",
) -> list[FeatureMotif]:
    """Convenience function for motif extraction.

    Args:
        sae: Trained SparseAutoencoder.
        activations: Model activations.
        sequences: DNA sequences.
        max_features: Maximum features to analyze.
        device: Computation device.

    Returns:
        List of FeatureMotif results.
    """
    analyzer = MotifAnalyzer(sae, device=device)
    return analyzer.analyze_all_features(activations, sequences, max_features)
