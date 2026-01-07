"""Data Loaders for Genomic and Epigenomic Data.

Provides PyTorch datasets for:
- DNA sequences (FASTA, BED)
- ATAC-seq accessibility data
- ChIP-seq binding data
- Gene expression data
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Sequence, Union
import gzip

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


@dataclass
class GenomicRegion:
    """A genomic region with optional data."""

    chrom: str
    start: int
    end: int
    sequence: Optional[str] = None
    strand: str = "+"
    name: Optional[str] = None
    score: Optional[float] = None
    data: Optional[dict] = None


class DNASequenceDataset(Dataset):
    """Dataset for DNA sequences.

    Supports loading from:
    - FASTA files
    - BED files (with reference genome)
    - Plain text (one sequence per line)
    - In-memory sequences
    """

    def __init__(
        self,
        sequences: Optional[Sequence[str]] = None,
        fasta_path: Optional[str] = None,
        bed_path: Optional[str] = None,
        reference_path: Optional[str] = None,
        seq_length: int = 1024,
        stride: int = 512,
        transform: Optional[Callable] = None,
    ):
        """Initialize dataset.

        Args:
            sequences: In-memory sequences.
            fasta_path: Path to FASTA file.
            bed_path: Path to BED file.
            reference_path: Path to reference genome FASTA.
            seq_length: Target sequence length.
            stride: Stride for sliding window.
            transform: Optional transform function.
        """
        self.seq_length = seq_length
        self.stride = stride
        self.transform = transform

        self.sequences: list[str] = []
        self.metadata: list[dict] = []

        if sequences is not None:
            self._load_from_memory(sequences)
        elif fasta_path:
            self._load_fasta(fasta_path)
        elif bed_path and reference_path:
            self._load_bed(bed_path, reference_path)

    def _load_from_memory(self, sequences: Sequence[str]):
        """Load sequences from memory."""
        for i, seq in enumerate(sequences):
            # Split long sequences
            if len(seq) > self.seq_length:
                for j in range(0, len(seq) - self.seq_length + 1, self.stride):
                    self.sequences.append(seq[j : j + self.seq_length])
                    self.metadata.append({"source_idx": i, "offset": j})
            else:
                # Pad short sequences
                padded = seq + "N" * (self.seq_length - len(seq))
                self.sequences.append(padded)
                self.metadata.append({"source_idx": i, "offset": 0})

    def _load_fasta(self, path: str):
        """Load sequences from FASTA file."""
        path = Path(path)
        open_fn = gzip.open if path.suffix == ".gz" else open

        current_seq = []
        current_name = None

        with open_fn(path, "rt") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        self._add_sequence("".join(current_seq), current_name)
                    current_name = line[1:].split()[0]
                    current_seq = []
                else:
                    current_seq.append(line.upper())

            if current_seq:
                self._add_sequence("".join(current_seq), current_name)

    def _add_sequence(self, seq: str, name: Optional[str] = None):
        """Add a sequence with sliding window."""
        if len(seq) > self.seq_length:
            for j in range(0, len(seq) - self.seq_length + 1, self.stride):
                self.sequences.append(seq[j : j + self.seq_length])
                self.metadata.append({"name": name, "offset": j})
        else:
            padded = seq + "N" * (self.seq_length - len(seq))
            self.sequences.append(padded)
            self.metadata.append({"name": name, "offset": 0})

    def _load_bed(self, bed_path: str, reference_path: str):
        """Load sequences from BED file with reference genome."""
        # Load reference genome
        reference = {}
        current_chrom = None
        current_seq = []

        ref_path = Path(reference_path)
        open_fn = gzip.open if ref_path.suffix == ".gz" else open

        with open_fn(ref_path, "rt") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_chrom:
                        reference[current_chrom] = "".join(current_seq)
                    current_chrom = line[1:].split()[0]
                    current_seq = []
                else:
                    current_seq.append(line.upper())
            if current_chrom:
                reference[current_chrom] = "".join(current_seq)

        # Load BED regions
        bed_path = Path(bed_path)
        open_fn = gzip.open if bed_path.suffix == ".gz" else open

        with open_fn(bed_path, "rt") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue

                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                name = parts[3] if len(parts) > 3 else None

                if chrom in reference:
                    seq = reference[chrom][start:end]
                    self._add_sequence(seq, name or f"{chrom}:{start}-{end}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        seq = self.sequences[idx]
        meta = self.metadata[idx]

        if self.transform:
            seq = self.transform(seq)

        return {
            "sequence": seq,
            "metadata": meta,
        }


class ATACSeqDataset(Dataset):
    """Dataset for ATAC-seq chromatin accessibility data.

    Loads ATAC-seq signal aligned to genomic regions.
    """

    def __init__(
        self,
        regions: list[GenomicRegion],
        signal_path: Optional[str] = None,
        signal_data: Optional[np.ndarray] = None,
        bin_size: int = 100,
        normalize: bool = True,
    ):
        """Initialize dataset.

        Args:
            regions: List of genomic regions.
            signal_path: Path to bigWig or bedGraph file.
            signal_data: Pre-loaded signal matrix (regions x bins).
            bin_size: Size of signal bins.
            normalize: Whether to normalize signal.
        """
        self.regions = regions
        self.bin_size = bin_size
        self.normalize = normalize

        if signal_data is not None:
            self.signal = torch.from_numpy(signal_data).float()
        elif signal_path:
            self.signal = self._load_signal(signal_path)
        else:
            # Generate placeholder signal
            n_bins = max(
                (r.end - r.start) // bin_size for r in regions
            )
            self.signal = torch.zeros(len(regions), n_bins)

        if self.normalize:
            self.signal = (self.signal - self.signal.mean()) / (self.signal.std() + 1e-8)

    def _load_signal(self, path: str) -> torch.Tensor:
        """Load signal from file."""
        # Simplified - would use pyBigWig in production
        signals = []

        for region in self.regions:
            n_bins = (region.end - region.start) // self.bin_size
            # Placeholder - in production, query bigWig file
            signals.append(np.zeros(n_bins))

        return torch.from_numpy(np.array(signals)).float()

    def __len__(self) -> int:
        return len(self.regions)

    def __getitem__(self, idx: int) -> dict:
        return {
            "region": self.regions[idx],
            "signal": self.signal[idx],
            "label": 1 if self.signal[idx].max() > 0.5 else 0,  # Binary accessibility
        }


class ChIPSeqDataset(Dataset):
    """Dataset for ChIP-seq transcription factor binding data.

    Loads ChIP-seq peaks and signal for TF binding prediction.
    """

    def __init__(
        self,
        regions: list[GenomicRegion],
        peak_path: Optional[str] = None,
        signal_path: Optional[str] = None,
        labels: Optional[np.ndarray] = None,
        tf_name: str = "unknown",
    ):
        """Initialize dataset.

        Args:
            regions: List of genomic regions.
            peak_path: Path to peak BED file.
            signal_path: Path to bigWig signal file.
            labels: Pre-computed binary labels.
            tf_name: Name of transcription factor.
        """
        self.regions = regions
        self.tf_name = tf_name

        if labels is not None:
            self.labels = torch.from_numpy(labels).float()
        elif peak_path:
            self.labels = self._load_peaks(peak_path)
        else:
            self.labels = torch.zeros(len(regions))

    def _load_peaks(self, path: str) -> torch.Tensor:
        """Load peak locations and create binary labels."""
        peaks = set()

        path = Path(path)
        open_fn = gzip.open if path.suffix == ".gz" else open

        with open_fn(path, "rt") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 3:
                    chrom = parts[0]
                    start = int(parts[1])
                    end = int(parts[2])
                    peaks.add((chrom, start, end))

        # Check overlap with regions
        labels = []
        for region in self.regions:
            has_peak = False
            for peak_chrom, peak_start, peak_end in peaks:
                if (
                    region.chrom == peak_chrom
                    and region.start < peak_end
                    and region.end > peak_start
                ):
                    has_peak = True
                    break
            labels.append(1.0 if has_peak else 0.0)

        return torch.tensor(labels)

    def __len__(self) -> int:
        return len(self.regions)

    def __getitem__(self, idx: int) -> dict:
        return {
            "region": self.regions[idx],
            "sequence": self.regions[idx].sequence or "",
            "label": self.labels[idx],
            "tf_name": self.tf_name,
        }


class ExpressionDataset(Dataset):
    """Dataset for gene expression data.

    Links regulatory regions to gene expression levels.
    """

    def __init__(
        self,
        regions: list[GenomicRegion],
        expression_values: np.ndarray,
        gene_names: Optional[list[str]] = None,
        log_transform: bool = True,
        normalize: bool = True,
    ):
        """Initialize dataset.

        Args:
            regions: List of regulatory regions.
            expression_values: Expression values (samples x genes or genes,).
            gene_names: Optional gene names.
            log_transform: Apply log1p transform.
            normalize: Normalize expression values.
        """
        self.regions = regions
        self.gene_names = gene_names or [f"gene_{i}" for i in range(len(regions))]

        # Handle expression values
        expr = expression_values.astype(np.float32)

        if log_transform:
            expr = np.log1p(expr)

        if normalize:
            expr = (expr - expr.mean()) / (expr.std() + 1e-8)

        self.expression = torch.from_numpy(expr).float()

    def __len__(self) -> int:
        return len(self.regions)

    def __getitem__(self, idx: int) -> dict:
        return {
            "region": self.regions[idx],
            "sequence": self.regions[idx].sequence or "",
            "expression": self.expression[idx],
            "gene_name": self.gene_names[idx],
        }


class MultiModalDataset(Dataset):
    """Combined dataset with multiple modalities.

    Aligns DNA sequences with ATAC-seq, ChIP-seq, and expression data.
    """

    def __init__(
        self,
        sequences: Sequence[str],
        atac_signal: Optional[torch.Tensor] = None,
        chip_labels: Optional[torch.Tensor] = None,
        expression: Optional[torch.Tensor] = None,
        metadata: Optional[list[dict]] = None,
    ):
        """Initialize multi-modal dataset.

        Args:
            sequences: DNA sequences.
            atac_signal: ATAC-seq signal (n_samples, n_bins).
            chip_labels: ChIP-seq labels (n_samples,) or (n_samples, n_tfs).
            expression: Expression values (n_samples,) or (n_samples, n_genes).
            metadata: Optional metadata per sample.
        """
        self.sequences = list(sequences)
        self.atac_signal = atac_signal
        self.chip_labels = chip_labels
        self.expression = expression
        self.metadata = metadata or [{}] * len(sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "sequence": self.sequences[idx],
            "metadata": self.metadata[idx],
        }

        if self.atac_signal is not None:
            item["atac"] = self.atac_signal[idx]

        if self.chip_labels is not None:
            item["chip"] = self.chip_labels[idx]

        if self.expression is not None:
            item["expression"] = self.expression[idx]

        return item


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    collate_fn: Optional[Callable] = None,
    **kwargs,
) -> DataLoader:
    """Create a DataLoader with standard settings.

    Args:
        dataset: PyTorch dataset.
        batch_size: Batch size.
        shuffle: Whether to shuffle.
        num_workers: Number of worker processes.
        collate_fn: Custom collate function.
        **kwargs: Additional DataLoader arguments.

    Returns:
        Configured DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn or default_collate,
        pin_memory=True,
        **kwargs,
    )


def default_collate(batch: list[dict]) -> dict:
    """Default collate function for genomic data."""
    result = {}

    keys = batch[0].keys()

    for key in keys:
        values = [item[key] for item in batch]

        if isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values)
        elif isinstance(values[0], str):
            result[key] = values  # Keep as list
        elif isinstance(values[0], (int, float)):
            result[key] = torch.tensor(values)
        else:
            result[key] = values  # Keep as list

    return result
