"""Benchmark Dataset Classes for GenomeCircuits Evaluation.

Provides standardized benchmark datasets with:
- Chromosome-based train/val/test splits
- GC-matched negative sampling
- Multi-task labels (ATAC, ChIP, expression)
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Literal
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from genomecircuits.data.loaders import GenomicRegion


# Standard chromosome splits
CHROMOSOME_SPLITS = {
    "train": [f"chr{i}" for i in range(1, 18)],  # chr1-17
    "val": ["chr18", "chr19"],
    "test": ["chr20", "chr21", "chr22"],
}

# Cell line configurations
CELL_LINES = {
    "K562": {
        "description": "Chronic myelogenous leukemia",
        "key_tfs": ["GATA1", "TAL1", "CTCF"],
        "tissue": "blood",
    },
    "GM12878": {
        "description": "Lymphoblastoid cell line",
        "key_tfs": ["NFKB", "PAX5", "EBF1", "CTCF"],
        "tissue": "lymphoid",
    },
    "HepG2": {
        "description": "Hepatocellular carcinoma",
        "key_tfs": ["HNF4A", "FOXA2", "CEBPB", "CTCF"],
        "tissue": "liver",
    },
}


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark dataset."""

    cell_line: str = "K562"
    window_size: int = 2048  # bp around peak center
    min_peak_size: int = 100
    gc_match_tolerance: float = 0.05
    negative_ratio: float = 1.0  # Negatives per positive
    include_atac: bool = True
    include_chip: bool = True
    chip_tfs: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.chip_tfs and self.cell_line in CELL_LINES:
            self.chip_tfs = CELL_LINES[self.cell_line]["key_tfs"]


class GCMatchedNegativeSampler:
    """Generate GC-content matched negative sequences.

    Creates background sequences with similar GC content to positive
    sequences, excluding regions near peaks.
    """

    def __init__(
        self,
        reference_path: str,
        exclusion_regions: Optional[list[GenomicRegion]] = None,
        gc_tolerance: float = 0.05,
        exclusion_distance: int = 5000,
    ):
        """Initialize sampler.

        Args:
            reference_path: Path to reference genome FASTA.
            exclusion_regions: Regions to exclude (peaks).
            gc_tolerance: GC content matching tolerance.
            exclusion_distance: Distance from peaks to exclude.
        """
        self.reference_path = Path(reference_path)
        self.gc_tolerance = gc_tolerance
        self.exclusion_distance = exclusion_distance

        # Load reference sequences
        self.reference = self._load_reference()

        # Build exclusion set
        self.excluded = set()
        if exclusion_regions:
            for region in exclusion_regions:
                for pos in range(
                    max(0, region.start - exclusion_distance),
                    region.end + exclusion_distance,
                    100,  # Resolution
                ):
                    self.excluded.add((region.chrom, pos // 100))

    def _load_reference(self) -> dict[str, str]:
        """Load reference genome from FASTA."""
        reference = {}
        current_chrom = None
        current_seq = []

        open_fn = gzip.open if self.reference_path.suffix == ".gz" else open

        with open_fn(self.reference_path, "rt") as f:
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

        return reference

    def compute_gc_content(self, sequence: str) -> float:
        """Compute GC content of a sequence."""
        if not sequence:
            return 0.0
        gc_count = sequence.count("G") + sequence.count("C")
        return gc_count / len(sequence)

    def sample_negative(
        self,
        target_gc: float,
        window_size: int,
        chromosomes: Optional[list[str]] = None,
        max_attempts: int = 100,
    ) -> Optional[tuple[str, str, int]]:
        """Sample a negative region with matching GC content.

        Args:
            target_gc: Target GC content.
            window_size: Window size in bp.
            chromosomes: Chromosomes to sample from.
            max_attempts: Maximum sampling attempts.

        Returns:
            Tuple of (chromosome, sequence, position) or None.
        """
        if chromosomes is None:
            chromosomes = list(self.reference.keys())

        for _ in range(max_attempts):
            # Sample random chromosome
            chrom = random.choice(chromosomes)
            if chrom not in self.reference:
                continue

            chrom_seq = self.reference[chrom]
            if len(chrom_seq) < window_size:
                continue

            # Sample random position
            pos = random.randint(0, len(chrom_seq) - window_size)

            # Check exclusion
            if (chrom, pos // 100) in self.excluded:
                continue

            # Extract sequence
            seq = chrom_seq[pos : pos + window_size]

            # Check for Ns
            if "N" in seq:
                continue

            # Check GC content
            gc = self.compute_gc_content(seq)
            if abs(gc - target_gc) <= self.gc_tolerance:
                return (chrom, seq, pos)

        return None

    def sample_negatives_for_positives(
        self,
        positive_regions: list[GenomicRegion],
        window_size: int,
        ratio: float = 1.0,
        chromosomes: Optional[list[str]] = None,
    ) -> list[tuple[str, str, int]]:
        """Sample negatives matched to positive regions.

        Args:
            positive_regions: Positive regions with sequences.
            window_size: Window size.
            ratio: Negatives per positive.
            chromosomes: Chromosomes to sample from.

        Returns:
            List of (chrom, sequence, position) tuples.
        """
        negatives = []
        n_target = int(len(positive_regions) * ratio)

        for region in positive_regions:
            if region.sequence:
                target_gc = self.compute_gc_content(region.sequence)
            else:
                target_gc = 0.5  # Default

            # Sample negatives for this GC content
            for _ in range(int(ratio)):
                result = self.sample_negative(target_gc, window_size, chromosomes)
                if result:
                    negatives.append(result)

                if len(negatives) >= n_target:
                    break

            if len(negatives) >= n_target:
                break

        return negatives


class BenchmarkDataset(Dataset):
    """Benchmark dataset for evaluating GenomeCircuits.

    Provides:
    - Peak-centered positive sequences
    - GC-matched negative sequences
    - Multi-task labels (ATAC, ChIP-seq)
    - Chromosome-based splits
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        split: Literal["train", "val", "test"] = "train",
        data_dir: str = "./data",
        reference_path: Optional[str] = None,
    ):
        """Initialize benchmark dataset.

        Args:
            config: Benchmark configuration.
            split: Data split (train, val, test).
            data_dir: Data directory.
            reference_path: Path to reference genome.
        """
        self.config = config
        self.split = split
        self.data_dir = Path(data_dir)
        self.reference_path = reference_path

        self.chromosomes = CHROMOSOME_SPLITS[split]

        # Load data
        self.sequences: list[str] = []
        self.labels: dict[str, list[float]] = {}
        self.metadata: list[dict] = []

        self._load_data()

    def _load_data(self):
        """Load benchmark data from files."""
        processed_dir = self.data_dir / "processed" / self.config.cell_line

        # Load sequences
        seq_file = processed_dir / "sequences" / f"{self.split}_sequences.fa"
        if seq_file.exists():
            self._load_sequences(seq_file)

        # Load labels
        if self.config.include_atac:
            atac_file = processed_dir / "labels" / f"{self.split}_atac_labels.tsv"
            if atac_file.exists():
                self.labels["atac"] = self._load_labels(atac_file)

        if self.config.include_chip:
            for tf in self.config.chip_tfs:
                chip_file = processed_dir / "labels" / f"{self.split}_{tf}_labels.tsv"
                if chip_file.exists():
                    self.labels[f"chip_{tf}"] = self._load_labels(chip_file)

    def _load_sequences(self, path: Path):
        """Load sequences from FASTA file."""
        open_fn = gzip.open if path.suffix == ".gz" else open

        current_seq = []
        current_meta = {}

        with open_fn(path, "rt") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        self.sequences.append("".join(current_seq))
                        self.metadata.append(current_meta)

                    # Parse header
                    header = line[1:]
                    parts = header.split(":")
                    current_meta = {"name": header}
                    if len(parts) >= 2:
                        current_meta["chrom"] = parts[0]
                    current_seq = []
                else:
                    current_seq.append(line)

            if current_seq:
                self.sequences.append("".join(current_seq))
                self.metadata.append(current_meta)

    def _load_labels(self, path: Path) -> list[float]:
        """Load labels from TSV file."""
        labels = []

        with open(path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    labels.append(float(parts[1]))

        return labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        item = {
            "sequence": self.sequences[idx],
            "metadata": self.metadata[idx],
        }

        # Add labels
        for label_name, label_values in self.labels.items():
            if idx < len(label_values):
                item[label_name] = label_values[idx]

        return item

    def get_dataloader(
        self,
        batch_size: int = 32,
        shuffle: Optional[bool] = None,
        num_workers: int = 4,
    ) -> DataLoader:
        """Get DataLoader for this dataset.

        Args:
            batch_size: Batch size.
            shuffle: Whether to shuffle (defaults based on split).
            num_workers: Number of workers.

        Returns:
            Configured DataLoader.
        """
        if shuffle is None:
            shuffle = self.split == "train"

        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate,
        )

    def _collate(self, batch: list[dict]) -> dict:
        """Collate batch items."""
        result = {
            "sequences": [item["sequence"] for item in batch],
            "metadata": [item["metadata"] for item in batch],
        }

        # Collate labels
        for key in self.labels.keys():
            if key in batch[0]:
                result[key] = torch.tensor([item[key] for item in batch])

        return result


class BenchmarkBuilder:
    """Build benchmark datasets from raw ENCODE data.

    Processes raw peak files and reference genome into
    train/val/test splits with GC-matched negatives.
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        data_dir: str = "./data",
        reference_path: str = "./data/reference/hg38.fa",
    ):
        """Initialize builder.

        Args:
            config: Benchmark configuration.
            data_dir: Data directory.
            reference_path: Path to reference genome.
        """
        self.config = config
        self.data_dir = Path(data_dir)
        self.reference_path = Path(reference_path)

        # Initialize GC sampler (loaded lazily)
        self._gc_sampler: Optional[GCMatchedNegativeSampler] = None

    @property
    def gc_sampler(self) -> GCMatchedNegativeSampler:
        """Get or create GC sampler."""
        if self._gc_sampler is None:
            self._gc_sampler = GCMatchedNegativeSampler(
                str(self.reference_path),
                gc_tolerance=self.config.gc_match_tolerance,
            )
        return self._gc_sampler

    def load_peaks(self, peak_file: Path) -> list[GenomicRegion]:
        """Load peaks from BED file.

        Args:
            peak_file: Path to peak BED file.

        Returns:
            List of genomic regions.
        """
        regions = []

        open_fn = gzip.open if peak_file.suffix == ".gz" else open

        with open_fn(peak_file, "rt") as f:
            for line in f:
                if line.startswith("#") or line.startswith("track"):
                    continue

                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue

                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                name = parts[3] if len(parts) > 3 else None
                score = float(parts[4]) if len(parts) > 4 else None

                # Filter by size
                if end - start < self.config.min_peak_size:
                    continue

                regions.append(GenomicRegion(
                    chrom=chrom,
                    start=start,
                    end=end,
                    name=name,
                    score=score,
                ))

        return regions

    def extract_sequences(
        self,
        regions: list[GenomicRegion],
        window_size: Optional[int] = None,
    ) -> list[GenomicRegion]:
        """Extract sequences for regions from reference.

        Args:
            regions: Genomic regions.
            window_size: Window size (default from config).

        Returns:
            Regions with sequences populated.
        """
        window_size = window_size or self.config.window_size
        half_window = window_size // 2

        reference = self.gc_sampler.reference

        result = []
        for region in regions:
            if region.chrom not in reference:
                continue

            chrom_seq = reference[region.chrom]

            # Center window on peak
            center = (region.start + region.end) // 2
            start = max(0, center - half_window)
            end = min(len(chrom_seq), center + half_window)

            seq = chrom_seq[start:end]

            # Skip sequences with too many Ns
            if seq.count("N") > len(seq) * 0.1:
                continue

            region_with_seq = GenomicRegion(
                chrom=region.chrom,
                start=start,
                end=end,
                sequence=seq,
                name=region.name,
                score=region.score,
            )
            result.append(region_with_seq)

        return result

    def split_by_chromosome(
        self,
        regions: list[GenomicRegion],
    ) -> dict[str, list[GenomicRegion]]:
        """Split regions by chromosome into train/val/test.

        Args:
            regions: All regions.

        Returns:
            Dictionary mapping split name to regions.
        """
        splits = {split: [] for split in CHROMOSOME_SPLITS}

        for region in regions:
            for split_name, chroms in CHROMOSOME_SPLITS.items():
                if region.chrom in chroms:
                    splits[split_name].append(region)
                    break

        return splits

    def build(
        self,
        atac_peaks_file: Optional[Path] = None,
        chip_peak_files: Optional[dict[str, Path]] = None,
        output_dir: Optional[Path] = None,
    ) -> dict[str, BenchmarkDataset]:
        """Build complete benchmark datasets.

        Args:
            atac_peaks_file: Path to ATAC-seq peaks.
            chip_peak_files: Dictionary of TF -> peak file.
            output_dir: Output directory.

        Returns:
            Dictionary of split -> dataset.
        """
        output_dir = output_dir or self.data_dir / "processed" / self.config.cell_line
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load and process ATAC peaks
        all_regions = []
        atac_labels = {}

        if atac_peaks_file and atac_peaks_file.exists():
            print("Loading ATAC-seq peaks...")
            atac_regions = self.load_peaks(atac_peaks_file)
            atac_regions = self.extract_sequences(atac_regions)
            print(f"  Loaded {len(atac_regions)} ATAC peaks")

            # Mark as positive
            for region in atac_regions:
                key = f"{region.chrom}:{region.start}-{region.end}"
                atac_labels[key] = 1.0

            all_regions.extend(atac_regions)

        # Generate GC-matched negatives
        if all_regions:
            print("Generating GC-matched negatives...")
            negatives = self.gc_sampler.sample_negatives_for_positives(
                all_regions,
                self.config.window_size,
                ratio=self.config.negative_ratio,
            )
            print(f"  Generated {len(negatives)} negatives")

            for chrom, seq, pos in negatives:
                region = GenomicRegion(
                    chrom=chrom,
                    start=pos,
                    end=pos + len(seq),
                    sequence=seq,
                    name="negative",
                )
                all_regions.append(region)

                key = f"{chrom}:{pos}-{pos + len(seq)}"
                atac_labels[key] = 0.0

        # Split by chromosome
        print("Splitting by chromosome...")
        splits = self.split_by_chromosome(all_regions)

        for split_name, regions in splits.items():
            print(f"  {split_name}: {len(regions)} sequences")

        # Save processed data
        print("Saving processed data...")
        self._save_processed(output_dir, splits, atac_labels)

        # Create datasets
        datasets = {}
        for split_name in splits:
            datasets[split_name] = BenchmarkDataset(
                self.config,
                split=split_name,
                data_dir=str(self.data_dir),
            )

        return datasets

    def _save_processed(
        self,
        output_dir: Path,
        splits: dict[str, list[GenomicRegion]],
        atac_labels: dict[str, float],
    ):
        """Save processed data to files."""
        seq_dir = output_dir / "sequences"
        label_dir = output_dir / "labels"
        seq_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for split_name, regions in splits.items():
            # Save sequences
            seq_file = seq_dir / f"{split_name}_sequences.fa"
            with open(seq_file, "w") as f:
                for region in regions:
                    header = f">{region.chrom}:{region.start}-{region.end}"
                    if region.name:
                        header += f"|{region.name}"
                    f.write(f"{header}\n")
                    f.write(f"{region.sequence}\n")

            # Save ATAC labels
            if atac_labels:
                label_file = label_dir / f"{split_name}_atac_labels.tsv"
                with open(label_file, "w") as f:
                    for region in regions:
                        key = f"{region.chrom}:{region.start}-{region.end}"
                        label = atac_labels.get(key, 0.0)
                        f.write(f"{key}\t{label}\n")


def create_benchmark(
    cell_line: str = "K562",
    data_dir: str = "./data",
    reference_path: str = "./data/reference/hg38.fa",
) -> dict[str, BenchmarkDataset]:
    """Create benchmark datasets for a cell line.

    Args:
        cell_line: Cell line name.
        data_dir: Data directory.
        reference_path: Reference genome path.

    Returns:
        Dictionary of split -> dataset.
    """
    config = BenchmarkConfig(cell_line=cell_line)
    builder = BenchmarkBuilder(config, data_dir, reference_path)

    # Find data files
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw" / cell_line

    atac_files = list(raw_dir.glob("*ATAC*.bed*")) + list(raw_dir.glob("*atac*.bed*"))
    atac_file = atac_files[0] if atac_files else None

    return builder.build(atac_peaks_file=atac_file)
