#!/usr/bin/env python3
"""Build benchmark dataset from raw ENCODE data.

Processes ENCODE peak files into standardized benchmark datasets with:
- Peak-centered positive sequences
- GC-matched negative sequences
- Chromosome-based train/val/test splits
- Multi-task labels (ATAC, ChIP-seq)

Usage:
    python scripts/build_benchmark.py --cell-line K562 \
        --atac-peaks data/raw/K562/ENCFF558BLC.bed.gz \
        --chip-peaks CTCF:data/raw/K562/ENCFF660GHM.bed.gz \
                     GATA1:data/raw/K562/ENCFF002DBG.bed.gz \
        --reference data/reference/hg38.fa.gz \
        --output-dir data/processed
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from genomecircuits.data.benchmarks import BenchmarkBuilder, BenchmarkConfig, CELL_LINES


def parse_chip_peaks(chip_args: list[str]) -> dict[str, Path]:
    """Parse chip peaks arguments.

    Args:
        chip_args: List of "TF:path" strings.

    Returns:
        Dictionary mapping TF name to peak file path.
    """
    chip_peaks = {}
    for arg in chip_args:
        if ":" not in arg:
            print(f"Warning: Skipping invalid chip peak format: {arg}")
            print("  Expected format: TF:path (e.g., CTCF:path/to/peaks.bed)")
            continue
        tf, path = arg.split(":", 1)
        chip_peaks[tf.strip()] = Path(path.strip())
    return chip_peaks


def build_benchmark(
    cell_line: str,
    atac_peaks: Path = None,
    chip_peaks: dict[str, Path] = None,
    reference: Path = None,
    output_dir: Path = None,
    window_size: int = 2048,
    negative_ratio: float = 1.0,
    gc_tolerance: float = 0.05,
) -> dict:
    """Build benchmark dataset.

    Args:
        cell_line: Cell line name (K562, GM12878, HepG2).
        atac_peaks: Path to ATAC-seq peaks BED file.
        chip_peaks: Dictionary of TF -> ChIP-seq peaks.
        reference: Path to reference genome FASTA.
        output_dir: Output directory for processed data.
        window_size: Sequence window size (bp).
        negative_ratio: Ratio of negatives to positives.
        gc_tolerance: GC content matching tolerance.

    Returns:
        Build statistics.
    """
    print("=" * 60)
    print("GenomeCircuits Benchmark Builder")
    print("=" * 60)
    print(f"Cell line: {cell_line}")
    print(f"Window size: {window_size} bp")
    print(f"Negative ratio: {negative_ratio}")
    print(f"GC tolerance: {gc_tolerance}")
    print()

    # Create config
    chip_tfs = list(chip_peaks.keys()) if chip_peaks else []
    if not chip_tfs and cell_line in CELL_LINES:
        chip_tfs = CELL_LINES[cell_line]["key_tfs"]

    config = BenchmarkConfig(
        cell_line=cell_line,
        window_size=window_size,
        gc_match_tolerance=gc_tolerance,
        negative_ratio=negative_ratio,
        include_atac=atac_peaks is not None,
        include_chip=len(chip_tfs) > 0,
        chip_tfs=chip_tfs,
    )

    # Create builder
    builder = BenchmarkBuilder(
        config=config,
        data_dir=str(output_dir.parent) if output_dir else "./data",
        reference_path=str(reference) if reference else "./data/reference/hg38.fa.gz",
    )

    # Build datasets
    print("Building benchmark datasets...")
    print()

    datasets = builder.build(
        atac_peaks_file=atac_peaks,
        chip_peak_files=chip_peaks,
        output_dir=output_dir,
    )

    # Print summary
    print()
    print("=" * 60)
    print("Build Summary")
    print("=" * 60)

    stats = {"cell_line": cell_line, "splits": {}}

    for split_name, dataset in datasets.items():
        n_sequences = len(dataset.sequences)
        stats["splits"][split_name] = {
            "n_sequences": n_sequences,
            "labels": {k: len(v) for k, v in dataset.labels.items()},
        }

        print(f"{split_name.upper()}:")
        print(f"  Sequences: {n_sequences}")
        for label_type, labels in dataset.labels.items():
            n_positive = sum(1 for x in labels if x > 0.5)
            print(f"  {label_type}: {n_positive} positives, {len(labels) - n_positive} negatives")

    print()
    print("=" * 60)
    print("Build complete!")
    print("=" * 60)

    # Save statistics
    if output_dir:
        stats_file = output_dir / "build_stats.json"
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"\nStatistics saved to {stats_file}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Build benchmark dataset from ENCODE data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--cell-line", "-c",
        type=str,
        required=True,
        choices=["K562", "GM12878", "HepG2"],
        help="Cell line to process",
    )
    parser.add_argument(
        "--atac-peaks",
        type=str,
        help="Path to ATAC-seq peaks BED file",
    )
    parser.add_argument(
        "--chip-peaks",
        type=str,
        nargs="+",
        help="ChIP-seq peaks in format TF:path (e.g., CTCF:peaks.bed)",
    )
    parser.add_argument(
        "--reference", "-r",
        type=str,
        default="./data/reference/hg38.fa.gz",
        help="Path to reference genome FASTA",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        help="Output directory (default: data/processed/{cell_line})",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=2048,
        help="Sequence window size in bp (default: 2048)",
    )
    parser.add_argument(
        "--negative-ratio",
        type=float,
        default=1.0,
        help="Ratio of negative to positive sequences (default: 1.0)",
    )
    parser.add_argument(
        "--gc-tolerance",
        type=float,
        default=0.05,
        help="GC content matching tolerance (default: 0.05)",
    )

    args = parser.parse_args()

    # Resolve paths
    atac_peaks = Path(args.atac_peaks) if args.atac_peaks else None
    chip_peaks = parse_chip_peaks(args.chip_peaks) if args.chip_peaks else {}
    reference = Path(args.reference)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path("./data/processed") / args.cell_line

    # Validate inputs
    if atac_peaks and not atac_peaks.exists():
        print(f"Error: ATAC peaks file not found: {atac_peaks}")
        sys.exit(1)

    for tf, path in chip_peaks.items():
        if not path.exists():
            print(f"Error: ChIP peaks file not found for {tf}: {path}")
            sys.exit(1)

    if not reference.exists():
        print(f"Error: Reference genome not found: {reference}")
        print("Run: python scripts/download_encode.py --reference")
        sys.exit(1)

    # Build benchmark
    try:
        build_benchmark(
            cell_line=args.cell_line,
            atac_peaks=atac_peaks,
            chip_peaks=chip_peaks,
            reference=reference,
            output_dir=output_dir,
            window_size=args.window_size,
            negative_ratio=args.negative_ratio,
            gc_tolerance=args.gc_tolerance,
        )
    except Exception as e:
        print(f"\nError during benchmark build: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
