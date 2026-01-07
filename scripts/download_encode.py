#!/usr/bin/env python
"""Download ENCODE data for GenomeCircuits benchmarks.

Downloads ATAC-seq and ChIP-seq data from ENCODE for benchmark cell lines:
- K562 (primary benchmark)
- GM12878 (cross-cell validation)
- HepG2 (tissue-specific)

Usage:
    python scripts/download_encode.py --cell-line K562 --data-types atac chip
    python scripts/download_encode.py --all  # Download all cell lines
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional
from urllib.request import urlopen, urlretrieve
from urllib.error import HTTPError

# ENCODE file accessions for benchmark data
# These are representative files - update with specific accessions as needed
ENCODE_FILES = {
    "K562": {
        "atac": {
            "peaks": "ENCFF558BLC",  # ATAC-seq peaks
            "signal": "ENCFF159KBI",  # ATAC-seq signal
        },
        "chip": {
            "CTCF": "ENCFF660GHM",
            "GATA1": "ENCFF002DBG",
            "TAL1": "ENCFF003DAZ",
        },
    },
    "GM12878": {
        "atac": {
            "peaks": "ENCFF317XBA",
            "signal": "ENCFF846CLB",
        },
        "chip": {
            "CTCF": "ENCFF002CEL",
            "NFKB": "ENCFF002CWQ",
            "PAX5": "ENCFF003AJO",
        },
    },
    "HepG2": {
        "atac": {
            "peaks": "ENCFF412EKP",
            "signal": "ENCFF353YQO",
        },
        "chip": {
            "CTCF": "ENCFF002CWS",
            "HNF4A": "ENCFF002DAH",
            "FOXA2": "ENCFF002DBE",
        },
    },
}

# Reference genome files
REFERENCE_FILES = {
    "hg38": {
        "fasta": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
        "chrom_sizes": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
    },
}

# JASPAR motif database
JASPAR_URL = "https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"


def get_encode_url(accession: str, file_format: str = "bed") -> str:
    """Get download URL for an ENCODE file.

    Args:
        accession: ENCODE file accession (e.g., ENCFF558BLC).
        file_format: File format (bed, bigWig, etc.).

    Returns:
        Download URL.
    """
    base_url = "https://www.encodeproject.org/files"

    # Map format to extension
    extensions = {
        "bed": "bed.gz",
        "narrowPeak": "bed.gz",
        "bigWig": "bigWig",
        "bam": "bam",
    }

    ext = extensions.get(file_format, "bed.gz")
    return f"{base_url}/{accession}/@@download/{accession}.{ext}"


def download_file(
    url: str,
    output_path: Path,
    description: str = "",
    verify_md5: Optional[str] = None,
) -> bool:
    """Download a file with progress indication.

    Args:
        url: URL to download.
        output_path: Output file path.
        description: Description for progress.
        verify_md5: Optional MD5 hash to verify.

    Returns:
        True if download successful.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip if already exists
    if output_path.exists():
        print(f"  [SKIP] {output_path.name} already exists")
        return True

    print(f"  Downloading {description or url}...")

    try:
        # Download with progress
        def report_progress(block_num, block_size, total_size):
            if total_size > 0:
                pct = min(100, block_num * block_size * 100 // total_size)
                print(f"\r    Progress: {pct}%", end="", flush=True)

        urlretrieve(url, output_path, reporthook=report_progress)
        print()  # Newline after progress

        # Verify MD5 if provided
        if verify_md5:
            with open(output_path, "rb") as f:
                file_md5 = hashlib.md5(f.read()).hexdigest()
            if file_md5 != verify_md5:
                print(f"  [ERROR] MD5 mismatch: expected {verify_md5}, got {file_md5}")
                output_path.unlink()
                return False

        print(f"  [OK] Saved to {output_path}")
        return True

    except HTTPError as e:
        print(f"  [ERROR] HTTP {e.code}: {url}")
        return False
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False


def download_encode_file(
    accession: str,
    output_dir: Path,
    file_format: str = "bed",
) -> Optional[Path]:
    """Download an ENCODE file by accession.

    Args:
        accession: ENCODE file accession.
        output_dir: Output directory.
        file_format: File format.

    Returns:
        Path to downloaded file, or None if failed.
    """
    url = get_encode_url(accession, file_format)

    ext = "bed.gz" if file_format in ("bed", "narrowPeak") else file_format
    output_path = output_dir / f"{accession}.{ext}"

    success = download_file(url, output_path, f"{accession}")
    return output_path if success else None


def download_cell_line_data(
    cell_line: str,
    data_types: list[str],
    output_dir: Path,
) -> dict:
    """Download all data for a cell line.

    Args:
        cell_line: Cell line name (K562, GM12878, HepG2).
        data_types: Data types to download (atac, chip).
        output_dir: Output directory.

    Returns:
        Dictionary of downloaded files.
    """
    if cell_line not in ENCODE_FILES:
        print(f"Unknown cell line: {cell_line}")
        print(f"Available: {list(ENCODE_FILES.keys())}")
        return {}

    cell_dir = output_dir / "raw" / cell_line
    cell_dir.mkdir(parents=True, exist_ok=True)

    downloaded = {"cell_line": cell_line, "files": {}}

    for data_type in data_types:
        if data_type not in ENCODE_FILES[cell_line]:
            print(f"  No {data_type} data defined for {cell_line}")
            continue

        print(f"\n  === {data_type.upper()} data ===")

        type_files = ENCODE_FILES[cell_line][data_type]
        downloaded["files"][data_type] = {}

        for name, accession in type_files.items():
            path = download_encode_file(accession, cell_dir)
            if path:
                downloaded["files"][data_type][name] = str(path)

    return downloaded


def download_reference_genome(output_dir: Path, genome: str = "hg38") -> dict:
    """Download reference genome files.

    Args:
        output_dir: Output directory.
        genome: Genome assembly (hg38).

    Returns:
        Dictionary of downloaded files.
    """
    if genome not in REFERENCE_FILES:
        print(f"Unknown genome: {genome}")
        return {}

    ref_dir = output_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    downloaded = {"genome": genome, "files": {}}

    print(f"\n=== Reference Genome: {genome} ===")

    for name, url in REFERENCE_FILES[genome].items():
        filename = url.split("/")[-1]
        output_path = ref_dir / filename

        success = download_file(url, output_path, name)
        if success:
            downloaded["files"][name] = str(output_path)

    return downloaded


def download_jaspar(output_dir: Path) -> Optional[Path]:
    """Download JASPAR motif database.

    Args:
        output_dir: Output directory.

    Returns:
        Path to downloaded file.
    """
    ref_dir = output_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    output_path = ref_dir / "JASPAR2024_CORE_vertebrates.meme"

    print("\n=== JASPAR Motif Database ===")
    success = download_file(JASPAR_URL, output_path, "JASPAR 2024")

    return output_path if success else None


def create_manifest(output_dir: Path, downloads: list[dict]) -> Path:
    """Create a manifest file of downloaded data.

    Args:
        output_dir: Output directory.
        downloads: List of download results.

    Returns:
        Path to manifest file.
    """
    manifest_path = output_dir / "manifest.json"

    manifest = {
        "created": str(Path(__file__).name),
        "downloads": downloads,
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nManifest saved to {manifest_path}")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description="Download ENCODE data for GenomeCircuits benchmarks"
    )

    parser.add_argument(
        "--cell-line", "-c",
        type=str,
        choices=["K562", "GM12878", "HepG2"],
        help="Cell line to download",
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Download all cell lines",
    )
    parser.add_argument(
        "--data-types", "-d",
        type=str,
        nargs="+",
        default=["atac", "chip"],
        choices=["atac", "chip"],
        help="Data types to download",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Download reference genome (hg38)",
    )
    parser.add_argument(
        "--jaspar",
        action="store_true",
        help="Download JASPAR motif database",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="./data",
        help="Output directory",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GenomeCircuits ENCODE Data Downloader")
    print("=" * 60)
    print(f"Output directory: {output_dir.absolute()}")

    downloads = []

    # Download cell line data
    if args.all:
        cell_lines = list(ENCODE_FILES.keys())
    elif args.cell_line:
        cell_lines = [args.cell_line]
    else:
        cell_lines = []

    for cell_line in cell_lines:
        print(f"\n=== Cell Line: {cell_line} ===")
        result = download_cell_line_data(cell_line, args.data_types, output_dir)
        downloads.append(result)

    # Download reference genome
    if args.reference:
        result = download_reference_genome(output_dir)
        downloads.append(result)

    # Download JASPAR
    if args.jaspar:
        jaspar_path = download_jaspar(output_dir)
        if jaspar_path:
            downloads.append({"jaspar": str(jaspar_path)})

    # Create manifest
    if downloads:
        create_manifest(output_dir, downloads)

    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)

    # Print next steps
    print("\nNext steps:")
    print("1. Process peaks into sequences:")
    print("   python scripts/prepare_benchmark.py --cell-line K562")
    print("2. Train SAE on benchmark data:")
    print("   python scripts/train_sae.py --data-path data/processed/K562/sequences.fa")


if __name__ == "__main__":
    main()
