# Benchmark Data Setup Guide

This guide covers setting up benchmark data for validating GenomeCircuits on human cell lines.

## Overview

GenomeCircuits uses three human cell lines for benchmarking:

| Cell Line | Type | Key TFs | Primary Use |
|-----------|------|---------|-------------|
| **K562** | Chronic myelogenous leukemia | GATA1, TAL1, CTCF | Primary benchmark |
| **GM12878** | Lymphoblastoid (B-cell) | NFKB, PAX5, EBF1 | Cross-cell validation |
| **HepG2** | Hepatocellular carcinoma | HNF4A, FOXA2, CEBPB | Tissue-specific tests |

## Directory Structure

After setup, your data directory should look like:

```
data/
├── raw/
│   ├── K562/
│   │   ├── ATAC_peaks.bed           # ATAC-seq peaks
│   │   ├── ChIP_CTCF.bed            # ChIP-seq peaks
│   │   ├── ChIP_GATA1.bed
│   │   └── ...
│   ├── GM12878/
│   │   ├── ATAC_peaks.bed
│   │   └── ...
│   ├── HepG2/
│   │   └── ...
│   └── reference/
│       ├── hg38.fa                  # Reference genome
│       └── hg38.fa.fai              # FASTA index
├── processed/
│   ├── sequences/
│   │   ├── K562_positives.fa        # Peak-centered 2kb windows
│   │   └── K562_negatives.fa        # GC-matched background
│   └── labels/
│       ├── K562_ATAC_labels.tsv
│       └── K562_ChIP_labels.tsv
├── splits/
│   ├── train_chroms.txt             # chr1-17
│   ├── val_chroms.txt               # chr18-19
│   └── test_chroms.txt              # chr20-22
└── motifs/
    └── JASPAR2024_CORE_vertebrates.meme
```

## Quick Setup

### Automated Download Script

```bash
# Download all benchmark data (requires ~50GB storage)
python scripts/download_benchmark_data.py --cell-lines K562,GM12878 --output data/

# Download minimal set for testing
python scripts/download_benchmark_data.py --cell-lines K562 --minimal --output data/
```

## Manual Setup

### Step 1: Download Reference Genome

```bash
# Create directories
mkdir -p data/raw/reference

# Download hg38 from UCSC
wget -P data/raw/reference/ \
  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz

# Decompress
gunzip data/raw/reference/hg38.fa.gz

# Index with samtools
samtools faidx data/raw/reference/hg38.fa
```

### Step 2: Download ATAC-seq Data

See [ENCODE Download Instructions](encode_download.md) for detailed steps.

```bash
# K562 ATAC-seq peaks
mkdir -p data/raw/K562
wget -O data/raw/K562/ATAC_peaks.bed.gz \
  "https://www.encodeproject.org/files/ENCFF792NJK/@@download/ENCFF792NJK.bed.gz"
gunzip data/raw/K562/ATAC_peaks.bed.gz

# GM12878 ATAC-seq peaks
mkdir -p data/raw/GM12878
wget -O data/raw/GM12878/ATAC_peaks.bed.gz \
  "https://www.encodeproject.org/files/ENCFF868WLL/@@download/ENCFF868WLL.bed.gz"
gunzip data/raw/GM12878/ATAC_peaks.bed.gz
```

### Step 3: Download ChIP-seq Data

Download TF ChIP-seq peaks for validation:

```bash
# K562 CTCF ChIP-seq
wget -O data/raw/K562/ChIP_CTCF.bed.gz \
  "https://www.encodeproject.org/files/ENCFF660GHM/@@download/ENCFF660GHM.bed.gz"
gunzip data/raw/K562/ChIP_CTCF.bed.gz

# K562 GATA1 ChIP-seq
wget -O data/raw/K562/ChIP_GATA1.bed.gz \
  "https://www.encodeproject.org/files/ENCFF632NQI/@@download/ENCFF632NQI.bed.gz"
gunzip data/raw/K562/ChIP_GATA1.bed.gz
```

### Step 4: Download Motif Database

```bash
mkdir -p data/motifs

# JASPAR 2024 vertebrate core motifs
wget -O data/motifs/JASPAR2024_CORE_vertebrates.meme \
  "https://jaspar.genereg.net/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt"
```

### Step 5: Create Chromosome Splits

```bash
mkdir -p data/splits

# Training chromosomes (chr1-17)
echo -e "chr1\nchr2\nchr3\nchr4\nchr5\nchr6\nchr7\nchr8\nchr9\nchr10\nchr11\nchr12\nchr13\nchr14\nchr15\nchr16\nchr17" > data/splits/train_chroms.txt

# Validation chromosomes (chr18-19)
echo -e "chr18\nchr19" > data/splits/val_chroms.txt

# Test chromosomes (chr20-22)
echo -e "chr20\nchr21\nchr22" > data/splits/test_chroms.txt
```

## Processing Data

### Extract Sequences from Peaks

```python
from genomecircuits.data.loaders import BenchmarkDataset

# Load reference genome
reference = "data/raw/reference/hg38.fa"

# Extract 2kb windows centered on ATAC peaks
dataset = BenchmarkDataset.from_bed(
    bed_path="data/raw/K562/ATAC_peaks.bed",
    reference_path=reference,
    window_size=2048,
    center_on_summit=True,
)

# Save to FASTA
dataset.to_fasta("data/processed/sequences/K562_ATAC.fa")
```

### Generate GC-Matched Negatives

```python
# Generate background sequences matched for GC content
negatives = dataset.generate_gc_matched_negatives(
    n_negatives=len(dataset),
    reference_path=reference,
    exclude_regions="data/raw/K562/ATAC_peaks.bed",
)

negatives.to_fasta("data/processed/sequences/K562_negatives.fa")
```

### Create Labels

```python
import pandas as pd

# Binary labels for ATAC
labels = pd.DataFrame({
    "sequence_id": dataset.sequence_ids,
    "chromosome": dataset.chromosomes,
    "start": dataset.starts,
    "end": dataset.ends,
    "label": [1] * len(dataset),  # All positives
})

# Add negatives
neg_labels = pd.DataFrame({
    "sequence_id": negatives.sequence_ids,
    "chromosome": negatives.chromosomes,
    "start": negatives.starts,
    "end": negatives.ends,
    "label": [0] * len(negatives),
})

# Combine and save
all_labels = pd.concat([labels, neg_labels])
all_labels.to_csv("data/processed/labels/K562_ATAC_labels.tsv", sep="\t", index=False)
```

## Using Benchmark Data

### Load for Training

```python
from genomecircuits.data.loaders import BenchmarkDataset

# Load processed dataset
dataset = BenchmarkDataset(
    sequences_path="data/processed/sequences/K562_ATAC.fa",
    labels_path="data/processed/labels/K562_ATAC_labels.tsv",
    splits_dir="data/splits/",
)

# Get train/val/test splits
train_data = dataset.get_split("train")
val_data = dataset.get_split("val")
test_data = dataset.get_split("test")

print(f"Train: {len(train_data)} sequences")
print(f"Val: {len(val_data)} sequences")
print(f"Test: {len(test_data)} sequences")
```

### Load Multiple Modalities

```python
# Load with multiple ChIP labels
dataset = BenchmarkDataset(
    sequences_path="data/processed/sequences/K562_ATAC.fa",
    labels_path="data/processed/labels/K562_ATAC_labels.tsv",
    chip_labels={
        "CTCF": "data/raw/K562/ChIP_CTCF.bed",
        "GATA1": "data/raw/K562/ChIP_GATA1.bed",
    },
)

# Get labels
sequences, atac_labels, chip_labels = dataset.get_data_with_chip()

print(f"CTCF positive rate: {chip_labels['CTCF'].mean():.2%}")
print(f"GATA1 positive rate: {chip_labels['GATA1'].mean():.2%}")
```

## Validation Metrics

### Target Performance

| Metric | Target | Excellent |
|--------|--------|-----------|
| ATAC probe AUROC | > 0.75 | > 0.85 |
| ChIP probe AUROC | > 0.70 | > 0.80 |
| Motif recovery | > 80% | > 90% |
| Circuit faithfulness | > 0.5 | > 0.7 |

### Running Benchmarks

```python
from genomecircuits.data.benchmarks import run_benchmark

results = run_benchmark(
    sae=sae,
    backbone=backbone,
    dataset=dataset,
    metrics=["atac_auroc", "chip_auroc", "motif_recovery"],
)

print(f"ATAC AUROC: {results['atac_auroc']:.3f}")
print(f"CTCF AUROC: {results['chip_CTCF_auroc']:.3f}")
print(f"Motif recovery: {results['motif_recovery']:.1%}")
```

## Storage Requirements

| Data Type | Size |
|-----------|------|
| hg38 reference | ~3.1 GB |
| ATAC peaks (per cell line) | ~5-50 MB |
| ChIP peaks (per TF) | ~1-10 MB |
| Processed sequences | ~500 MB - 2 GB |
| Total (3 cell lines) | ~15-20 GB |

## Troubleshooting

### Download Failures

ENCODE files may be temporarily unavailable:

```bash
# Retry with wget
wget --retry-connrefused --waitretry=10 -O output.bed.gz "URL"
```

### Memory Issues

Process large files in chunks:

```python
dataset = BenchmarkDataset.from_bed(
    bed_path="large_peaks.bed",
    reference_path=reference,
    chunk_size=10000,  # Process 10K peaks at a time
)
```

### Coordinate Systems

ENCODE uses 0-based, half-open coordinates (BED format):
- Start: 0-based, inclusive
- End: 0-based, exclusive

```python
# BED: chr1  100  200  means positions 100-199 (100 bp)
length = end - start
```

## Next Steps

1. Download data following this guide
2. Process into training format
3. Train SAE on sequences
4. Validate with benchmark metrics
5. Compare across cell lines

For ENCODE-specific download details, see [ENCODE Download Instructions](encode_download.md).
