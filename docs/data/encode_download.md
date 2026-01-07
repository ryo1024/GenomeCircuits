# ENCODE Download Instructions

This guide explains how to download ATAC-seq, ChIP-seq, and other data from the ENCODE portal for GenomeCircuits benchmarking.

## ENCODE Portal Overview

The ENCODE (Encyclopedia of DNA Elements) portal provides standardized genomic data:
- URL: https://www.encodeproject.org/
- Data types: ATAC-seq, ChIP-seq, RNA-seq, Hi-C, etc.
- File formats: BED, bigWig, BAM, FASTQ

## Finding Data Files

### Using the Web Interface

1. Go to https://www.encodeproject.org/
2. Click "Data" > "Search"
3. Apply filters:
   - **Assay**: ATAC-seq, ChIP-seq, etc.
   - **Biosample**: K562, GM12878, HepG2
   - **Output type**: peaks, signal, etc.
   - **File format**: bed narrowPeak
4. Click on an experiment to see files
5. Download the "optimal IDR peaks" or "conservative IDR peaks" file

### Using the REST API

```bash
# Search for K562 ATAC-seq experiments
curl -s "https://www.encodeproject.org/search/?type=Experiment&assay_title=ATAC-seq&biosample_ontology.term_name=K562&format=json" | jq '.@graph[].accession'

# Get file list for an experiment
curl -s "https://www.encodeproject.org/experiments/ENCSR868FGK/?format=json" | jq '.files[].href'
```

## Recommended Files

### K562 Cell Line

| Assay | ENCODE ID | File ID | Description |
|-------|-----------|---------|-------------|
| ATAC-seq | ENCSR868FGK | ENCFF792NJK | IDR peaks |
| ChIP CTCF | ENCSR000DWE | ENCFF660GHM | IDR peaks |
| ChIP GATA1 | ENCSR000DKT | ENCFF632NQI | IDR peaks |
| ChIP TAL1 | ENCSR000DKU | ENCFF000YRW | IDR peaks |
| DNase-seq | ENCSR000EMT | ENCFF943PRO | Peaks |

### GM12878 Cell Line

| Assay | ENCODE ID | File ID | Description |
|-------|-----------|---------|-------------|
| ATAC-seq | ENCSR095QNB | ENCFF868WLL | IDR peaks |
| ChIP CTCF | ENCSR000DKV | ENCFF796WRU | IDR peaks |
| ChIP PAX5 | ENCSR000BGH | ENCFF000YTZ | Peaks |
| ChIP EBF1 | ENCSR000BHD | ENCFF000YSK | Peaks |

### HepG2 Cell Line

| Assay | ENCODE ID | File ID | Description |
|-------|-----------|---------|-------------|
| ATAC-seq | ENCSR042AWH | ENCFF432QPP | IDR peaks |
| ChIP HNF4A | ENCSR000BLG | ENCFF000YSW | Peaks |
| ChIP FOXA2 | ENCSR000BMS | ENCFF000YTI | Peaks |

## Download Commands

### Individual Files

```bash
# Download K562 ATAC-seq peaks
wget -O K562_ATAC_peaks.bed.gz \
  "https://www.encodeproject.org/files/ENCFF792NJK/@@download/ENCFF792NJK.bed.gz"

# Download K562 CTCF ChIP-seq peaks
wget -O K562_ChIP_CTCF.bed.gz \
  "https://www.encodeproject.org/files/ENCFF660GHM/@@download/ENCFF660GHM.bed.gz"

# Download GM12878 ATAC-seq peaks
wget -O GM12878_ATAC_peaks.bed.gz \
  "https://www.encodeproject.org/files/ENCFF868WLL/@@download/ENCFF868WLL.bed.gz"
```

### Batch Download Script

```bash
#!/bin/bash
# download_encode.sh - Download ENCODE benchmark data

OUTPUT_DIR="${1:-data/raw}"
mkdir -p "$OUTPUT_DIR"/{K562,GM12878,HepG2}

# K562 data
declare -A K562_FILES=(
    ["ATAC_peaks.bed.gz"]="ENCFF792NJK"
    ["ChIP_CTCF.bed.gz"]="ENCFF660GHM"
    ["ChIP_GATA1.bed.gz"]="ENCFF632NQI"
)

for filename in "${!K562_FILES[@]}"; do
    file_id="${K562_FILES[$filename]}"
    url="https://www.encodeproject.org/files/${file_id}/@@download/${file_id}.bed.gz"
    output="$OUTPUT_DIR/K562/$filename"

    if [ ! -f "${output%.gz}" ]; then
        echo "Downloading K562 $filename..."
        wget -q -O "$output" "$url"
        gunzip -f "$output"
    fi
done

# GM12878 data
declare -A GM12878_FILES=(
    ["ATAC_peaks.bed.gz"]="ENCFF868WLL"
    ["ChIP_CTCF.bed.gz"]="ENCFF796WRU"
)

for filename in "${!GM12878_FILES[@]}"; do
    file_id="${GM12878_FILES[$filename]}"
    url="https://www.encodeproject.org/files/${file_id}/@@download/${file_id}.bed.gz"
    output="$OUTPUT_DIR/GM12878/$filename"

    if [ ! -f "${output%.gz}" ]; then
        echo "Downloading GM12878 $filename..."
        wget -q -O "$output" "$url"
        gunzip -f "$output"
    fi
done

echo "Download complete!"
```

Save as `scripts/download_encode.sh` and run:

```bash
chmod +x scripts/download_encode.sh
./scripts/download_encode.sh data/raw
```

## File Formats

### narrowPeak (BED6+4)

ENCODE peak files use narrowPeak format:

```
chr1    9999    10500   Peak_1    500    .    15.5    5.2    4.8    250
```

| Column | Name | Description |
|--------|------|-------------|
| 1 | chrom | Chromosome |
| 2 | chromStart | Start position (0-based) |
| 3 | chromEnd | End position |
| 4 | name | Peak name |
| 5 | score | Score (0-1000) |
| 6 | strand | Strand (. for unstranded) |
| 7 | signalValue | Signal value at peak |
| 8 | pValue | -log10(p-value) |
| 9 | qValue | -log10(q-value) |
| 10 | peak | Offset of summit from chromStart |

### Reading narrowPeak in Python

```python
import pandas as pd

columns = [
    "chrom", "start", "end", "name", "score", "strand",
    "signal", "pvalue", "qvalue", "peak_offset"
]

peaks = pd.read_csv(
    "ATAC_peaks.bed",
    sep="\t",
    header=None,
    names=columns
)

# Get summit position
peaks["summit"] = peaks["start"] + peaks["peak_offset"]

print(f"Loaded {len(peaks)} peaks")
print(peaks.head())
```

## Quality Control

### Verify Downloads

```bash
# Check file integrity
gzip -t *.bed.gz

# Count peaks
zcat K562_ATAC_peaks.bed.gz | wc -l
# Expected: 100,000 - 300,000 peaks for ATAC-seq

# Check chromosome distribution
zcat K562_ATAC_peaks.bed.gz | cut -f1 | sort | uniq -c | sort -rn | head
```

### Validate Coordinates

```python
import pandas as pd

peaks = pd.read_csv("ATAC_peaks.bed", sep="\t", header=None)

# Check for valid chromosomes
valid_chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
invalid = peaks[~peaks[0].isin(valid_chroms)]
print(f"Invalid chromosomes: {len(invalid)}")

# Check coordinate consistency
invalid_coords = peaks[peaks[2] <= peaks[1]]
print(f"Invalid coordinates: {len(invalid_coords)}")
```

## Combining Multiple Experiments

For robustness, combine biological replicates:

```python
import pybedtools

# Load replicate peaks
rep1 = pybedtools.BedTool("replicate1_peaks.bed")
rep2 = pybedtools.BedTool("replicate2_peaks.bed")

# Get intersecting peaks (reproducible)
reproducible = rep1.intersect(rep2, u=True)
reproducible.saveas("reproducible_peaks.bed")

# Or merge all peaks
merged = rep1.cat(rep2).sort().merge()
merged.saveas("merged_peaks.bed")
```

## Metadata

### Get Experiment Metadata

```python
import requests
import json

def get_encode_metadata(accession):
    """Get metadata for an ENCODE experiment."""
    url = f"https://www.encodeproject.org/experiments/{accession}/?format=json"
    response = requests.get(url)
    return response.json()

# Example
metadata = get_encode_metadata("ENCSR868FGK")
print(f"Assay: {metadata['assay_title']}")
print(f"Biosample: {metadata['biosample_summary']}")
print(f"Lab: {metadata['lab']['title']}")
```

### Get File Metadata

```python
def get_file_metadata(file_id):
    """Get metadata for an ENCODE file."""
    url = f"https://www.encodeproject.org/files/{file_id}/?format=json"
    response = requests.get(url)
    return response.json()

metadata = get_file_metadata("ENCFF792NJK")
print(f"Output type: {metadata['output_type']}")
print(f"Assembly: {metadata['assembly']}")
print(f"File size: {metadata['file_size']} bytes")
```

## Troubleshooting

### Download Timeouts

```bash
# Use retries
wget --tries=5 --timeout=60 -O output.bed.gz "URL"

# Or use curl with retry
curl --retry 5 --retry-delay 10 -o output.bed.gz "URL"
```

### File Not Found

Check if the file accession is correct:

```bash
# Verify file exists
curl -s "https://www.encodeproject.org/files/ENCFF792NJK/?format=json" | jq '.status'
# Should return "released"
```

### Wrong Assembly

Ensure you're downloading hg38 (GRCh38) files, not hg19:

```python
# Check assembly in metadata
metadata = get_file_metadata("ENCFF792NJK")
assert metadata['assembly'] == 'GRCh38', "Wrong assembly!"
```

## Alternative Sources

If ENCODE is unavailable:

1. **GEO**: https://www.ncbi.nlm.nih.gov/geo/
2. **ArrayExpress**: https://www.ebi.ac.uk/arrayexpress/
3. **Roadmap Epigenomics**: https://egg2.wustl.edu/roadmap/

## References

- ENCODE Portal: https://www.encodeproject.org/help/getting-started/
- File Formats: https://www.encodeproject.org/data-standards/
- REST API: https://www.encodeproject.org/help/rest-api/
