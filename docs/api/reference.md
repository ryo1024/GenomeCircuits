# GenomeCircuits API Reference

**Version:** 0.1.0

Complete API reference for all GenomeCircuits modules, classes, and functions.

---

## Table of Contents

- [Configuration](#configuration)
- [Models](#models)
  - [Backbone](#backbone)
  - [Sparse Autoencoders](#sparse-autoencoders)
  - [Activation Cache](#activation-cache)
  - [SAE Trainer](#sae-trainer)
  - [Feature Statistics](#feature-statistics)
  - [Probes](#probes)
  - [Multi-GPU Support](#multi-gpu-support)
- [Circuits](#circuits)
  - [Circuit Discovery](#circuit-discovery)
  - [Grammar Testing](#grammar-testing)
  - [Causal Interventions](#causal-interventions)
- [Data](#data)
  - [Data Loaders](#data-loaders)
  - [Benchmark Datasets](#benchmark-datasets)
- [Alignment](#alignment)
  - [Multi-Modal Alignment](#multi-modal-alignment)
  - [Motif Analysis](#motif-analysis)
- [Agents](#agents)
  - [Explainer Agent](#explainer-agent)
  - [Prompts](#prompts)
  - [Report Generation](#report-generation)

---

## Configuration

### `genomecircuits.config`

Configuration management for GenomeCircuits.

#### Classes

##### `Config`

Master configuration container.

```python
@dataclass
class Config:
    backbone: BackboneConfig
    sae: SAEConfig
    circuits: CircuitConfig
    alignment: AlignmentConfig
    training: TrainingConfig
    output_dir: str = "outputs"
    seed: int = 42
```

**Attributes:**
- `backbone` (BackboneConfig): Backbone model configuration
- `sae` (SAEConfig): SAE architecture configuration
- `circuits` (CircuitConfig): Circuit discovery settings
- `alignment` (AlignmentConfig): Multi-modal alignment settings
- `training` (TrainingConfig): Training hyperparameters
- `output_dir` (str): Output directory path. Default: "outputs"
- `seed` (int): Random seed. Default: 42

##### `BackboneConfig`

Configuration for genomic backbone models.

```python
@dataclass
class BackboneConfig:
    model_name: str = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
    device: str = "cuda"
    cache_dir: Optional[str] = None
    layers_to_cache: Optional[List[int]] = None
    use_full_model: bool = False
```

**Attributes:**
- `model_name` (str): HuggingFace model identifier
- `device` (str): Device to load model on ("cuda" or "cpu")
- `cache_dir` (Optional[str]): Directory to cache model files
- `layers_to_cache` (Optional[List[int]]): Specific layers to extract. If None, caches all
- `use_full_model` (bool): Whether to load full model or embeddings only

##### `SAEConfig`

Configuration for Sparse Autoencoder.

```python
@dataclass
class SAEConfig:
    input_dim: int = 1024
    hidden_dim: int = 16384
    sparsity_type: str = "topk"
    k: int = 64
    l1_coef: float = 1e-3
    tied_weights: bool = False
    normalize_decoder: bool = True
```

**Attributes:**
- `input_dim` (int): Input dimension (must match backbone hidden size)
- `hidden_dim` (int): Number of latent features. Typically 8-32x input_dim
- `sparsity_type` (str): "topk" or "l1"
- `k` (int): Number of active features for TopK sparsity
- `l1_coef` (float): L1 regularization coefficient for L1 sparsity
- `tied_weights` (bool): Tie encoder/decoder weights (decoder = encoder.T)
- `normalize_decoder` (bool): Normalize decoder columns to unit norm

##### `TrainingConfig`

Training hyperparameters.

```python
@dataclass
class TrainingConfig:
    batch_size: int = 32
    num_epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    eval_frequency: int = 500
    save_frequency: int = 1000
    use_wandb: bool = False
    wandb_project: Optional[str] = None
```

**Attributes:**
- `batch_size` (int): Training batch size
- `num_epochs` (int): Number of training epochs
- `learning_rate` (float): Initial learning rate
- `weight_decay` (float): Weight decay (L2 regularization)
- `warmup_steps` (int): Linear warmup steps for learning rate
- `eval_frequency` (int): Evaluate every N training steps
- `save_frequency` (int): Save checkpoint every N steps
- `use_wandb` (bool): Enable Weights & Biases logging
- `wandb_project` (Optional[str]): W&B project name

#### Functions

##### `load_config(path: str) -> Config`

Load configuration from YAML file.

**Parameters:**
- `path` (str): Path to YAML config file

**Returns:**
- `Config`: Loaded configuration object

**Example:**
```python
from genomecircuits import load_config

config = load_config("configs/default.yaml")
```

---

## Models

### Backbone

#### `genomecircuits.models.backbone.DNABackbone`

Wrapper for genomic foundation models from HuggingFace.

##### Constructor

```python
DNABackbone(
    config: Optional[BackboneConfig] = None,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    cache_dir: Optional[str] = None,
    layers_to_cache: Optional[List[int]] = None,
)
```

**Parameters:**
- `config` (Optional[BackboneConfig]): Configuration object
- `model_name` (Optional[str]): Override model name from config
- `device` (Optional[str]): Override device from config
- `cache_dir` (Optional[str]): Override cache directory
- `layers_to_cache` (Optional[List[int]]): Specific layers to extract

**Supported Models:**
- Nucleotide Transformer (500M, 2.5B)
- DNABERT-2
- Enformer
- HyenaDNA

##### Methods

###### `forward(sequences: Union[str, List[str]], return_all_layers: bool = False) -> torch.Tensor`

Extract activations from DNA sequences.

**Parameters:**
- `sequences` (Union[str, List[str]]): DNA sequence(s)
- `return_all_layers` (bool): Return all layers vs. specified layers

**Returns:**
- `torch.Tensor`: Activations of shape `(batch, seq_len, hidden_dim)` or `(batch, seq_len, num_layers, hidden_dim)`

**Example:**
```python
from genomecircuits import DNABackbone

backbone = DNABackbone(model_name="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species")
sequences = ["ATCGATCG", "GCTAGCTA"]
activations = backbone(sequences)  # Shape: (2, 8, 1024)
```

###### `get_hidden_size() -> int`

Get hidden dimension of the model.

**Returns:**
- `int`: Hidden dimension

###### `get_num_layers() -> int`

Get number of layers in the model.

**Returns:**
- `int`: Number of layers

---

### Sparse Autoencoders

#### `genomecircuits.models.sae.SparseAutoencoder`

Sparse Autoencoder for extracting interpretable features from activations.

##### Constructor

```python
SparseAutoencoder(
    config: Optional[SAEConfig] = None,
    input_dim: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    sparsity_type: Optional[str] = None,
    k: Optional[int] = None,
    l1_coef: Optional[float] = None,
    tied_weights: Optional[bool] = None,
    normalize_decoder: Optional[bool] = None,
)
```

**Parameters:**
- `config` (Optional[SAEConfig]): Configuration object
- `input_dim` (Optional[int]): Input dimension (backbone hidden size)
- `hidden_dim` (Optional[int]): Number of latent features
- `sparsity_type` (Optional[str]): "topk" or "l1"
- `k` (Optional[int]): Number of active features for TopK
- `l1_coef` (Optional[float]): L1 penalty coefficient
- `tied_weights` (Optional[bool]): Tie encoder/decoder weights
- `normalize_decoder` (Optional[bool]): Normalize decoder columns

##### Methods

###### `forward(x: torch.Tensor) -> SAEOutput`

Forward pass through SAE.

**Parameters:**
- `x` (torch.Tensor): Input activations `(batch, seq_len, input_dim)` or `(batch, input_dim)`

**Returns:**
- `SAEOutput`: Named tuple containing:
  - `reconstructed` (torch.Tensor): Reconstructed activations
  - `latents` (torch.Tensor): Sparse latent activations
  - `latents_pre_act` (torch.Tensor): Pre-activation latents
  - `loss` (torch.Tensor): Total loss
  - `reconstruction_loss` (torch.Tensor): MSE loss
  - `sparsity_loss` (torch.Tensor): Sparsity penalty
  - `l0_sparsity` (torch.Tensor): Number of active features

**Example:**
```python
from genomecircuits.models.sae import SparseAutoencoder

sae = SparseAutoencoder(input_dim=1024, hidden_dim=16384, sparsity_type="topk", k=64)
output = sae(activations)
print(f"Reconstruction loss: {output.reconstruction_loss.item():.4f}")
print(f"Active features: {output.l0_sparsity.item():.0f}")
```

###### `encode(x: torch.Tensor) -> torch.Tensor`

Encode inputs to sparse latents.

**Parameters:**
- `x` (torch.Tensor): Input activations

**Returns:**
- `torch.Tensor`: Sparse latent activations

###### `decode(latents: torch.Tensor) -> torch.Tensor`

Decode latents to reconstructed activations.

**Parameters:**
- `latents` (torch.Tensor): Latent activations

**Returns:**
- `torch.Tensor`: Reconstructed activations

###### `get_feature_norms() -> torch.Tensor`

Get L2 norm of each feature's decoder direction.

**Returns:**
- `torch.Tensor`: Feature norms `(hidden_dim,)`

---

### Activation Cache

#### `genomecircuits.models.cache.ActivationCache`

Efficient storage and retrieval of model activations.

##### Constructor

```python
ActivationCache(
    cache_dir: str = "cache",
    max_memory: int = 10_000_000_000,  # 10GB
    compression: str = "lz4",
)
```

**Parameters:**
- `cache_dir` (str): Directory to store cache files
- `max_memory` (int): Maximum cache size in bytes
- `compression` (str): Compression algorithm ("lz4", "gzip", "none")

##### Methods

###### `add(key: str, activations: torch.Tensor, metadata: Optional[Dict] = None) -> None`

Add activations to cache.

**Parameters:**
- `key` (str): Unique identifier for this activation set
- `activations` (torch.Tensor): Activations to cache
- `metadata` (Optional[Dict]): Optional metadata

###### `get(key: str) -> Tuple[torch.Tensor, Dict]`

Retrieve activations from cache.

**Parameters:**
- `key` (str): Cache key

**Returns:**
- `Tuple[torch.Tensor, Dict]`: (activations, metadata)

###### `cache_activations(backbone: DNABackbone, sequences: List[str], batch_size: int = 32) -> str`

Cache activations for a dataset of sequences.

**Parameters:**
- `backbone` (DNABackbone): Backbone model
- `sequences` (List[str]): DNA sequences
- `batch_size` (int): Processing batch size

**Returns:**
- `str`: Cache key for retrieval

**Example:**
```python
from genomecircuits import DNABackbone
from genomecircuits.models.cache import ActivationCache

backbone = DNABackbone()
cache = ActivationCache(cache_dir="./cache")

sequences = ["ATCG" * 100 for _ in range(1000)]
cache_key = cache.cache_activations(backbone, sequences)

# Later retrieval
activations, metadata = cache.get(cache_key)
```

---

### SAE Trainer

#### `genomecircuits.models.sae_trainer.SAETrainer`

Trainer for Sparse Autoencoders.

##### Constructor

```python
SAETrainer(
    sae: SparseAutoencoder,
    config: TrainingConfig,
    output_dir: str = "outputs",
    device: str = "cuda",
    use_wandb: bool = False,
)
```

**Parameters:**
- `sae` (SparseAutoencoder): SAE model to train
- `config` (TrainingConfig): Training configuration
- `output_dir` (str): Directory for checkpoints and logs
- `device` (str): Training device
- `use_wandb` (bool): Enable W&B logging

##### Methods

###### `train(train_loader: DataLoader, eval_loader: Optional[DataLoader] = None) -> Dict`

Train the SAE.

**Parameters:**
- `train_loader` (DataLoader): Training data loader
- `eval_loader` (Optional[DataLoader]): Validation data loader

**Returns:**
- `Dict`: Training metrics history

###### `evaluate(eval_loader: DataLoader) -> Dict`

Evaluate SAE on validation set.

**Parameters:**
- `eval_loader` (DataLoader): Validation data loader

**Returns:**
- `Dict`: Evaluation metrics

###### `save_checkpoint(path: str) -> None`

Save training checkpoint.

**Parameters:**
- `path` (str): Checkpoint file path

###### `load_checkpoint(path: str) -> None`

Load training checkpoint.

**Parameters:**
- `path` (str): Checkpoint file path

**Example:**
```python
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import SAETrainer
from genomecircuits.config import TrainingConfig

sae = SparseAutoencoder(input_dim=1024, hidden_dim=16384)
config = TrainingConfig(batch_size=32, num_epochs=10)
trainer = SAETrainer(sae, config, output_dir="outputs/sae_training")

metrics = trainer.train(train_loader, eval_loader)
```

#### Convenience Function

##### `train_sae_on_activations(activations, config, output_dir, device) -> Tuple[SparseAutoencoder, Dict]`

High-level function to train SAE on cached activations.

**Parameters:**
- `activations` (torch.Tensor): Cached activations
- `config` (TrainingConfig): Training config
- `output_dir` (str): Output directory
- `device` (str): Training device

**Returns:**
- `Tuple[SparseAutoencoder, Dict]`: Trained SAE and metrics

---

### Feature Statistics

#### `genomecircuits.models.feature_stats.FeatureAnalyzer`

Compute statistics and analyze learned SAE features.

##### Constructor

```python
FeatureAnalyzer(
    num_features: int,
    num_sequences: int = 10000,
    device: str = "cuda",
)
```

**Parameters:**
- `num_features` (int): Number of SAE features
- `num_sequences` (int): Number of sequences for statistics
- `device` (str): Computation device

##### Methods

###### `process_batch(latents: torch.Tensor, sequences: Optional[List[str]] = None) -> None`

Process a batch of latent activations.

**Parameters:**
- `latents` (torch.Tensor): SAE latent activations
- `sequences` (Optional[List[str]]): Corresponding DNA sequences

###### `get_feature_stats(feature_idx: int) -> FeatureStats`

Get statistics for a specific feature.

**Parameters:**
- `feature_idx` (int): Feature index

**Returns:**
- `FeatureStats`: Statistics including activation frequency, mean, max, top sequences

###### `get_all_stats() -> List[FeatureStats]`

Get statistics for all features.

**Returns:**
- `List[FeatureStats]`: List of feature statistics

###### `analyze_kmers(feature_idx: int, k: int = 6) -> Dict[str, float]`

Analyze k-mer enrichment for a feature.

**Parameters:**
- `feature_idx` (int): Feature index
- `k` (int): K-mer length

**Returns:**
- `Dict[str, float]`: K-mer enrichment scores

**Example:**
```python
from genomecircuits.models.feature_stats import FeatureAnalyzer

analyzer = FeatureAnalyzer(num_features=16384)

# Process batches
for sequences, activations in dataset:
    latents = sae.encode(activations)
    analyzer.process_batch(latents, sequences)

# Get statistics
stats = analyzer.get_feature_stats(feature_idx=42)
print(f"Activation frequency: {stats.activation_frequency:.2%}")
print(f"Top k-mers: {analyzer.analyze_kmers(42)}")
```

---

### Probes

#### `genomecircuits.models.probes.LinearProbe`

Linear probe for feature-to-phenotype prediction.

##### Constructor

```python
LinearProbe(
    input_dim: int,
    output_dim: int = 1,
    task_type: str = "binary_classification",
)
```

**Parameters:**
- `input_dim` (int): Number of input features
- `output_dim` (int): Output dimension
- `task_type` (str): "binary_classification", "regression", or "multi_classification"

##### Methods

###### `forward(x: torch.Tensor) -> torch.Tensor`

Forward pass.

**Parameters:**
- `x` (torch.Tensor): Input features

**Returns:**
- `torch.Tensor`: Predictions

#### `genomecircuits.models.probes.MLPProbe`

Multi-layer perceptron probe.

##### Constructor

```python
MLPProbe(
    input_dim: int,
    hidden_dim: int = 128,
    output_dim: int = 1,
    num_layers: int = 2,
    dropout: float = 0.1,
    task_type: str = "binary_classification",
)
```

**Parameters:**
- `input_dim` (int): Number of input features
- `hidden_dim` (int): Hidden layer dimension
- `output_dim` (int): Output dimension
- `num_layers` (int): Number of hidden layers
- `dropout` (float): Dropout probability
- `task_type` (str): Task type

#### `genomecircuits.models.probes.ProbeTrainer`

Trainer for linear probes.

##### Constructor

```python
ProbeTrainer(
    probe: nn.Module,
    task_type: str = "binary_classification",
    learning_rate: float = 1e-3,
    device: str = "cuda",
)
```

##### Methods

###### `train(train_loader: DataLoader, num_epochs: int = 10) -> Dict`

Train the probe.

###### `evaluate(eval_loader: DataLoader) -> Dict`

Evaluate probe performance.

**Returns:**
- `Dict`: Metrics including AUROC, AUPRC (classification) or R², MSE (regression)

**Example:**
```python
from genomecircuits.models.probes import LinearProbe, ProbeTrainer

probe = LinearProbe(input_dim=16384, task_type="binary_classification")
trainer = ProbeTrainer(probe, task_type="binary_classification")

metrics = trainer.train(train_loader, num_epochs=20)
eval_metrics = trainer.evaluate(test_loader)
print(f"Test AUROC: {eval_metrics['auroc']:.3f}")
```

---

### Multi-GPU Support

#### `genomecircuits.models.multigpu`

Utilities for distributed training across multiple GPUs.

##### Functions

###### `setup_distributed(rank: int, world_size: int, backend: str = "nccl") -> None`

Initialize distributed training process group.

**Parameters:**
- `rank` (int): Process rank
- `world_size` (int): Total number of processes
- `backend` (str): Backend ("nccl", "gloo")

###### `cleanup_distributed() -> None`

Clean up distributed training.

###### `wrap_model_ddp(model: nn.Module, device_ids: List[int]) -> nn.parallel.DistributedDataParallel`

Wrap model with DistributedDataParallel.

**Parameters:**
- `model` (nn.Module): Model to wrap
- `device_ids` (List[int]): Device IDs for this process

**Returns:**
- `nn.parallel.DistributedDataParallel`: Wrapped model

**Example:**
```python
from genomecircuits.models.multigpu import setup_distributed, wrap_model_ddp

# In each training process
setup_distributed(rank=0, world_size=4)
model = wrap_model_ddp(sae, device_ids=[0])
```

---

## Circuits

### Circuit Discovery

#### `genomecircuits.circuits.discovery.CircuitDiscovery`

Discover circuits (feature → attention → feature) in the model.

##### Constructor

```python
CircuitDiscovery(
    sae: SparseAutoencoder,
    backbone: DNABackbone,
    correlation_threshold: float = 0.3,
    max_edges: int = 1000,
)
```

**Parameters:**
- `sae` (SparseAutoencoder): Trained SAE
- `backbone` (DNABackbone): Backbone model
- `correlation_threshold` (float): Minimum correlation for edges
- `max_edges` (int): Maximum edges to discover

##### Methods

###### `discover_circuits(activations: torch.Tensor, layer_pairs: List[Tuple[int, int]]) -> Circuit`

Discover circuits between layer pairs.

**Parameters:**
- `activations` (torch.Tensor): Multi-layer activations
- `layer_pairs` (List[Tuple[int, int]]): Layer pairs to analyze

**Returns:**
- `Circuit`: Discovered circuit graph

**Example:**
```python
from genomecircuits.circuits.discovery import CircuitDiscovery

discovery = CircuitDiscovery(sae, backbone, correlation_threshold=0.5)
circuit = discovery.discover_circuits(activations, layer_pairs=[(6, 12), (12, 18)])

print(f"Found {len(circuit.edges)} circuit edges")
```

#### Data Classes

##### `Circuit`

Represents a discovered circuit.

**Attributes:**
- `edges` (List[CircuitEdge]): Circuit edges
- `num_layers` (int): Number of layers
- `metadata` (Dict): Additional metadata

**Methods:**
- `to_dict() -> Dict`: Serialize to dictionary
- `from_dict(data: Dict) -> Circuit`: Deserialize from dictionary

##### `CircuitEdge`

Represents an edge in a circuit.

**Attributes:**
- `source_layer` (int): Source layer
- `source_feature` (int): Source feature index
- `target_layer` (int): Target layer
- `target_feature` (int): Target feature index
- `correlation` (float): Edge strength
- `edge_type` (str): Edge type ("direct", "attention", "mlp")

---

### Grammar Testing

#### `genomecircuits.circuits.grammar.GrammarTester`

Test whether features respond to known DNA grammar rules.

##### Constructor

```python
GrammarTester(
    rules: Optional[List[GrammarRule]] = None,
)
```

**Parameters:**
- `rules` (Optional[List[GrammarRule]]): Custom grammar rules. If None, uses built-in DNA rules.

**Built-in Rules:**
- TATA box: `TATAAA`
- Poly-A signal: `AATAAA`
- Kozak consensus: `GCCACCATGG`
- CAAT box: `GGCCAATCT`
- GC box: `GGGCGG`
- CpG island: high GC content
- Start codon: `ATG`
- Stop codons: `TAA`, `TAG`, `TGA`

##### Methods

###### `test_feature(feature_idx: int, sae: SparseAutoencoder, backbone: DNABackbone) -> List[GrammarTestResult]`

Test a feature against all grammar rules.

**Parameters:**
- `feature_idx` (int): Feature to test
- `sae` (SparseAutoencoder): SAE model
- `backbone` (DNABackbone): Backbone model

**Returns:**
- `List[GrammarTestResult]`: Results for each rule

**Example:**
```python
from genomecircuits.circuits.grammar import GrammarTester

tester = GrammarTester()
results = tester.test_feature(feature_idx=42, sae=sae, backbone=backbone)

for result in results:
    if result.passes:
        print(f"Feature {feature_idx} responds to {result.rule.name}")
        print(f"  Activation: {result.mean_activation:.3f}")
```

#### Data Classes

##### `GrammarRule`

Defines a DNA grammar rule.

**Attributes:**
- `name` (str): Rule name
- `pattern` (str): DNA pattern or regex
- `description` (str): Rule description

##### `GrammarTestResult`

Result of testing a feature against a rule.

**Attributes:**
- `rule` (GrammarRule): Tested rule
- `passes` (bool): Whether feature responds to rule
- `mean_activation` (float): Mean activation on rule patterns
- `control_activation` (float): Mean activation on control sequences

---

### Causal Interventions

#### `genomecircuits.circuits.interventions.CausalIntervention`

Perform causal interventions to validate circuits.

##### Constructor

```python
CausalIntervention(
    model: DNABackbone,
    sae: SparseAutoencoder,
)
```

**Parameters:**
- `model` (DNABackbone): Backbone model
- `sae` (SparseAutoencoder): SAE for feature extraction

##### Methods

###### `ablate_feature(sequences: List[str], feature_idx: int, layer: int) -> InterventionResult`

Ablate (zero out) a specific feature.

**Parameters:**
- `sequences` (List[str]): Input sequences
- `feature_idx` (int): Feature to ablate
- `layer` (int): Layer to intervene at

**Returns:**
- `InterventionResult`: Effect of intervention

###### `clamp_feature(sequences: List[str], feature_idx: int, value: float, layer: int) -> InterventionResult`

Clamp feature to a specific value.

**Parameters:**
- `sequences` (List[str]): Input sequences
- `feature_idx` (int): Feature to clamp
- `value` (float): Clamped value
- `layer` (int): Layer to intervene at

**Returns:**
- `InterventionResult`: Effect of intervention

**Example:**
```python
from genomecircuits.circuits.interventions import CausalIntervention

intervention = CausalIntervention(backbone, sae)
result = intervention.ablate_feature(sequences, feature_idx=42, layer=12)

print(f"Intervention effect: {result.effect_size:.3f}")
print(f"Downstream features affected: {len(result.affected_features)}")
```

#### Data Classes

##### `InterventionResult`

Result of a causal intervention.

**Attributes:**
- `effect_size` (float): Magnitude of effect
- `affected_features` (List[int]): Downstream features affected
- `original_output` (torch.Tensor): Output without intervention
- `intervened_output` (torch.Tensor): Output with intervention

---

## Data

### Data Loaders

#### `genomecircuits.data.loaders`

Data loading utilities.

##### Functions

###### `load_fasta(path: str) -> List[Tuple[str, str]]`

Load sequences from FASTA file.

**Parameters:**
- `path` (str): Path to FASTA file

**Returns:**
- `List[Tuple[str, str]]`: List of (sequence_id, sequence) tuples

###### `load_bed_peaks(path: str) -> pd.DataFrame`

Load genomic regions from BED file.

**Parameters:**
- `path` (str): Path to BED file

**Returns:**
- `pd.DataFrame`: BED regions (chr, start, end, name, score, strand)

###### `extract_sequences(bed_df: pd.DataFrame, fasta_path: str, padding: int = 0) -> List[str]`

Extract DNA sequences for BED regions.

**Parameters:**
- `bed_df` (pd.DataFrame): BED regions
- `fasta_path` (str): Reference genome FASTA
- `padding` (int): Padding around regions

**Returns:**
- `List[str]`: Extracted sequences

**Example:**
```python
from genomecircuits.data.loaders import load_bed_peaks, extract_sequences

peaks = load_bed_peaks("data/K562_ATAC_peaks.bed")
sequences = extract_sequences(peaks, "data/hg38.fa", padding=500)
```

---

### Benchmark Datasets

#### `genomecircuits.data.benchmarks.BenchmarkDataset`

PyTorch dataset for benchmark evaluation.

##### Constructor

```python
BenchmarkDataset(
    sequences: List[str],
    labels: np.ndarray,
    split: str = "train",
    transform: Optional[Callable] = None,
)
```

**Parameters:**
- `sequences` (List[str]): DNA sequences
- `labels` (np.ndarray): Binary labels (peak vs background)
- `split` (str): "train", "val", or "test"
- `transform` (Optional[Callable]): Optional transformation

##### Methods

###### `__getitem__(idx: int) -> Tuple[str, int]`

Get sequence and label.

###### `__len__() -> int`

Get dataset size.

#### `genomecircuits.data.benchmarks.BenchmarkBuilder`

Build benchmark datasets from ENCODE data.

##### Constructor

```python
BenchmarkBuilder(
    reference_genome: str,
    output_dir: str = "data/benchmarks",
)
```

**Parameters:**
- `reference_genome` (str): Path to reference genome FASTA
- `output_dir` (str): Output directory for processed data

##### Methods

###### `build_dataset(peaks_bed: str, cell_line: str, assay_type: str) -> BenchmarkDataset`

Build dataset from ENCODE peaks.

**Parameters:**
- `peaks_bed` (str): Path to BED file with peaks
- `cell_line` (str): Cell line name
- `assay_type` (str): Assay type ("ATAC", "ChIP")

**Returns:**
- `BenchmarkDataset`: Built dataset

**Example:**
```python
from genomecircuits.data.benchmarks import BenchmarkBuilder

builder = BenchmarkBuilder(reference_genome="data/hg38.fa")
dataset = builder.build_dataset(
    peaks_bed="data/K562_ATAC_peaks.bed",
    cell_line="K562",
    assay_type="ATAC"
)
```

#### `genomecircuits.data.benchmarks.GCMatchedNegativeSampler`

Generate GC-matched negative sequences.

##### Constructor

```python
GCMatchedNegativeSampler(
    reference_genome: str,
    gc_tolerance: float = 0.05,
    exclude_distance: int = 1000,
)
```

**Parameters:**
- `reference_genome` (str): Reference genome path
- `gc_tolerance` (float): GC content matching tolerance
- `exclude_distance` (int): Exclude regions within this distance of peaks

##### Methods

###### `sample_negatives(peaks_df: pd.DataFrame, n_per_peak: int = 1) -> List[str]`

Sample negative sequences.

**Parameters:**
- `peaks_df` (pd.DataFrame): Peak regions
- `n_per_peak` (int): Negatives per peak

**Returns:**
- `List[str]`: Negative sequences

---

## Alignment

### Multi-Modal Alignment

#### `genomecircuits.alignment.multimodal.MultiModalAligner`

Align SAE features with biological signals (ATAC-seq, ChIP-seq, etc.).

##### Constructor

```python
MultiModalAligner(
    num_features: int,
    device: str = "cuda",
)
```

**Parameters:**
- `num_features` (int): Number of SAE features
- `device` (str): Computation device

##### Methods

###### `add_signal(name: str, values: np.ndarray) -> None`

Add a biological signal.

**Parameters:**
- `name` (str): Signal name (e.g., "ATAC", "CTCF_ChIP")
- `values` (np.ndarray): Signal values per sequence

###### `compute_alignment(latents: torch.Tensor) -> AlignmentResult`

Compute feature-signal correlations.

**Parameters:**
- `latents` (torch.Tensor): SAE latent activations

**Returns:**
- `AlignmentResult`: Alignment scores and top features per signal

###### `get_top_features(signal_name: str, k: int = 50) -> List[int]`

Get top features for a signal.

**Parameters:**
- `signal_name` (str): Signal name
- `k` (int): Number of top features

**Returns:**
- `List[int]`: Feature indices

**Example:**
```python
from genomecircuits.alignment.multimodal import MultiModalAligner

aligner = MultiModalAligner(num_features=16384)
aligner.add_signal("ATAC", atac_values)
aligner.add_signal("CTCF_ChIP", chip_values)

result = aligner.compute_alignment(latents)
top_atac_features = aligner.get_top_features("ATAC", k=50)
print(f"Top ATAC features: {top_atac_features[:10]}")
```

#### Data Classes

##### `AlignmentResult`

Result of multi-modal alignment.

**Attributes:**
- `correlations` (Dict[str, np.ndarray]): Feature-signal correlations
- `top_features` (Dict[str, List[int]]): Top features per signal
- `significance` (Dict[str, np.ndarray]): P-values

---

### Motif Analysis

#### `genomecircuits.alignment.motif.MotifAnalyzer`

Extract sequence motifs from feature activations.

##### Constructor

```python
MotifAnalyzer(
    min_activation: float = 0.5,
    window_size: int = 20,
)
```

**Parameters:**
- `min_activation` (float): Minimum activation threshold
- `window_size` (int): Window size around activation peak

##### Methods

###### `add_sequences(feature_idx: int, sequences: List[str], activations: torch.Tensor) -> None`

Add sequences for a feature.

**Parameters:**
- `feature_idx` (int): Feature index
- `sequences` (List[str]): DNA sequences
- `activations` (torch.Tensor): Feature activations

###### `extract_motif(feature_idx: int) -> FeatureMotif`

Extract motif for a feature.

**Parameters:**
- `feature_idx` (int): Feature index

**Returns:**
- `FeatureMotif`: Position weight matrix and consensus sequence

###### `match_jaspar(motif: FeatureMotif, jaspar_db: str) -> List[Tuple[str, float]]`

Match motif to JASPAR database.

**Parameters:**
- `motif` (FeatureMotif): Extracted motif
- `jaspar_db` (str): Path to JASPAR database

**Returns:**
- `List[Tuple[str, float]]`: List of (motif_name, similarity_score)

**Example:**
```python
from genomecircuits.alignment.motif import MotifAnalyzer

analyzer = MotifAnalyzer(min_activation=0.5, window_size=20)
analyzer.add_sequences(feature_idx=42, sequences=seqs, activations=acts)

motif = analyzer.extract_motif(feature_idx=42)
print(f"Consensus: {motif.consensus}")
print(f"Information content: {motif.information_content:.2f} bits")

# Match to known TF motifs
matches = analyzer.match_jaspar(motif, "data/JASPAR2024.meme")
print(f"Top match: {matches[0][0]} (score: {matches[0][1]:.3f})")
```

#### Data Classes

##### `Motif`

Base motif representation.

**Attributes:**
- `pwm` (np.ndarray): Position weight matrix (4 x length)
- `consensus` (str): Consensus sequence
- `information_content` (float): Total information content in bits

##### `FeatureMotif`

Motif extracted from a feature.

**Attributes:**
- `feature_idx` (int): Feature index
- `pwm` (np.ndarray): Position weight matrix
- `consensus` (str): Consensus sequence
- `information_content` (float): Information content
- `num_sequences` (int): Number of sequences used

---

## Agents

### Explainer Agent

#### `genomecircuits.agents.explainer.ExplainerAgent`

LLM-based agent for generating biological explanations.

##### Constructor

```python
ExplainerAgent(
    api_key: str,
    model: str = "gpt-4",
    backend: str = "openai",
    temperature: float = 0.7,
)
```

**Parameters:**
- `api_key` (str): API key for LLM service
- `model` (str): Model name
- `backend` (str): "openai", "anthropic", or "ollama"
- `temperature` (float): Sampling temperature

##### Methods

###### `explain_feature(feature_stats: FeatureStats, motif: Optional[FeatureMotif] = None, context: str = "promoter") -> FeatureExplanation`

Generate explanation for a feature.

**Parameters:**
- `feature_stats` (FeatureStats): Feature statistics
- `motif` (Optional[FeatureMotif]): Extracted motif
- `context` (str): Biological context ("promoter", "enhancer", "splice_site")

**Returns:**
- `FeatureExplanation`: Generated explanation

###### `explain_circuit(circuit: Circuit, feature_explanations: Dict[int, FeatureExplanation]) -> CircuitExplanation`

Generate explanation for a circuit.

**Parameters:**
- `circuit` (Circuit): Discovered circuit
- `feature_explanations` (Dict[int, FeatureExplanation]): Explanations for features in circuit

**Returns:**
- `CircuitExplanation`: Circuit-level explanation

###### `generate_hypothesis(explanations: List[FeatureExplanation], experimental_context: str) -> FeatureHypothesis`

Generate testable biological hypothesis.

**Parameters:**
- `explanations` (List[FeatureExplanation]): Feature explanations
- `experimental_context` (str): Experimental context

**Returns:**
- `FeatureHypothesis`: Testable hypothesis

**Example:**
```python
from genomecircuits.agents.explainer import ExplainerAgent

agent = ExplainerAgent(api_key="sk-...", model="gpt-4", backend="openai")

explanation = agent.explain_feature(
    feature_stats=stats,
    motif=motif,
    context="promoter"
)
print(f"Explanation: {explanation.description}")
print(f"Likely TF: {explanation.likely_tf}")
```

#### Data Classes

##### `FeatureExplanation`

Explanation for a feature.

**Attributes:**
- `feature_idx` (int): Feature index
- `description` (str): Natural language description
- `likely_tf` (Optional[str]): Likely transcription factor
- `biological_process` (Optional[str]): Associated biological process
- `confidence` (float): Confidence score

##### `CircuitExplanation`

Explanation for a circuit.

**Attributes:**
- `circuit_id` (str): Circuit identifier
- `description` (str): Circuit description
- `regulatory_model` (str): Proposed regulatory model
- `key_features` (List[int]): Important features

##### `FeatureHypothesis`

Testable biological hypothesis.

**Attributes:**
- `hypothesis` (str): Hypothesis statement
- `experimental_design` (str): Proposed experiments
- `expected_outcome` (str): Expected results
- `confidence` (float): Confidence score

---

### Prompts

#### `genomecircuits.agents.prompts`

Prompt templates for LLM agent.

##### Constants

- `EXPLAINER_SYSTEM_PROMPT`: System prompt for explainer agent
- `FEATURE_EXPLANATION_TEMPLATE`: Template for feature explanations
- `CIRCUIT_EXPLANATION_TEMPLATE`: Template for circuit explanations
- `HYPOTHESIS_GENERATION_TEMPLATE`: Template for hypothesis generation
- `PROMOTER_CONTEXT_PROMPT`: Specialized prompt for promoters
- `ENHANCER_CONTEXT_PROMPT`: Specialized prompt for enhancers
- `SPLICE_SITE_CONTEXT_PROMPT`: Specialized prompt for splice sites

##### Functions

###### `format_feature_prompt(feature_stats: FeatureStats, motif: Optional[FeatureMotif], context: str) -> str`

Format prompt for feature explanation.

###### `format_circuit_prompt(circuit: Circuit, feature_explanations: Dict) -> str`

Format prompt for circuit explanation.

###### `format_hypothesis_prompt(explanations: List[FeatureExplanation], context: str) -> str`

Format prompt for hypothesis generation.

---

### Report Generation

#### `genomecircuits.agents.reports.ReportGenerator`

Generate analysis reports.

##### Constructor

```python
ReportGenerator(
    output_dir: str = "reports",
)
```

**Parameters:**
- `output_dir` (str): Output directory for reports

##### Methods

###### `generate_feature_report(feature_idx: int, stats: FeatureStats, motif: FeatureMotif, explanation: FeatureExplanation, format: str = "html") -> str`

Generate report for a single feature.

**Parameters:**
- `feature_idx` (int): Feature index
- `stats` (FeatureStats): Feature statistics
- `motif` (FeatureMotif): Extracted motif
- `explanation` (FeatureExplanation): LLM explanation
- `format` (str): "html", "markdown", or "json"

**Returns:**
- `str`: Path to generated report

###### `generate_circuit_report(circuit: Circuit, explanations: Dict, format: str = "html") -> str`

Generate circuit analysis report.

**Parameters:**
- `circuit` (Circuit): Discovered circuit
- `explanations` (Dict): Feature explanations
- `format` (str): Report format

**Returns:**
- `str`: Path to generated report

###### `generate_full_report(sae: SparseAutoencoder, features: List[int], circuits: List[Circuit], format: str = "html") -> str`

Generate comprehensive analysis report.

**Parameters:**
- `sae` (SparseAutoencoder): Trained SAE
- `features` (List[int]): Features to include
- `circuits` (List[Circuit]): Discovered circuits
- `format` (str): Report format

**Returns:**
- `str`: Path to generated report

**Example:**
```python
from genomecircuits.agents.reports import ReportGenerator

generator = ReportGenerator(output_dir="reports")

# Generate HTML report
report_path = generator.generate_feature_report(
    feature_idx=42,
    stats=stats,
    motif=motif,
    explanation=explanation,
    format="html"
)
print(f"Report saved to: {report_path}")
```

---

## Command-Line Scripts

GenomeCircuits includes several command-line scripts for common workflows:

### `scripts/train_sae.py`

Train a Sparse Autoencoder.

```bash
python scripts/train_sae.py \
    --sequences data/sequences.fa \
    --model-name InstaDeepAI/nucleotide-transformer-v2-500m-multi-species \
    --layers 12 \
    --hidden-dim 16384 \
    --sparsity-type topk \
    --k 64 \
    --batch-size 32 \
    --num-epochs 10 \
    --output-dir outputs/sae_training
```

### `scripts/download_encode.py`

Download ENCODE data.

```bash
python scripts/download_encode.py \
    --cell-line K562 \
    --data-types atac chip \
    --chip-targets CTCF GATA1 \
    --reference \
    --jaspar \
    --output-dir data/raw
```

### `scripts/build_benchmark.py`

Build benchmark dataset.

```bash
python scripts/build_benchmark.py \
    --cell-line K562 \
    --reference-genome data/hg38.fa \
    --output-dir data/benchmarks
```

### `scripts/run_pipeline.py`

Run end-to-end pipeline.

```bash
# Demo mode
python scripts/run_pipeline.py --demo --layers 12

# With real data
python scripts/run_pipeline.py \
    --cell-line K562 \
    --data-dir data/benchmarks/K562 \
    --layers 6 12 18 \
    --output-dir outputs/full_pipeline
```

### `scripts/evaluate_sae.py`

Evaluate SAE quality.

```bash
python scripts/evaluate_sae.py \
    --sae-path outputs/sae_training/best.pt \
    --activations-path data/test_activations.pt \
    --output-dir outputs/evaluation
```

### `scripts/evaluate_probes.py`

Evaluate probe performance.

```bash
python scripts/evaluate_probes.py \
    --probe-path outputs/probes/atac_probe.pt \
    --test-data data/benchmarks/K562/test.pt \
    --output-dir outputs/probe_eval
```

### `scripts/profile_performance.py`

Profile performance.

```bash
python scripts/profile_performance.py \
    --profile all \
    --device cuda \
    --output-dir outputs/profiling
```

---

## See Also

- [Installation Guide](../installation.md)
- [Architecture Overview](../architecture.md)
- [Tutorials](../tutorials/)
- [FAQ](../FAQ.md)

---

**Last Updated:** 2026-01-07
**Version:** 0.1.0
