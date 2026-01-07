"""Configuration management for GenomeCircuits."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class BackboneConfig:
    """Configuration for DNA backbone model."""

    model_name: str = "InstaDeepAI/nucleotide-transformer-500m-1000g"
    device: str = "cuda"
    dtype: str = "float16"  # float16, float32, bfloat16
    max_length: int = 1024
    use_gradient_checkpointing: bool = False


@dataclass
class SAEConfig:
    """Configuration for Sparse Autoencoder."""

    input_dim: int = 768  # NT-500M hidden size
    expansion_factor: int = 8  # 8-16x expansion
    hidden_dim: Optional[int] = None  # If None, computed as input_dim * expansion_factor
    sparsity_type: str = "topk"  # topk, l1
    k: int = 48  # For topk sparsity
    l1_coef: float = 1e-3  # For l1 sparsity
    tied_weights: bool = False
    normalize_decoder: bool = True

    def __post_init__(self):
        if self.hidden_dim is None:
            self.hidden_dim = self.input_dim * self.expansion_factor


@dataclass
class SAETrainerConfig:
    """Configuration for SAE training."""

    learning_rate: float = 1e-4
    batch_size: int = 2048  # Activation vectors, not sequences
    num_epochs: int = 10
    warmup_steps: int = 1000
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_interval: int = 100
    eval_interval: int = 1000
    save_interval: int = 5000
    use_wandb: bool = True
    wandb_project: str = "genomecircuits-sae"


@dataclass
class CircuitConfig:
    """Configuration for circuit discovery."""

    correlation_threshold: float = 0.3
    min_activation_frequency: float = 0.01
    max_circuit_depth: int = 3
    intervention_batch_size: int = 64
    num_intervention_samples: int = 1000


@dataclass
class AlignmentConfig:
    """Configuration for multi-modal alignment."""

    probe_hidden_dim: int = 256
    probe_num_layers: int = 2
    probe_dropout: float = 0.1
    atac_bin_size: int = 100
    chip_bin_size: int = 100
    motif_min_length: int = 6
    motif_max_length: int = 20


@dataclass
class AgentConfig:
    """Configuration for explanation agent."""

    llm_model: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2048
    num_examples_per_feature: int = 10
    include_motif_analysis: bool = True
    include_probe_scores: bool = True


@dataclass
class DataConfig:
    """Configuration for data loading."""

    data_dir: str = "./data"
    cache_dir: str = "./cache"
    num_workers: int = 4
    prefetch_factor: int = 2
    seq_length: int = 1024
    stride: int = 512


@dataclass
class Config:
    """Master configuration for GenomeCircuits."""

    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    sae_trainer: SAETrainerConfig = field(default_factory=SAETrainerConfig)
    circuit: CircuitConfig = field(default_factory=CircuitConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # Global settings
    seed: int = 42
    output_dir: str = "./outputs"
    experiment_name: str = "default"
    target_layers: list[int] = field(default_factory=lambda: [6, 12, 18])

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        result = {}
        for key, value in self.__dict__.items():
            if hasattr(value, "__dict__"):
                result[key] = {k: v for k, v in value.__dict__.items()}
            else:
                result[key] = value
        return result

    def save(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> Config:
        """Create Config from dictionary."""
        # Extract sub-configs
        backbone_dict = config_dict.pop("backbone", {})
        sae_dict = config_dict.pop("sae", {})
        sae_trainer_dict = config_dict.pop("sae_trainer", {})
        circuit_dict = config_dict.pop("circuit", {})
        alignment_dict = config_dict.pop("alignment", {})
        agent_dict = config_dict.pop("agent", {})
        data_dict = config_dict.pop("data", {})

        return cls(
            backbone=BackboneConfig(**backbone_dict),
            sae=SAEConfig(**sae_dict),
            sae_trainer=SAETrainerConfig(**sae_trainer_dict),
            circuit=CircuitConfig(**circuit_dict),
            alignment=AlignmentConfig(**alignment_dict),
            agent=AgentConfig(**agent_dict),
            data=DataConfig(**data_dict),
            **config_dict,
        )


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from YAML file.

    Args:
        path: Path to YAML config file. If None, loads default config.

    Returns:
        Loaded Config object.
    """
    if path is None:
        # Look for default config in standard locations
        default_paths = [
            Path("configs/default.yaml"),
            Path(__file__).parent.parent / "configs" / "default.yaml",
        ]
        for p in default_paths:
            if p.exists():
                path = p
                break
        else:
            # Return default config if no file found
            return Config()

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        config_dict = yaml.safe_load(f)

    return Config.from_dict(config_dict or {})


def merge_configs(base: Config, override: dict[str, Any]) -> Config:
    """Merge override dictionary into base config."""
    base_dict = base.to_dict()

    def deep_merge(base_dict: dict, override_dict: dict) -> dict:
        result = base_dict.copy()
        for key, value in override_dict.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    merged = deep_merge(base_dict, override)
    return Config.from_dict(merged)
