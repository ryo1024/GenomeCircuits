#!/usr/bin/env python
"""Train Sparse Autoencoder on DNA Language Model Activations.

Usage:
    python scripts/train_sae.py --config configs/default.yaml
    python scripts/train_sae.py --layer 12 --epochs 5 --batch-size 4096
"""

import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, TensorDataset

from genomecircuits.config import load_config, Config
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.cache import ActivationCache, create_activation_dataloader
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import SAETrainer
from genomecircuits.models.feature_stats import analyze_features


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SAE on DNA language model activations"
    )

    # Config
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file",
    )

    # Model
    parser.add_argument(
        "--backbone",
        type=str,
        default="InstaDeepAI/nucleotide-transformer-500m-1000g",
        help="HuggingFace model name for backbone",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=12,
        help="Layer to train SAE on",
    )
    parser.add_argument(
        "--component",
        type=str,
        default="residual",
        choices=["residual", "mlp", "attention"],
        help="Component to extract activations from",
    )

    # SAE architecture
    parser.add_argument(
        "--expansion",
        type=int,
        default=8,
        help="SAE expansion factor",
    )
    parser.add_argument(
        "--sparsity",
        type=str,
        default="topk",
        choices=["topk", "l1"],
        help="Sparsity type",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=48,
        help="K for topk sparsity",
    )

    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1000,
        help="Warmup steps",
    )

    # Data
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to sequence data (FASTA or text file)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to pre-computed activation cache",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=10000,
        help="Number of sequences to use (if generating)",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="sae_training",
        help="Experiment name",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable WandB logging",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="genomecircuits-sae",
        help="WandB project name",
    )

    # Hardware
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda or cpu)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Data type for backbone",
    )

    return parser.parse_args()


def generate_random_sequences(num_sequences: int, length: int = 1024) -> list[str]:
    """Generate random DNA sequences for testing."""
    import random

    bases = "ACGT"
    sequences = []

    for _ in range(num_sequences):
        seq = "".join(random.choices(bases, k=length))
        sequences.append(seq)

    return sequences


def load_sequences_from_file(path: str) -> list[str]:
    """Load sequences from a FASTA or text file."""
    sequences = []
    path = Path(path)

    if path.suffix in (".fa", ".fasta", ".fna"):
        # FASTA format
        current_seq = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        sequences.append("".join(current_seq))
                        current_seq = []
                else:
                    current_seq.append(line.upper())
            if current_seq:
                sequences.append("".join(current_seq))
    else:
        # Plain text, one sequence per line
        with open(path) as f:
            for line in f:
                line = line.strip().upper()
                if line and not line.startswith("#"):
                    sequences.append(line)

    return sequences


def main():
    args = parse_args()

    # Set up device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load config if provided
    if args.config:
        config = load_config(args.config)
    else:
        config = Config()

    # Create output directory
    output_dir = Path(args.output_dir) / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Load or create activations
    if args.cache_path and Path(args.cache_path).exists():
        print(f"Loading cached activations from {args.cache_path}")
        cache = ActivationCache(cache_dir=Path(args.cache_path).parent)
        cache_key = Path(args.cache_path).stem.replace("activations_", "")
        activations = cache.load(cache_key)
        input_dim = activations.shape[-1]
    else:
        # Load backbone
        print(f"Loading backbone model: {args.backbone}")
        backbone = DNABackbone(
            model_name=args.backbone,
            device=device,
            dtype=args.dtype,
        )
        input_dim = backbone.hidden_size

        # Load or generate sequences
        if args.data_path:
            print(f"Loading sequences from {args.data_path}")
            sequences = load_sequences_from_file(args.data_path)
            sequences = sequences[: args.num_sequences]
        else:
            print(f"Generating {args.num_sequences} random sequences for demo")
            sequences = generate_random_sequences(args.num_sequences, length=512)

        print(f"Processing {len(sequences)} sequences")

        # Cache activations (use float32 for training stability)
        cache_dtype = torch.float32  # Always use float32 for SAE training
        cache = ActivationCache(cache_dir=output_dir / "cache", dtype=cache_dtype)
        cache_keys = cache.cache_activations(
            backbone=backbone,
            sequences=sequences,
            layers=[args.layer],
            components=[args.component],
            batch_size=8,
            use_disk=True,
            data_id=args.experiment_name,
        )

        cache_key = cache_keys[(args.layer, args.component)]
        activations = cache.load(cache_key)

        # Clean up backbone to free memory
        del backbone
        torch.cuda.empty_cache()

    print(f"Activation shape: {activations.shape}")
    print(f"Input dimension: {input_dim}")

    # Create SAE
    hidden_dim = input_dim * args.expansion
    print(f"Creating SAE with expansion {args.expansion}x ({input_dim} -> {hidden_dim})")

    sae = SparseAutoencoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        sparsity_type=args.sparsity,
        k=args.k,
        normalize_decoder=True,
    )

    # Create data loader
    dataset = TensorDataset(activations)
    train_size = int(0.9 * len(dataset))
    eval_size = len(dataset) - train_size
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [train_size, eval_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Create trainer
    trainer = SAETrainer(
        sae=sae,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        output_dir=str(output_dir),
        device=device,
    )

    # Train
    print("\nStarting training...")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Warmup steps: {args.warmup_steps}")
    print(f"  Sparsity: {args.sparsity} (k={args.k})")

    state = trainer.train(train_loader, eval_loader)

    # Save final model
    sae.save(output_dir / "sae_final.pt")
    print(f"\nSaved final model to {output_dir / 'sae_final.pt'}")

    # Analyze features
    print("\nAnalyzing trained features...")
    feature_stats, global_stats = analyze_features(
        sae=sae,
        activations=activations[:10000],  # Sample for speed
        batch_size=512,
        device=device,
    )

    # Print summary
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    print(f"Final loss: {state.best_loss:.4f}")
    print(f"Total features: {global_stats.total_features}")
    print(f"Dead features: {global_stats.dead_features} ({global_stats.dead_feature_fraction:.1%})")
    print(f"Mean L0 sparsity: {global_stats.mean_l0_sparsity:.1f}")
    print(f"Mean activation frequency: {global_stats.mean_activation_frequency:.4f}")

    # Save stats
    import json

    stats_path = output_dir / "feature_stats.json"
    with open(stats_path, "w") as f:
        json.dump(
            {
                "global_stats": {
                    "total_features": global_stats.total_features,
                    "dead_features": global_stats.dead_features,
                    "dead_feature_fraction": global_stats.dead_feature_fraction,
                    "mean_l0_sparsity": global_stats.mean_l0_sparsity,
                    "mean_activation_frequency": global_stats.mean_activation_frequency,
                },
                "feature_stats": [fs.to_dict() for fs in feature_stats[:100]],
            },
            f,
            indent=2,
        )
    print(f"Saved feature stats to {stats_path}")

    # Save config
    config.save(output_dir / "config.yaml")

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
