#!/usr/bin/env python
"""GenomeCircuits End-to-End Pipeline.

Complete pipeline from raw sequences to feature explanations:
1. Load backbone model
2. Cache activations
3. Train SAE
4. Analyze features
5. Discover circuits
6. Train multi-modal probes
7. Generate explanations

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml
    python scripts/run_pipeline.py --cell-line K562 --layer 12
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from genomecircuits.config import load_config, Config
from genomecircuits.models.backbone import DNABackbone
from genomecircuits.models.cache import ActivationCache
from genomecircuits.models.sae import SparseAutoencoder
from genomecircuits.models.sae_trainer import SAETrainer
from genomecircuits.models.feature_stats import analyze_features
from genomecircuits.circuits.discovery import CircuitDiscovery, discover_circuits
from genomecircuits.alignment.multimodal import MultiModalAligner
from genomecircuits.alignment.motif import MotifAnalyzer, extract_feature_motifs
from genomecircuits.agents.explainer import ExplainerAgent
from genomecircuits.agents.reports import generate_full_report


class Pipeline:
    """End-to-end GenomeCircuits pipeline."""

    def __init__(
        self,
        config: Config,
        output_dir: str = "./outputs",
        device: str = "cuda",
    ):
        """Initialize pipeline.

        Args:
            config: Configuration object.
            output_dir: Output directory.
            device: Computation device.
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device if torch.cuda.is_available() else "cpu"

        # Pipeline state
        self.backbone = None
        self.cache = None
        self.saes = {}  # layer -> SAE
        self.feature_stats = {}
        self.circuits = []
        self.alignments = {}
        self.explanations = []

        # Timing
        self.timings = {}

    def log(self, message: str):
        """Log a message with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}")

    def step(self, name: str):
        """Context manager for timing pipeline steps."""

        class StepTimer:
            def __init__(self, pipeline, name):
                self.pipeline = pipeline
                self.name = name

            def __enter__(self):
                self.start = datetime.now()
                self.pipeline.log(f"Starting: {self.name}")
                return self

            def __exit__(self, *args):
                elapsed = (datetime.now() - self.start).total_seconds()
                self.pipeline.timings[self.name] = elapsed
                self.pipeline.log(f"Completed: {self.name} ({elapsed:.1f}s)")

        return StepTimer(self, name)

    def load_backbone(self):
        """Load DNA language model backbone."""
        with self.step("Load backbone model"):
            self.backbone = DNABackbone(
                config=self.config.backbone,
            )
            self.log(f"  Model: {self.config.backbone.model_name}")
            self.log(f"  Layers: {self.backbone.num_layers}")
            self.log(f"  Hidden size: {self.backbone.hidden_size}")

    def cache_activations(self, sequences: list[str], layers: list[int]):
        """Cache model activations.

        Args:
            sequences: DNA sequences.
            layers: Layers to cache.
        """
        with self.step("Cache activations"):
            self.cache = ActivationCache(
                cache_dir=self.output_dir / "cache",
                dtype=torch.float16,
            )

            self.cache_keys = self.cache.cache_activations(
                backbone=self.backbone,
                sequences=sequences,
                layers=layers,
                components=["residual"],
                batch_size=8,
                use_disk=True,
                data_id=self.config.experiment_name,
            )

            for (layer, component), key in self.cache_keys.items():
                meta = self.cache.get_metadata(key)
                self.log(f"  Layer {layer}: {meta.total_tokens:,} tokens cached")

    def train_saes(self, layers: list[int]):
        """Train SAEs for specified layers.

        Args:
            layers: Layers to train SAEs on.
        """
        for layer in layers:
            with self.step(f"Train SAE layer {layer}"):
                cache_key = self.cache_keys[(layer, "residual")]
                activations = self.cache.load(cache_key)

                # Create SAE
                sae = SparseAutoencoder(
                    input_dim=activations.shape[-1],
                    hidden_dim=activations.shape[-1] * self.config.sae.expansion_factor,
                    sparsity_type=self.config.sae.sparsity_type,
                    k=self.config.sae.k,
                )

                # Create trainer
                trainer = SAETrainer(
                    sae=sae,
                    learning_rate=self.config.sae_trainer.learning_rate,
                    batch_size=self.config.sae_trainer.batch_size,
                    num_epochs=self.config.sae_trainer.num_epochs,
                    use_wandb=self.config.sae_trainer.use_wandb,
                    output_dir=str(self.output_dir / f"sae_layer_{layer}"),
                    device=self.device,
                )

                # Create data loader
                from torch.utils.data import TensorDataset, DataLoader

                dataset = TensorDataset(activations)
                train_size = int(0.9 * len(dataset))
                eval_size = len(dataset) - train_size
                train_data, eval_data = torch.utils.data.random_split(
                    dataset, [train_size, eval_size]
                )

                train_loader = DataLoader(train_data, batch_size=2048, shuffle=True)
                eval_loader = DataLoader(eval_data, batch_size=2048)

                # Train
                state = trainer.train(train_loader, eval_loader)

                self.saes[layer] = sae
                self.log(f"  Final loss: {state.best_loss:.4f}")
                self.log(f"  Dead neurons: {sae.get_dead_neurons().float().mean():.1%}")

                # Save SAE
                sae.save(self.output_dir / f"sae_layer_{layer}.pt")

    def analyze_features(self, sequences: list[str]):
        """Analyze SAE features.

        Args:
            sequences: Original sequences for analysis.
        """
        for layer, sae in self.saes.items():
            with self.step(f"Analyze features layer {layer}"):
                cache_key = self.cache_keys[(layer, "residual")]
                activations = self.cache.load(cache_key)

                # Analyze
                stats, global_stats = analyze_features(
                    sae=sae,
                    activations=activations[:50000],  # Sample
                    sequences=sequences[:5000] if sequences else None,
                    batch_size=512,
                    device=self.device,
                )

                self.feature_stats[layer] = {
                    "stats": stats,
                    "global": global_stats,
                }

                self.log(f"  Total features: {global_stats.total_features}")
                self.log(f"  Dead features: {global_stats.dead_features}")
                self.log(f"  Mean L0: {global_stats.mean_l0_sparsity:.1f}")

    def discover_circuits(self, sequences: list[str]):
        """Discover feature circuits."""
        if len(self.saes) < 2:
            self.log("Skipping circuit discovery (need 2+ SAE layers)")
            return

        with self.step("Discover circuits"):
            self.circuits = discover_circuits(
                backbone=self.backbone,
                saes=self.saes,
                sequences=sequences[:1000],
                method="correlation",
                correlation_threshold=self.config.circuit.correlation_threshold,
                device=self.device,
            )

            self.log(f"  Discovered {len(self.circuits)} circuits")

            # Save circuits
            circuits_file = self.output_dir / "circuits.json"
            with open(circuits_file, "w") as f:
                json.dump(
                    [c.to_dict() for c in self.circuits[:100]],
                    f, indent=2
                )

    def train_probes(
        self,
        atac_signal: torch.Tensor = None,
        chip_labels: torch.Tensor = None,
    ):
        """Train multi-modal alignment probes.

        Args:
            atac_signal: Optional ATAC-seq signal.
            chip_labels: Optional ChIP-seq labels.
        """
        if not (atac_signal is not None or chip_labels is not None):
            self.log("Skipping probe training (no signals provided)")
            return

        # Use the middle layer SAE
        layer = self.config.target_layers[len(self.config.target_layers) // 2]
        if layer not in self.saes:
            layer = list(self.saes.keys())[0]

        sae = self.saes[layer]
        cache_key = self.cache_keys[(layer, "residual")]
        activations = self.cache.load(cache_key)

        with self.step("Train probes"):
            aligner = MultiModalAligner(sae, device=self.device)

            if atac_signal is not None:
                self.log("  Training ATAC probe...")
                result = aligner.align_with_atac(activations, atac_signal)
                self.alignments["atac"] = result
                self.log(f"    AUROC: {result.probe_metrics.auroc:.3f}")

            if chip_labels is not None:
                self.log("  Training ChIP probe...")
                result = aligner.align_with_chip(activations, chip_labels)
                self.alignments["chip"] = result
                self.log(f"    AUROC: {result.probe_metrics.auroc:.3f}")

    def extract_motifs(self, sequences: list[str]):
        """Extract motifs for top features.

        Args:
            sequences: DNA sequences.
        """
        # Use first layer SAE
        layer = list(self.saes.keys())[0]
        sae = self.saes[layer]
        cache_key = self.cache_keys[(layer, "residual")]
        activations = self.cache.load(cache_key)

        with self.step("Extract motifs"):
            motifs = extract_feature_motifs(
                sae=sae,
                activations=activations[:10000],
                sequences=sequences[:1000] if sequences else [],
                max_features=100,
                device=self.device,
            )

            self.motifs = {m.feature_idx: m for m in motifs}
            self.log(f"  Analyzed {len(motifs)} features")

    def generate_explanations(self, use_llm: bool = False):
        """Generate feature explanations.

        Args:
            use_llm: Whether to use LLM for explanations.
        """
        if not self.feature_stats:
            self.log("Skipping explanations (no feature stats)")
            return

        with self.step("Generate explanations"):
            if use_llm:
                agent = ExplainerAgent(
                    model=self.config.agent.llm_model,
                    temperature=self.config.agent.temperature,
                )

                layer = list(self.feature_stats.keys())[0]
                stats = self.feature_stats[layer]["stats"]

                self.explanations = agent.batch_explain_features(
                    stats[:20],  # Limit for API costs
                    show_progress=True,
                )
            else:
                self.log("  Skipping LLM explanations (use --explain to enable)")

    def generate_reports(self):
        """Generate analysis reports."""
        with self.step("Generate reports"):
            if not self.feature_stats:
                self.log("  No feature stats to report")
                return

            layer = list(self.feature_stats.keys())[0]
            stats = self.feature_stats[layer]["stats"]
            global_stats = self.feature_stats[layer]["global"]

            motifs_list = list(self.motifs.values()) if hasattr(self, "motifs") else None

            outputs = generate_full_report(
                feature_stats=stats,
                global_stats=global_stats,
                output_dir=str(self.output_dir / "reports"),
                explanations=self.explanations if self.explanations else None,
                motifs=motifs_list,
                alignments=self.alignments if self.alignments else None,
                circuits=self.circuits if self.circuits else None,
            )

            for format_name, path in outputs.items():
                self.log(f"  {format_name}: {path}")

    def save_summary(self):
        """Save pipeline summary."""
        summary = {
            "config": self.config.to_dict(),
            "timings": self.timings,
            "results": {
                "layers_trained": list(self.saes.keys()),
                "circuits_discovered": len(self.circuits),
                "alignments": list(self.alignments.keys()),
            },
        }

        summary_file = self.output_dir / "pipeline_summary.json"
        with open(summary_file, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        self.log(f"Summary saved to {summary_file}")

    def run(
        self,
        sequences: list[str],
        layers: list[int] = None,
        atac_signal: torch.Tensor = None,
        chip_labels: torch.Tensor = None,
        discover_circuits: bool = True,
        extract_motifs: bool = True,
        use_llm: bool = False,
    ):
        """Run complete pipeline.

        Args:
            sequences: Input DNA sequences.
            layers: Layers to analyze.
            atac_signal: Optional ATAC-seq signal.
            chip_labels: Optional ChIP-seq labels.
            discover_circuits: Whether to discover circuits.
            extract_motifs: Whether to extract motifs.
            use_llm: Whether to use LLM for explanations.
        """
        layers = layers or self.config.target_layers

        self.log("=" * 60)
        self.log("GenomeCircuits Pipeline")
        self.log("=" * 60)
        self.log(f"Output: {self.output_dir}")
        self.log(f"Device: {self.device}")
        self.log(f"Sequences: {len(sequences)}")
        self.log(f"Layers: {layers}")
        self.log("")

        # Run pipeline steps
        self.load_backbone()
        self.cache_activations(sequences, layers)
        self.train_saes(layers)
        self.analyze_features(sequences)

        if discover_circuits:
            self.discover_circuits(sequences)

        if atac_signal is not None or chip_labels is not None:
            self.train_probes(atac_signal, chip_labels)

        if extract_motifs:
            self.extract_motifs(sequences)

        self.generate_explanations(use_llm)
        self.generate_reports()
        self.save_summary()

        # Print summary
        self.log("")
        self.log("=" * 60)
        self.log("Pipeline Complete!")
        self.log("=" * 60)

        total_time = sum(self.timings.values())
        self.log(f"Total time: {total_time:.1f}s")

        for step_name, elapsed in self.timings.items():
            pct = elapsed / total_time * 100
            self.log(f"  {step_name}: {elapsed:.1f}s ({pct:.0f}%)")


def generate_demo_sequences(n: int = 1000, length: int = 512) -> list[str]:
    """Generate random sequences for demo."""
    import random

    bases = "ACGT"
    return ["".join(random.choices(bases, k=length)) for _ in range(n)]


def main():
    parser = argparse.ArgumentParser(
        description="Run GenomeCircuits end-to-end pipeline"
    )

    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--cell-line", type=str, help="Cell line for benchmark data")
    parser.add_argument("--data-path", type=str, help="Path to sequence data")
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[12],
        help="Layers to analyze"
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs/pipeline",
        help="Output directory"
    )
    parser.add_argument("--demo", action="store_true", help="Run with demo data")
    parser.add_argument("--no-circuits", action="store_true", help="Skip circuit discovery")
    parser.add_argument("--no-motifs", action="store_true", help="Skip motif extraction")
    parser.add_argument("--explain", action="store_true", help="Use LLM explanations")
    parser.add_argument("--device", type=str, default="cuda", help="Device")

    args = parser.parse_args()

    # Load config
    if args.config:
        config = load_config(args.config)
    else:
        config = Config()

    config.target_layers = args.layers

    # Load or generate sequences
    if args.demo:
        print("Using demo sequences...")
        sequences = generate_demo_sequences(1000, 512)
    elif args.data_path:
        print(f"Loading sequences from {args.data_path}...")
        # Load from file
        sequences = []
        with open(args.data_path) as f:
            current = []
            for line in f:
                if line.startswith(">"):
                    if current:
                        sequences.append("".join(current))
                    current = []
                else:
                    current.append(line.strip())
            if current:
                sequences.append("".join(current))
        print(f"Loaded {len(sequences)} sequences")
    elif args.cell_line:
        print(f"Loading benchmark data for {args.cell_line}...")
        from genomecircuits.data.benchmarks import create_benchmark

        datasets = create_benchmark(args.cell_line)
        train_data = datasets["train"]
        sequences = [train_data[i]["sequence"] for i in range(len(train_data))]
        print(f"Loaded {len(sequences)} sequences")
    else:
        print("No data specified. Use --demo, --data-path, or --cell-line")
        print("Running with demo data...")
        sequences = generate_demo_sequences(1000, 512)

    # Run pipeline
    pipeline = Pipeline(
        config=config,
        output_dir=args.output_dir,
        device=args.device,
    )

    pipeline.run(
        sequences=sequences,
        layers=args.layers,
        discover_circuits=not args.no_circuits,
        extract_motifs=not args.no_motifs,
        use_llm=args.explain,
    )


if __name__ == "__main__":
    main()
