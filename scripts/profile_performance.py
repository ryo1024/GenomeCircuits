#!/usr/bin/env python3
"""Profile GenomeCircuits performance bottlenecks.

Profiles key operations to identify memory and speed bottlenecks:
- Activation caching
- SAE forward/backward passes
- Circuit discovery
- Probe training
- Multi-modal alignment

Usage:
    python scripts/profile_performance.py --profile all
    python scripts/profile_performance.py --profile sae --sae-path outputs/sae.pt
"""

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Callable, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np


def get_memory_usage() -> dict[str, float]:
    """Get current memory usage.

    Returns:
        Dictionary with CPU and GPU memory usage in MB.
    """
    import psutil
    import torch

    mem_info = {
        "cpu_used_mb": psutil.Process().memory_info().rss / 1024 / 1024,
        "cpu_available_mb": psutil.virtual_memory().available / 1024 / 1024,
    }

    if torch.cuda.is_available():
        mem_info["gpu_used_mb"] = torch.cuda.memory_allocated() / 1024 / 1024
        mem_info["gpu_reserved_mb"] = torch.cuda.memory_reserved() / 1024 / 1024
        mem_info["gpu_total_mb"] = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024

    return mem_info


def profile_function(
    func: Callable,
    name: str,
    n_runs: int = 10,
    warmup: int = 2,
) -> dict[str, Any]:
    """Profile a function's performance.

    Args:
        func: Function to profile.
        name: Function name for reporting.
        n_runs: Number of profiling runs.
        warmup: Number of warmup runs.

    Returns:
        Profiling statistics.
    """
    print(f"\nProfiling: {name}")
    print(f"  Runs: {n_runs} (+ {warmup} warmup)")

    # Get baseline memory
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    mem_before = get_memory_usage()

    # Warmup
    for _ in range(warmup):
        func()

    # Profile
    times = []
    for i in range(n_runs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        result = func()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.perf_counter()

        times.append(end_time - start_time)

    # Get peak memory
    mem_after = get_memory_usage()

    # Compute statistics
    times = np.array(times)
    stats = {
        "name": name,
        "n_runs": n_runs,
        "mean_time_s": float(np.mean(times)),
        "std_time_s": float(np.std(times)),
        "min_time_s": float(np.min(times)),
        "max_time_s": float(np.max(times)),
        "memory_before_mb": mem_before,
        "memory_after_mb": mem_after,
    }

    # Print results
    print(f"  Time: {stats['mean_time_s']:.3f} ± {stats['std_time_s']:.3f} s")
    print(f"  CPU memory: {mem_before['cpu_used_mb']:.1f} -> {mem_after['cpu_used_mb']:.1f} MB")
    if "gpu_used_mb" in mem_before:
        print(f"  GPU memory: {mem_before['gpu_used_mb']:.1f} -> {mem_after['gpu_used_mb']:.1f} MB")

    return stats


def profile_activation_caching(n_sequences: int = 100, seq_length: int = 512, device: str = "cuda"):
    """Profile activation caching."""
    import torch
    from transformers import AutoModel
    from genomecircuits.models.cache import ActivationCache

    print("\n" + "=" * 60)
    print("Profiling: Activation Caching")
    print("=" * 60)

    # Load model
    print("Loading model...")
    model = AutoModel.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-1000g")
    model = model.to(device)
    model.eval()

    # Generate dummy data
    dummy_input = torch.randint(0, 4096, (n_sequences, seq_length)).to(device)

    def forward_pass():
        with torch.no_grad():
            outputs = model(dummy_input)
        return outputs

    def cached_forward():
        cache = ActivationCache()
        with cache.capture(model, layers=[6, 12, 18], components=["residual"]):
            with torch.no_grad():
                outputs = model(dummy_input)
        return cache.get_activations()

    # Profile
    stats = {}
    stats["forward_only"] = profile_function(forward_pass, "Forward pass (no caching)", n_runs=10)
    stats["forward_cached"] = profile_function(cached_forward, "Forward pass (with caching)", n_runs=10)

    # Compute overhead
    overhead = (stats["forward_cached"]["mean_time_s"] / stats["forward_only"]["mean_time_s"] - 1) * 100
    print(f"\nCaching overhead: {overhead:.1f}%")

    return stats


def profile_sae_operations(sae_path: str = None, batch_size: int = 2048, device: str = "cuda"):
    """Profile SAE forward/backward passes."""
    import torch
    from genomecircuits.models.sae import SparseAutoencoder

    print("\n" + "=" * 60)
    print("Profiling: SAE Operations")
    print("=" * 60)

    # Load or create SAE
    if sae_path:
        print(f"Loading SAE from {sae_path}...")
        sae = SparseAutoencoder.load(sae_path, map_location=device)
    else:
        print("Creating dummy SAE...")
        sae = SparseAutoencoder(
            input_dim=768,
            hidden_dim=8192,
            sparsity_type="topk",
            k=48,
        ).to(device)

    # Generate dummy activations
    dummy_input = torch.randn(batch_size, sae.input_dim).to(device)

    def sae_forward():
        with torch.no_grad():
            output = sae(dummy_input, return_loss=False)
        return output

    def sae_forward_with_loss():
        with torch.no_grad():
            output = sae(dummy_input, return_loss=True)
        return output

    def sae_backward():
        sae.zero_grad()
        output = sae(dummy_input, return_loss=True)
        output.reconstruction_loss.backward()
        return output

    # Profile
    stats = {}
    stats["forward"] = profile_function(sae_forward, "SAE forward (no loss)", n_runs=20)
    stats["forward_loss"] = profile_function(sae_forward_with_loss, "SAE forward (with loss)", n_runs=20)
    stats["backward"] = profile_function(sae_backward, "SAE forward + backward", n_runs=20)

    # Compute throughput
    throughput = batch_size / stats["forward"]["mean_time_s"]
    print(f"\nThroughput: {throughput:.0f} samples/sec")

    return stats


def profile_circuit_discovery(n_features: int = 8192, n_samples: int = 10000, device: str = "cuda"):
    """Profile circuit discovery operations."""
    import torch
    from genomecircuits.circuits.discovery import CircuitDiscovery

    print("\n" + "=" * 60)
    print("Profiling: Circuit Discovery")
    print("=" * 60)

    discovery = CircuitDiscovery()

    # Generate dummy feature activations
    dummy_features = torch.rand(n_samples, n_features).to(device)

    def discover_circuits():
        edges = discovery.discover_correlation_circuits(
            dummy_features.cpu().numpy(),
            top_k=100,
            threshold=0.3,
        )
        circuits = discovery.build_circuits(edges, max_depth=3)
        return circuits

    stats = profile_function(discover_circuits, "Circuit discovery", n_runs=5)

    return stats


def profile_data_loading(data_path: str, batch_size: int = 32):
    """Profile data loading operations."""
    from genomecircuits.data.loaders import DNASequenceDataset
    from torch.utils.data import DataLoader

    print("\n" + "=" * 60)
    print("Profiling: Data Loading")
    print("=" * 60)

    dataset = DNASequenceDataset(data_path)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4)

    def load_batch():
        for batch in loader:
            break  # Just load one batch
        return batch

    stats = profile_function(load_batch, "Data loading (1 batch)", n_runs=20)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Profile GenomeCircuits performance")

    parser.add_argument(
        "--profile",
        type=str,
        choices=["all", "cache", "sae", "circuits", "data"],
        default="all",
        help="Which component to profile",
    )
    parser.add_argument(
        "--sae-path",
        type=str,
        help="Path to trained SAE (optional)",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        help="Path to test data (optional)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if __name__ == "__main__" else "cpu",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="profile_results.json",
        help="Output file for results",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("GenomeCircuits Performance Profiler")
    print("=" * 60)
    print(f"Device: {args.device}")

    # Check dependencies
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        if args.device == "cuda":
            print(f"CUDA: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("Error: PyTorch not installed")
        sys.exit(1)

    results = {}

    # Run profiling
    try:
        if args.profile in ["all", "cache"]:
            results["cache"] = profile_activation_caching(device=args.device)

        if args.profile in ["all", "sae"]:
            results["sae"] = profile_sae_operations(
                sae_path=args.sae_path,
                device=args.device,
            )

        if args.profile in ["all", "circuits"]:
            results["circuits"] = profile_circuit_discovery(device=args.device)

        if args.profile in ["all", "data"] and args.data_path:
            results["data"] = profile_data_loading(args.data_path)

    except Exception as e:
        print(f"\nError during profiling: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Save results
    print("\n" + "=" * 60)
    print("Profiling Complete")
    print("=" * 60)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Print summary
    print("\nSummary:")
    for component, component_stats in results.items():
        print(f"\n{component.upper()}:")
        if isinstance(component_stats, dict):
            for op_name, op_stats in component_stats.items():
                if isinstance(op_stats, dict) and "mean_time_s" in op_stats:
                    print(f"  {op_name}: {op_stats['mean_time_s']:.3f}s")


if __name__ == "__main__":
    main()
