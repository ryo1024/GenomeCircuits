"""Multi-GPU training utilities for GenomeCircuits.

Provides helpers for:
- DataParallel training (single node, multiple GPUs)
- DistributedDataParallel training (multi-node)
- Gradient synchronization
- Model checkpointing for distributed training
"""

import os
from typing import Optional
import torch
import torch.distributed as dist
from torch.nn.parallel import DataParallel, DistributedDataParallel


def setup_distributed(
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    backend: str = "nccl",
) -> tuple[int, int]:
    """Initialize distributed training.

    Args:
        rank: Process rank (defaults to RANK env variable).
        world_size: Total number of processes (defaults to WORLD_SIZE env variable).
        backend: Distributed backend (nccl for GPU, gloo for CPU).

    Returns:
        Tuple of (rank, world_size).
    """
    if rank is None:
        rank = int(os.environ.get("RANK", 0))
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
        )
        torch.cuda.set_device(rank)

    return rank, world_size


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_for_distributed(
    model: torch.nn.Module,
    device_ids: Optional[list[int]] = None,
    use_ddp: bool = False,
) -> torch.nn.Module:
    """Wrap model for multi-GPU training.

    Args:
        model: Model to wrap.
        device_ids: GPU device IDs to use (None = all available).
        use_ddp: Use DistributedDataParallel instead of DataParallel.

    Returns:
        Wrapped model.
    """
    if not torch.cuda.is_available():
        return model

    # Get device IDs
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count()))

    if len(device_ids) == 0:
        return model
    elif len(device_ids) == 1:
        model = model.to(f"cuda:{device_ids[0]}")
        return model

    # Multi-GPU setup
    if use_ddp:
        # DistributedDataParallel
        if not dist.is_initialized():
            raise RuntimeError(
                "DistributedDataParallel requires distributed training to be initialized. "
                "Call setup_distributed() first."
            )
        model = model.to(f"cuda:{dist.get_rank()}")
        model = DistributedDataParallel(
            model,
            device_ids=[dist.get_rank()],
            output_device=dist.get_rank(),
        )
    else:
        # DataParallel
        model = model.to(f"cuda:{device_ids[0]}")
        model = DataParallel(model, device_ids=device_ids)

    return model


def get_model_from_parallel(model: torch.nn.Module) -> torch.nn.Module:
    """Extract underlying model from DataParallel/DistributedDataParallel wrapper.

    Args:
        model: Potentially wrapped model.

    Returns:
        Underlying model.
    """
    if isinstance(model, (DataParallel, DistributedDataParallel)):
        return model.module
    return model


def save_checkpoint_distributed(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    rank: int = 0,
    **kwargs,
):
    """Save checkpoint in distributed training.

    Only saves from rank 0 to avoid file conflicts.

    Args:
        model: Model to save.
        optimizer: Optimizer to save.
        path: Checkpoint path.
        rank: Current process rank.
        **kwargs: Additional data to save.
    """
    if rank == 0:
        # Extract underlying model if wrapped
        model_to_save = get_model_from_parallel(model)

        checkpoint = {
            "model_state_dict": model_to_save.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            **kwargs,
        }
        torch.save(checkpoint, path)


def load_checkpoint_distributed(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    map_location: Optional[str] = None,
) -> dict:
    """Load checkpoint in distributed training.

    Handles loading into DataParallel/DistributedDataParallel wrapped models.

    Args:
        model: Model to load into.
        optimizer: Optional optimizer to load into.
        path: Checkpoint path.
        map_location: Device to load to.

    Returns:
        Checkpoint dictionary with additional data.
    """
    checkpoint = torch.load(path, map_location=map_location)

    # Extract underlying model if wrapped
    model_to_load = get_model_from_parallel(model)
    model_to_load.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


class DistributedSampler:
    """Simple distributed data sampler.

    Splits dataset across multiple processes.
    """

    def __init__(
        self,
        dataset_size: int,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
    ):
        """Initialize sampler.

        Args:
            dataset_size: Total dataset size.
            num_replicas: Number of processes.
            rank: Current process rank.
            shuffle: Whether to shuffle.
            seed: Random seed.
        """
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        # Compute per-rank size
        self.num_samples = int(dataset_size / num_replicas)
        self.total_size = self.num_samples * num_replicas

    def __iter__(self):
        if self.shuffle:
            # Deterministic shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.dataset_size, generator=g).tolist()
        else:
            indices = list(range(self.dataset_size))

        # Pad to make it evenly divisible
        indices += indices[: (self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # Subsample for this rank
        indices = indices[self.rank : self.total_size : self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        """Set epoch for shuffling."""
        self.epoch = epoch


# Example usage
if __name__ == "__main__":
    # Single-node, multi-GPU with DataParallel
    model = torch.nn.Linear(10, 10)
    model = wrap_model_for_distributed(model, device_ids=[0, 1, 2, 3])

    # Multi-node with DistributedDataParallel
    # rank, world_size = setup_distributed()
    # model = wrap_model_for_distributed(model, use_ddp=True)
    # ...training...
    # cleanup_distributed()
