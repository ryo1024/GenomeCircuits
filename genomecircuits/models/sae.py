"""Sparse Autoencoder (SAE) for extracting interpretable features.

Implements sparse autoencoders with TopK and L1 sparsity, designed for
extracting interpretable features from DNA language model activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from genomecircuits.config import SAEConfig


@dataclass
class SAEOutput:
    """Output container for SAE forward pass."""

    reconstructed: torch.Tensor  # Reconstructed activations
    latents: torch.Tensor  # Sparse latent activations
    latents_pre_act: torch.Tensor  # Pre-activation latents (before sparsity)
    loss: torch.Tensor  # Total loss
    reconstruction_loss: torch.Tensor  # MSE reconstruction loss
    sparsity_loss: torch.Tensor  # Sparsity penalty (for L1)
    l0_sparsity: torch.Tensor  # Number of active features


class SparseAutoencoder(nn.Module):
    """Sparse Autoencoder for interpretability.

    Architecture:
        x -> encoder -> pre_activation -> sparsity -> latents -> decoder -> x_hat

    Supports:
    - TopK sparsity: Keep only top-k activations
    - L1 sparsity: L1 penalty on activations
    - Tied/untied encoder-decoder weights
    - Decoder column normalization
    """

    def __init__(
        self,
        config: Optional[SAEConfig] = None,
        input_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        sparsity_type: Optional[str] = None,
        k: Optional[int] = None,
        l1_coef: Optional[float] = None,
        tied_weights: Optional[bool] = None,
        normalize_decoder: Optional[bool] = None,
    ):
        """Initialize the Sparse Autoencoder.

        Args:
            config: SAEConfig object. If provided, other args override config values.
            input_dim: Input dimension (backbone hidden size).
            hidden_dim: Hidden/latent dimension.
            sparsity_type: "topk" or "l1".
            k: Number of active features for topk.
            l1_coef: L1 penalty coefficient.
            tied_weights: Whether to tie encoder/decoder weights.
            normalize_decoder: Whether to normalize decoder columns.
        """
        super().__init__()

        # Build config from args
        if config is None:
            config = SAEConfig()

        self.input_dim = input_dim or config.input_dim
        self.hidden_dim = hidden_dim or config.hidden_dim
        self.sparsity_type = sparsity_type or config.sparsity_type
        self.k = k or config.k
        self.l1_coef = l1_coef or config.l1_coef
        self.tied_weights = tied_weights if tied_weights is not None else config.tied_weights
        self.normalize_decoder = (
            normalize_decoder if normalize_decoder is not None else config.normalize_decoder
        )

        # Encoder: input_dim -> hidden_dim
        self.encoder = nn.Linear(self.input_dim, self.hidden_dim, bias=True)

        # Decoder: hidden_dim -> input_dim
        if self.tied_weights:
            self.decoder = None  # Use encoder weight transpose
        else:
            self.decoder = nn.Linear(self.hidden_dim, self.input_dim, bias=True)

        # Pre-encoder bias (centers input around 0)
        self.pre_bias = nn.Parameter(torch.zeros(self.input_dim))

        # Initialize weights
        self._init_weights()

        # Track dead neurons
        self.register_buffer("feature_counts", torch.zeros(self.hidden_dim))
        self.register_buffer("total_samples", torch.tensor(0))

    def _init_weights(self):
        """Initialize weights for stable training."""
        # Kaiming initialization for encoder
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.encoder.bias)

        if self.decoder is not None:
            # Initialize decoder as transpose of encoder (approximately)
            nn.init.kaiming_uniform_(self.decoder.weight, nonlinearity="linear")
            nn.init.zeros_(self.decoder.bias)

            # Optionally normalize decoder columns
            if self.normalize_decoder:
                self._normalize_decoder()

    def _normalize_decoder(self):
        """Normalize decoder columns to unit norm."""
        if self.decoder is not None:
            with torch.no_grad():
                self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)

    @property
    def decoder_weight(self) -> torch.Tensor:
        """Get decoder weight matrix."""
        if self.tied_weights:
            return self.encoder.weight.T
        return self.decoder.weight

    @property
    def decoder_bias(self) -> torch.Tensor:
        """Get decoder bias."""
        if self.tied_weights:
            return self.pre_bias  # Use pre_bias as output bias
        return self.decoder.bias

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to pre-activation latents.

        Args:
            x: Input tensor of shape (batch, input_dim) or (batch, seq, input_dim).

        Returns:
            Pre-activation latents.
        """
        # Handle sequence dimension
        original_shape = x.shape
        if x.dim() == 3:
            x = rearrange(x, "b s d -> (b s) d")

        # Center input
        x = x - self.pre_bias

        # Encode
        latents = self.encoder(x)

        # Restore shape if needed
        if len(original_shape) == 3:
            latents = rearrange(
                latents, "(b s) d -> b s d",
                b=original_shape[0], s=original_shape[1]
            )

        return latents

    def apply_sparsity(self, latents: torch.Tensor) -> torch.Tensor:
        """Apply sparsity constraint to latents.

        Args:
            latents: Pre-activation latent tensor.

        Returns:
            Sparse latent activations.
        """
        if self.sparsity_type == "topk":
            return self._topk_sparsity(latents)
        elif self.sparsity_type == "l1":
            # L1 uses ReLU activation; penalty applied in loss
            return F.relu(latents)
        else:
            raise ValueError(f"Unknown sparsity type: {self.sparsity_type}")

    def _topk_sparsity(self, latents: torch.Tensor) -> torch.Tensor:
        """Apply TopK sparsity.

        Args:
            latents: Pre-activation latents of shape (..., hidden_dim).

        Returns:
            Sparse latents with only top-k values non-zero.
        """
        # Apply ReLU first
        latents = F.relu(latents)

        # Get top-k values and indices
        topk_values, topk_indices = torch.topk(latents, k=self.k, dim=-1)

        # Create sparse output
        sparse_latents = torch.zeros_like(latents)
        sparse_latents.scatter_(-1, topk_indices, topk_values)

        return sparse_latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode sparse latents to reconstructed input.

        Args:
            latents: Sparse latent tensor.

        Returns:
            Reconstructed input.
        """
        # Handle sequence dimension
        original_shape = latents.shape
        if latents.dim() == 3:
            latents = rearrange(latents, "b s d -> (b s) d")

        # Decode
        if self.tied_weights:
            reconstructed = F.linear(latents, self.encoder.weight.T, self.pre_bias)
        else:
            reconstructed = self.decoder(latents)

        # Restore shape
        if len(original_shape) == 3:
            reconstructed = rearrange(
                reconstructed, "(b s) d -> b s d",
                b=original_shape[0], s=original_shape[1]
            )

        return reconstructed

    def forward(
        self,
        x: torch.Tensor,
        return_loss: bool = True,
    ) -> SAEOutput:
        """Forward pass through the SAE.

        Args:
            x: Input activations (batch, input_dim) or (batch, seq, input_dim).
            return_loss: Whether to compute losses.

        Returns:
            SAEOutput containing reconstructed, latents, and losses.
        """
        # Encode
        latents_pre_act = self.encode(x)

        # Apply sparsity
        latents = self.apply_sparsity(latents_pre_act)

        # Decode
        reconstructed = self.decode(latents)

        # Compute losses
        if return_loss:
            reconstruction_loss = F.mse_loss(reconstructed, x)

            if self.sparsity_type == "l1":
                sparsity_loss = self.l1_coef * latents.abs().mean()
            else:
                sparsity_loss = torch.tensor(0.0, device=x.device)

            loss = reconstruction_loss + sparsity_loss

            # L0 sparsity (number of active features)
            l0_sparsity = (latents > 0).float().sum(dim=-1).mean()
        else:
            loss = reconstruction_loss = sparsity_loss = l0_sparsity = torch.tensor(0.0)

        # Update feature counts for dead neuron tracking
        if self.training:
            with torch.no_grad():
                active_features = (latents > 0).any(dim=0)
                if latents.dim() == 3:
                    active_features = active_features.any(dim=0)
                self.feature_counts += active_features.float()
                self.total_samples += 1

        return SAEOutput(
            reconstructed=reconstructed,
            latents=latents,
            latents_pre_act=latents_pre_act,
            loss=loss,
            reconstruction_loss=reconstruction_loss,
            sparsity_loss=sparsity_loss,
            l0_sparsity=l0_sparsity,
        )

    def get_feature_activations(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Get sparse feature activations for input.

        Args:
            x: Input activations.

        Returns:
            Sparse feature activations.
        """
        with torch.no_grad():
            latents_pre_act = self.encode(x)
            latents = self.apply_sparsity(latents_pre_act)
        return latents

    def get_dead_neurons(self, threshold: float = 0.01) -> torch.Tensor:
        """Get indices of dead neurons (rarely activated).

        Args:
            threshold: Minimum activation frequency.

        Returns:
            Boolean mask of dead neurons.
        """
        if self.total_samples == 0:
            return torch.zeros(self.hidden_dim, dtype=torch.bool)

        frequencies = self.feature_counts / self.total_samples
        return frequencies < threshold

    def reset_dead_neurons(self, threshold: float = 0.01):
        """Reset dead neurons by reinitializing their weights.

        Args:
            threshold: Minimum activation frequency to consider alive.
        """
        dead_mask = self.get_dead_neurons(threshold)
        n_dead = dead_mask.sum().item()

        if n_dead == 0:
            return

        with torch.no_grad():
            # Reinitialize encoder weights for dead neurons
            nn.init.kaiming_uniform_(
                self.encoder.weight[dead_mask],
                nonlinearity="relu",
            )
            self.encoder.bias[dead_mask] = 0

            # Reinitialize decoder weights for dead neurons
            if self.decoder is not None:
                nn.init.kaiming_uniform_(
                    self.decoder.weight[:, dead_mask],
                    nonlinearity="linear",
                )

            # Reset counts
            self.feature_counts[dead_mask] = 0

    def get_decoder_directions(self) -> torch.Tensor:
        """Get decoder weight vectors (feature directions in activation space).

        Returns:
            Decoder weights of shape (hidden_dim, input_dim).
        """
        if self.tied_weights:
            return self.encoder.weight.data  # Shape: (hidden_dim, input_dim)
        return self.decoder.weight.data.T  # Transpose: (hidden_dim, input_dim)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input (convenience method).

        Args:
            x: Input activations.

        Returns:
            Reconstructed activations.
        """
        return self.forward(x, return_loss=False).reconstructed

    def save(self, path: str):
        """Save SAE state.

        Args:
            path: Path to save file.
        """
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "sparsity_type": self.sparsity_type,
                "k": self.k,
                "l1_coef": self.l1_coef,
                "tied_weights": self.tied_weights,
                "normalize_decoder": self.normalize_decoder,
            },
        }, path)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> "SparseAutoencoder":
        """Load SAE from file.

        Args:
            path: Path to saved file.
            map_location: Device to load to.

        Returns:
            Loaded SparseAutoencoder.
        """
        checkpoint = torch.load(path, map_location=map_location)
        config = checkpoint["config"]

        sae = cls(**config)
        sae.load_state_dict(checkpoint["state_dict"])

        return sae

    def __repr__(self) -> str:
        dead_pct = 100 * self.get_dead_neurons().float().mean().item()
        return (
            f"SparseAutoencoder(\n"
            f"  input_dim={self.input_dim},\n"
            f"  hidden_dim={self.hidden_dim},\n"
            f"  expansion={self.hidden_dim / self.input_dim:.1f}x,\n"
            f"  sparsity={self.sparsity_type}(k={self.k}),\n"
            f"  tied_weights={self.tied_weights},\n"
            f"  dead_neurons={dead_pct:.1f}%\n"
            f")"
        )


class GatedSAE(SparseAutoencoder):
    """Gated Sparse Autoencoder variant.

    Uses separate gating and magnitude pathways for potentially
    better feature learning.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Additional gating encoder
        self.gate_encoder = nn.Linear(self.input_dim, self.hidden_dim, bias=True)
        nn.init.kaiming_uniform_(self.gate_encoder.weight, nonlinearity="relu")
        nn.init.zeros_(self.gate_encoder.bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode with gating.

        Returns:
            Tuple of (magnitude, gate) tensors.
        """
        original_shape = x.shape
        if x.dim() == 3:
            x = rearrange(x, "b s d -> (b s) d")

        x = x - self.pre_bias
        magnitude = self.encoder(x)
        gate = torch.sigmoid(self.gate_encoder(x))

        if len(original_shape) == 3:
            magnitude = rearrange(magnitude, "(b s) d -> b s d",
                                  b=original_shape[0], s=original_shape[1])
            gate = rearrange(gate, "(b s) d -> b s d",
                            b=original_shape[0], s=original_shape[1])

        return magnitude, gate

    def forward(self, x: torch.Tensor, return_loss: bool = True) -> SAEOutput:
        """Forward pass with gating."""
        magnitude, gate = self.encode(x)

        # Apply gating
        latents_pre_act = magnitude * gate

        # Apply sparsity
        latents = self.apply_sparsity(latents_pre_act)

        # Decode
        reconstructed = self.decode(latents)

        if return_loss:
            reconstruction_loss = F.mse_loss(reconstructed, x)
            sparsity_loss = self.l1_coef * latents.abs().mean() if self.sparsity_type == "l1" else 0
            loss = reconstruction_loss + sparsity_loss
            l0_sparsity = (latents > 0).float().sum(dim=-1).mean()
        else:
            loss = reconstruction_loss = sparsity_loss = l0_sparsity = torch.tensor(0.0)

        return SAEOutput(
            reconstructed=reconstructed,
            latents=latents,
            latents_pre_act=latents_pre_act,
            loss=loss,
            reconstruction_loss=reconstruction_loss,
            sparsity_loss=sparsity_loss,
            l0_sparsity=l0_sparsity,
        )
