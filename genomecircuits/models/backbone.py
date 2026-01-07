"""DNA Language Model Backbone Wrapper.

Provides a unified interface for DNA language models with activation hooking
capabilities for interpretability research.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from genomecircuits.config import BackboneConfig


@dataclass
class HookPoint:
    """Represents a hookable location in the model."""

    name: str
    layer_idx: Optional[int] = None
    component: str = "residual"  # residual, mlp, attention, attention_output


@dataclass
class ActivationOutput:
    """Container for model outputs with captured activations."""

    logits: torch.Tensor
    hidden_states: Optional[tuple[torch.Tensor, ...]] = None
    attentions: Optional[tuple[torch.Tensor, ...]] = None
    hooked_activations: dict[str, torch.Tensor] = None

    def __post_init__(self):
        if self.hooked_activations is None:
            self.hooked_activations = {}


class DNABackbone(nn.Module):
    """Wrapper for DNA language models with activation hooking support.

    Supports:
    - Nucleotide Transformer (primary)
    - DNABERT-2
    - Other HuggingFace transformer models

    Features:
    - Activation hooks at any layer/component
    - Efficient batched inference
    - Memory management for large sequences
    """

    def __init__(
        self,
        config: Optional[BackboneConfig] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
    ):
        """Initialize the backbone model.

        Args:
            config: BackboneConfig object. If provided, other args are ignored.
            model_name: HuggingFace model name (if config not provided).
            device: Device to load model on.
            dtype: Data type for model weights.
        """
        super().__init__()

        if config is not None:
            self.config = config
        else:
            self.config = BackboneConfig(
                model_name=model_name or "InstaDeepAI/nucleotide-transformer-500m-1000g",
                device=device or "cuda" if torch.cuda.is_available() else "cpu",
                dtype=dtype or "float16",
            )

        self._dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        self.dtype = self._dtype_map.get(self.config.dtype, torch.float32)

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
        )

        # Move to device
        self.device = torch.device(self.config.device)
        self.model.to(self.device)

        # Enable gradient checkpointing if requested
        if self.config.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Hook management
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._hook_activations: dict[str, torch.Tensor] = {}
        self._hook_functions: dict[str, Callable] = {}

        # Cache model architecture info
        self._setup_architecture_info()

    def _setup_architecture_info(self):
        """Extract architecture information from the model."""
        # Try to detect model type and layer structure
        if hasattr(self.model, "encoder"):
            self._encoder = self.model.encoder
            if hasattr(self._encoder, "layer"):
                self._layers = self._encoder.layer
            elif hasattr(self._encoder, "layers"):
                self._layers = self._encoder.layers
            else:
                self._layers = []
        elif hasattr(self.model, "transformer"):
            self._encoder = self.model.transformer
            if hasattr(self._encoder, "layer"):
                self._layers = self._encoder.layer
            elif hasattr(self._encoder, "h"):
                self._layers = self._encoder.h
            else:
                self._layers = []
        else:
            self._encoder = self.model
            self._layers = []

        self.num_layers = len(self._layers)

        # Get hidden size
        if hasattr(self.model.config, "hidden_size"):
            self.hidden_size = self.model.config.hidden_size
        elif hasattr(self.model.config, "d_model"):
            self.hidden_size = self.model.config.d_model
        else:
            self.hidden_size = 768  # Default fallback

    @property
    def num_parameters(self) -> int:
        """Return total number of model parameters."""
        return sum(p.numel() for p in self.model.parameters())

    def get_hookable_points(self) -> list[HookPoint]:
        """Return list of all hookable points in the model."""
        points = []
        for i in range(self.num_layers):
            points.extend([
                HookPoint(f"layer_{i}_residual", i, "residual"),
                HookPoint(f"layer_{i}_attention", i, "attention"),
                HookPoint(f"layer_{i}_attention_output", i, "attention_output"),
                HookPoint(f"layer_{i}_mlp", i, "mlp"),
                HookPoint(f"layer_{i}_mlp_output", i, "mlp_output"),
            ])
        return points

    def _get_hook_module(self, hook_point: HookPoint) -> nn.Module:
        """Get the module corresponding to a hook point."""
        if hook_point.layer_idx is None or hook_point.layer_idx >= len(self._layers):
            raise ValueError(f"Invalid layer index: {hook_point.layer_idx}")

        layer = self._layers[hook_point.layer_idx]

        if hook_point.component == "residual":
            return layer
        elif hook_point.component in ("attention", "attention_output"):
            if hasattr(layer, "attention"):
                return layer.attention
            elif hasattr(layer, "self_attn"):
                return layer.self_attn
        elif hook_point.component in ("mlp", "mlp_output"):
            if hasattr(layer, "mlp"):
                return layer.mlp
            elif hasattr(layer, "intermediate"):
                return layer.intermediate
            elif hasattr(layer, "feed_forward"):
                return layer.feed_forward

        raise ValueError(f"Could not find module for hook point: {hook_point}")

    def register_hook(
        self,
        hook_point: HookPoint | str,
        hook_fn: Optional[Callable] = None,
        layer_idx: Optional[int] = None,
    ) -> None:
        """Register an activation hook at the specified point.

        Args:
            hook_point: HookPoint object or string name.
            hook_fn: Custom hook function. If None, activations are stored.
            layer_idx: Layer index if hook_point is a string.
        """
        if isinstance(hook_point, str):
            # Parse string format: "layer_X_component" or just "component"
            if hook_point.startswith("layer_"):
                parts = hook_point.split("_")
                layer_idx = int(parts[1])
                component = "_".join(parts[2:])
            else:
                component = hook_point
                if layer_idx is None:
                    raise ValueError("layer_idx required when hook_point is component name")

            hook_point = HookPoint(
                name=f"layer_{layer_idx}_{component}",
                layer_idx=layer_idx,
                component=component,
            )

        # Default hook function stores activations
        if hook_fn is None:
            def hook_fn(module, input, output, name=hook_point.name):
                if isinstance(output, tuple):
                    self._hook_activations[name] = output[0].detach()
                else:
                    self._hook_activations[name] = output.detach()

        module = self._get_hook_module(hook_point)
        handle = module.register_forward_hook(hook_fn)
        self._hooks.append(handle)
        self._hook_functions[hook_point.name] = hook_fn

    def register_hooks_at_layers(
        self,
        layers: list[int],
        components: list[str] = ["residual"],
    ) -> None:
        """Register hooks at multiple layers and components.

        Args:
            layers: List of layer indices.
            components: List of component types to hook.
        """
        for layer_idx in layers:
            for component in components:
                hook_point = HookPoint(
                    name=f"layer_{layer_idx}_{component}",
                    layer_idx=layer_idx,
                    component=component,
                )
                self.register_hook(hook_point)

    def clear_hooks(self) -> None:
        """Remove all registered hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._hook_functions.clear()
        self._hook_activations.clear()

    def clear_activations(self) -> None:
        """Clear stored hook activations."""
        self._hook_activations.clear()

    @contextmanager
    def hooks_context(
        self,
        layers: list[int],
        components: list[str] = ["residual"],
    ):
        """Context manager for temporary hook registration.

        Args:
            layers: Layer indices to hook.
            components: Components to hook at each layer.

        Yields:
            Self for chaining.
        """
        self.register_hooks_at_layers(layers, components)
        try:
            yield self
        finally:
            self.clear_hooks()

    def tokenize(
        self,
        sequences: str | list[str],
        max_length: Optional[int] = None,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        """Tokenize DNA sequences.

        Args:
            sequences: Single sequence or list of sequences.
            max_length: Maximum sequence length.
            return_tensors: Return format.

        Returns:
            Tokenized inputs dictionary.
        """
        if isinstance(sequences, str):
            sequences = [sequences]

        max_length = max_length or self.config.max_length

        return self.tokenizer(
            sequences,
            return_tensors=return_tensors,
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        sequences: Optional[str | list[str]] = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> ActivationOutput:
        """Forward pass with optional activation capture.

        Args:
            input_ids: Tokenized input IDs.
            attention_mask: Attention mask.
            sequences: Raw DNA sequences (alternative to input_ids).
            output_hidden_states: Whether to output all hidden states.
            output_attentions: Whether to output attention weights.

        Returns:
            ActivationOutput containing model outputs and hooked activations.
        """
        # Clear previous activations
        self.clear_activations()

        # Tokenize if sequences provided
        if sequences is not None:
            tokens = self.tokenize(sequences)
            input_ids = tokens["input_ids"]
            attention_mask = tokens.get("attention_mask")

        # Move to device
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Forward pass
        with torch.cuda.amp.autocast(dtype=self.dtype):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states,
                output_attentions=output_attentions,
            )

        # Extract outputs
        if hasattr(outputs, "last_hidden_state"):
            logits = outputs.last_hidden_state
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs[0]

        hidden_states = getattr(outputs, "hidden_states", None)
        attentions = getattr(outputs, "attentions", None)

        return ActivationOutput(
            logits=logits,
            hidden_states=hidden_states,
            attentions=attentions,
            hooked_activations=dict(self._hook_activations),
        )

    def get_activations(
        self,
        sequences: str | list[str],
        layers: list[int],
        components: list[str] = ["residual"],
        batch_size: int = 8,
    ) -> dict[str, torch.Tensor]:
        """Get activations for sequences at specified layers.

        Args:
            sequences: DNA sequences.
            layers: Layer indices to extract.
            components: Components to extract.
            batch_size: Batch size for processing.

        Returns:
            Dictionary mapping hook names to activation tensors.
        """
        if isinstance(sequences, str):
            sequences = [sequences]

        all_activations = {}

        with self.hooks_context(layers, components):
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i : i + batch_size]
                _ = self.forward(sequences=batch)

                # Accumulate activations
                for name, act in self._hook_activations.items():
                    if name not in all_activations:
                        all_activations[name] = []
                    all_activations[name].append(act.cpu())

        # Concatenate batches
        for name in all_activations:
            all_activations[name] = torch.cat(all_activations[name], dim=0)

        return all_activations

    @torch.no_grad()
    def embed(
        self,
        sequences: str | list[str],
        pooling: str = "mean",
    ) -> torch.Tensor:
        """Get sequence embeddings.

        Args:
            sequences: DNA sequences.
            pooling: Pooling strategy (mean, cls, max).

        Returns:
            Sequence embeddings tensor.
        """
        output = self.forward(sequences=sequences)
        hidden = output.logits

        if pooling == "mean":
            return hidden.mean(dim=1)
        elif pooling == "cls":
            return hidden[:, 0]
        elif pooling == "max":
            return hidden.max(dim=1).values
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

    def __repr__(self) -> str:
        return (
            f"DNABackbone(\n"
            f"  model_name={self.config.model_name},\n"
            f"  num_layers={self.num_layers},\n"
            f"  hidden_size={self.hidden_size},\n"
            f"  num_parameters={self.num_parameters:,},\n"
            f"  device={self.device},\n"
            f"  dtype={self.dtype}\n"
            f")"
        )
