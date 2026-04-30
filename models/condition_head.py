"""Condition type classification head for NumColBERT.

This module implements a condition type prediction head that classifies queries
into numerical condition categories (equal, less_than, greater_than, between)
using gated pooling over multiple tokens.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

try:
    from safetensors.torch import load_model as load_safetensors_model
    from safetensors.torch import save_model as save_safetensors_model
except ImportError:  # pragma: no cover
    load_safetensors_model = None
    save_safetensors_model = None


class ConditionHead(nn.Module):
    """Condition type classification head with gated pooling over K slots.

    This head predicts numerical condition types from query embeddings:
    - 0: equal
    - 1: less_than
    - 2: greater_than
    - 3: between

    Architecture follows UnitHead pattern with classification branch + gated pooling.
    Inputs: (B, K, D) -> per-slot logits (B, K, 4) and pooled logits (B, 4)
    """

    def __init__(self, hidden_dim: int, num_classes: int = 4, dropout: float = 0.1) -> None:
        """Initialize condition type classification head.

        Args:
            hidden_dim: Input embedding dimension (typically 768 for BERT)
            num_classes: Number of condition classes (default: 4)
            dropout: Dropout rate (default: 0.1)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout

        # Classification branch: hidden_dim -> hidden_dim//2 -> num_classes
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        # Gate branch: hidden_dim -> hidden_dim//2 -> 1
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Xavier uniform initialization
        for m in list(self.classifier) + list(self.gate):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        slots: Tensor | Mapping[str, Tensor],
    ) -> dict[str, Tensor] | Mapping[str, Tensor]:
        """Compute per-slot condition logits and pooled logits.

        Args:
            slots: Numeric token embeddings (B, K, D) or (K, D) or features dict

        Returns:
            Dictionary with:
            - "slot_logits": Per-slot logits (B, K, num_classes) or (K, num_classes)
            - "pooled_logits": Pooled logits (B, num_classes) or (num_classes,)
            - "slot_weights": Gate weights (B, K) or (K,)
        """
        if isinstance(slots, Mapping):
            # SentenceTransformers may attempt to run this module as part of its sequential stack.
            # In that context we simply passthrough the features dict unchanged.
            return dict(slots)

        # Handle single sample case
        tensor_dim_2d = 2
        if slots.dim() == tensor_dim_2d:
            slots = slots.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        # Compute logits and gated pooling
        logits = self.classifier(slots)  # (B, K, num_classes)
        gate_logits = self.gate(slots).squeeze(-1)  # (B, K)
        weights = F.softmax(gate_logits, dim=1)  # (B, K)
        pooled = (logits * weights.unsqueeze(-1)).sum(dim=1)  # (B, num_classes)

        if squeeze_output:
            logits = logits.squeeze(0)
            pooled = pooled.squeeze(0)
            weights = weights.squeeze(0)

        return {"slot_logits": logits, "pooled_logits": pooled, "slot_weights": weights}

    def get_config_dict(self) -> dict[str, Any]:
        """Return serializable configuration for SentenceTransformer saves."""
        return {
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout,
        }

    def save(self, output_path: str, safe_serialization: bool = True) -> None:
        """Persist weights and config for SentenceTransformer interoperability.

        Args:
            output_path: Directory to save configuration and weights
            safe_serialization: Whether to use safetensors format (default: True)
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        config_path = output_dir / "config.json"
        config_path.write_text(
            json.dumps(self.get_config_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Save weights
        if safe_serialization and save_safetensors_model is not None:
            save_safetensors_model(self, str(output_dir / "model.safetensors"))
        else:
            torch.save(self.state_dict(), str(output_dir / "pytorch_model.bin"))

    @classmethod
    def load(cls, input_path: str) -> ConditionHead:
        """Load condition head from disk.

        Args:
            input_path: Directory containing config.json and model weights

        Returns:
            Loaded ConditionHead instance
        """
        input_dir = Path(input_path)
        config = json.loads((input_dir / "config.json").read_text(encoding="utf-8"))

        model = cls(**config)

        # Load weights (prefer safetensors if available)
        safetensors_path = input_dir / "model.safetensors"
        if safetensors_path.exists() and load_safetensors_model is not None:
            load_safetensors_model(model, str(safetensors_path))
        else:
            state = torch.load(
                str(input_dir / "pytorch_model.bin"),
                map_location=torch.device("cpu"),
                weights_only=True,
            )
            model.load_state_dict(state)

        return model
