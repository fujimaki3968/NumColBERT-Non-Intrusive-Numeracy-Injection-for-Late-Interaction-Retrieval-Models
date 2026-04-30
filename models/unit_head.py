"""Unit classification head for DeepQuant-style ColBERT.

This module implements a unit ID prediction head that classifies numeric tokens
into unit categories using gated pooling over multiple tokens.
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


class UnitHead(nn.Module):
    """Unit classification head with gated pooling over K slots.

    This head predicts unit IDs from numeric token embeddings.
    Inputs: (B, K, D) -> per-slot logits (B, K, C) and pooled logits (B, C)
    """

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.1) -> None:
        """Initialize unit classification head.

        Args:
            hidden_dim: Input embedding dimension
            num_classes: Number of unit classes
            dropout: Dropout rate
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        for m in list(self.classifier) + list(self.gate):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        slots: Tensor | Mapping[str, Tensor],
    ) -> dict[str, Tensor] | Mapping[str, Tensor]:
        """Compute per-slot logits and pooled logits.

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

        logits = self.classifier(slots)  # (B, K, C)
        gate_logits = self.gate(slots).squeeze(-1)  # (B, K)
        weights = F.softmax(gate_logits, dim=1)  # (B, K)
        pooled = (logits * weights.unsqueeze(-1)).sum(dim=1)  # (B, C)

        if squeeze_output:
            logits = logits.squeeze(0)
            pooled = pooled.squeeze(0)
            weights = weights.squeeze(0)

        return {"slot_logits": logits, "pooled_logits": pooled, "slot_weights": weights}

    def get_config_dict(self) -> dict[str, Any]:
        """Return serializable configuration."""
        return {
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout,
        }

    def save(self, output_path: str, safe_serialization: bool = True) -> None:
        """Persist weights and config for SentenceTransformer interoperability."""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "config.json"
        config_path.write_text(
            json.dumps(self.get_config_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if safe_serialization and save_safetensors_model is not None:
            save_safetensors_model(self, str(output_dir / "model.safetensors"))
        else:
            torch.save(self.state_dict(), str(output_dir / "pytorch_model.bin"))

    @classmethod
    def load(cls, input_path: str) -> UnitHead:
        """Load module from disk."""
        input_dir = Path(input_path)
        config = json.loads((input_dir / "config.json").read_text(encoding="utf-8"))

        model = cls(**config)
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
