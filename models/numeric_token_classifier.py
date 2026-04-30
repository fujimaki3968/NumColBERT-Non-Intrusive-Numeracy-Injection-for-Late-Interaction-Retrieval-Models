"""Numeric token classification module for DeepQuant-style ColBERT.

This module performs token-level binary classification to identify numeric tokens
in tokenized sequences. It uses a neural network head to predict whether each
token corresponds to a numeric value (class 1) or not (class 0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

try:
    from safetensors.torch import load_model as load_safetensors_model
    from safetensors.torch import save_model as save_safetensors_model
except ImportError:
    load_safetensors_model = None
    save_safetensors_model = None

from .utils import align_attention_mask, group_consecutive_numeric_tokens


class TokenizerProtocol(Protocol):
    """Protocol for tokenizer with offset_mapping support."""

    def __call__(  # noqa: PLR0913, D102
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, Any]: ...


class NumericTokenClassifier(nn.Module):
    """Binary token classifier for numeric token detection.

    This class predicts whether each token in a sequence is numeric (1) or not (0).
    It takes token embeddings as input and outputs logits/probabilities for each token.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        """Initialize numeric token classifier.

        Args:
            hidden_dim: Input embedding dimension
            num_classes: Number of classes (default: 2 for binary classification)
            dropout: Dropout rate
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout

        # Classification head: (B, L, D) -> (B, L, num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        # Initialize weights
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        token_embeddings: Tensor | Mapping[str, Tensor],
    ) -> dict[str, Tensor] | Mapping[str, Tensor]:
        """Predict numeric tokens from token embeddings.

        Args:
            token_embeddings: Token embeddings (B, L, D) or features dict

        Returns:
            Dictionary with:
            - "logits": Classification logits (B, L, 2)
            - "probs": Classification probabilities (B, L, 2)
            - "predicted": Predicted class indices (B, L)
        """
        if isinstance(token_embeddings, Mapping):
            # SentenceTransformers may attempt to run this module as part of its sequential stack.
            # In that context we simply passthrough the features dict unchanged.
            return dict(token_embeddings)

        # Handle single sample case
        tensor_dim_2d = 2
        if token_embeddings.dim() == tensor_dim_2d:
            token_embeddings = token_embeddings.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        # Classify: (B, L, D) -> (B, L, 2)
        logits = self.classifier(token_embeddings)  # (B, L, 2)
        probs = F.softmax(logits, dim=-1)  # (B, L, 2)
        predicted = torch.argmax(logits, dim=-1)  # (B, L)

        if squeeze_output:
            logits = logits.squeeze(0)
            probs = probs.squeeze(0)
            predicted = predicted.squeeze(0)

        return {
            "logits": logits,
            "probs": probs,
            "predicted": predicted,
        }

    def predict_numeric_mask(
        self,
        token_embeddings: Tensor,
        attention_mask: Tensor | None = None,
        threshold: float = 0.5,
    ) -> Tensor:
        """Predict numeric token mask from embeddings.

        Args:
            token_embeddings: Token embeddings (B, L, D)
            attention_mask: Optional attention mask (B, L)
            threshold: Probability threshold for numeric class (default: 0.5)

        Returns:
            Boolean mask tensor (B, L) where True indicates numeric tokens
        """
        output = self.forward(token_embeddings)
        probs = output["probs"]  # (B, L, 2)

        # Get probability of numeric class (class 1)
        numeric_probs = probs[:, :, 1]  # (B, L)

        # Apply threshold
        numeric_mask = numeric_probs >= threshold  # (B, L)

        # Apply attention mask if provided
        if attention_mask is not None:
            attention_mask = align_attention_mask(attention_mask, numeric_mask)
            numeric_mask = numeric_mask & attention_mask.bool()

        return numeric_mask

    def extract_numeric_embeddings(
        self,
        token_embeddings: Tensor,
        numeric_mask: Tensor,
        attention_mask: Tensor | None = None,
    ) -> list[Tensor]:
        """Extract embeddings for numeric tokens only.

        Args:
            token_embeddings: Token embeddings (B, L, D)
            numeric_mask: Boolean mask for numeric tokens (B, L)
            attention_mask: Optional attention mask (B, L)

        Returns:
            List of numeric token embeddings per sample, each of shape (K, D)
            where K is the number of numeric tokens in that sample
        """
        batch_size = token_embeddings.size(0)
        numeric_embeddings: list[Tensor] = []

        # Combine masks if attention_mask is provided
        if attention_mask is not None:
            attention_mask = align_attention_mask(attention_mask, numeric_mask)
            effective_mask = numeric_mask & attention_mask.bool()
        else:
            effective_mask = numeric_mask

        for batch_idx in range(batch_size):
            sample_mask = effective_mask[batch_idx]
            sample_embeddings = token_embeddings[batch_idx]  # (L, D)
            numeric_tokens = sample_embeddings[sample_mask]  # (K, D)
            numeric_embeddings.append(numeric_tokens)

        return numeric_embeddings

    def extract_numeric_groups(  # noqa: C901, PLR0913
        self,
        token_embeddings: Tensor,
        numeric_mask: Tensor,
        texts: list[str],
        tokenizer: TokenizerProtocol,
        attention_mask: Tensor | None = None,
        pooling: str = "mean",
    ) -> list[list[Tensor]]:
        """Extract numeric token embeddings grouped by consecutive tokens.

        Args:
            token_embeddings: Token embeddings (B, L, D)
            numeric_mask: Boolean mask for numeric tokens (B, L)
            texts: Original text strings for offset_mapping (B,)
            tokenizer: Tokenizer instance with offset_mapping support
            attention_mask: Optional attention mask (B, L)
            pooling: Pooling strategy for groups ("mean", "max", "first")

        Returns:
            List of lists of group embeddings per sample, each group of shape (D,)
            Example: [[group1_emb, group2_emb], [group1_emb], ...]
        """
        batch_size = token_embeddings.size(0)
        all_groups: list[list[Tensor]] = []

        # Combine masks if attention_mask is provided
        if attention_mask is not None:
            attention_mask = align_attention_mask(attention_mask, numeric_mask)
            effective_mask = numeric_mask & attention_mask.bool()
        else:
            effective_mask = numeric_mask

        for batch_idx in range(batch_size):
            text = texts[batch_idx] if batch_idx < len(texts) else ""
            if not text:
                all_groups.append([])
                continue

            # Get offset_mapping for this sample
            try:
                encoding = tokenizer(
                    text,
                    return_offsets_mapping=True,
                    add_special_tokens=True,
                    padding=False,
                    truncation=True,
                    max_length=effective_mask.size(1),
                )
                offsets: list[tuple[int, int]] = encoding.get("offset_mapping", [])
            except Exception:  # noqa: BLE001
                all_groups.append([])
                continue

            if not offsets:
                all_groups.append([])
                continue

            # Group consecutive numeric tokens
            groups = group_consecutive_numeric_tokens(effective_mask, offsets, batch_idx)

            # Extract and pool embeddings for each group
            sample_embeddings = token_embeddings[batch_idx]  # (L, D)
            group_embeddings: list[Tensor] = []

            for start_idx, end_idx in groups:
                # Extract tokens in this group
                group_tokens = sample_embeddings[start_idx:end_idx]  # (K, D)

                if group_tokens.size(0) == 0:
                    continue

                # Pool group embeddings
                if pooling == "mean":
                    pooled = group_tokens.mean(dim=0)  # (D,)
                elif pooling == "max":
                    pooled = group_tokens.max(dim=0)[0]  # (D,)
                elif pooling == "first":
                    pooled = group_tokens[0]  # (D,)
                else:
                    pooled = group_tokens.mean(dim=0)  # Default to mean

                group_embeddings.append(pooled)

            all_groups.append(group_embeddings)

        return all_groups

    def count_numeric_tokens(self, numeric_mask: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Count the number of numeric tokens per sample.

        Args:
            numeric_mask: Boolean mask for numeric tokens (B, L)
            attention_mask: Optional attention mask (B, L)

        Returns:
            Count tensor (B,) with number of numeric tokens per sample
        """
        if attention_mask is not None:
            attention_mask = align_attention_mask(attention_mask, numeric_mask)
            effective_mask = numeric_mask & attention_mask.bool()
        else:
            effective_mask = numeric_mask
        return effective_mask.sum(dim=1)  # (B,)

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
    def load(cls, input_path: str) -> NumericTokenClassifier:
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
