"""Data collator for NumColBERT.

Tokenizes triplets (query, positive, negative) and generates
numeric_labels tensors from char_spans.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Callable


def _prefix_keys(batch: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Add prefix to each key in batch.

    Args:
        batch: Original batch dictionary
        prefix: Prefix to add

    Returns:
        New dictionary with prefixed keys
    """
    return {f"{prefix}{key}": value for key, value in batch.items()}


class NumColBERTCollator:
    """Data collator for NumColBERT.

    Tokenizes triplets (query, positive, negative) and generates
    numeric labels (numeric_labels) for each token from char_spans.

    Attributes:
        tokenize_fn: Tokenization function (model's tokenize method)
        tokenizer: Tokenizer (for offset_mapping retrieval)
        valid_label_columns: Label columns recognized by SentenceTransformers trainer
    """

    valid_label_columns: ClassVar[list[str]] = ["label", "score"]

    def __init__(
        self,
        tokenize_fn: Callable,
        tokenizer: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the collator.

        Args:
            tokenize_fn: Tokenization function (accepts is_query and return_offsets_mapping arguments)
            tokenizer: Tokenizer (returns offset_mapping)
        """
        self.tokenize_fn = tokenize_fn
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        """Tokenize batch and generate numeric_labels.

        Args:
            features: List of items from dataset
                Each item contains query, positive, negative, numeric

        Returns:
            Tokenized batch dictionary:
                - sentence_0_input_ids: Query input_ids
                - sentence_0_attention_mask: Query attention_mask
                - sentence_1_input_ids: Positive input_ids
                - sentence_1_attention_mask: Positive attention_mask
                - sentence_2_input_ids: Negative input_ids
                - sentence_2_attention_mask: Negative attention_mask
                - label: Dictionary containing numeric info
                    - numeric_labels: Numeric token mask for each role (query/positive/negative)
                    - unit_id: Unit ID for each role
                    - mantissa: Mantissa for each role
                    - exponent: Exponent for each role
        """
        batch: dict[str, Any] = {}

        # 1. Tokenize queries (is_query=True, get offset_mapping)
        queries = [item["query"] for item in features]
        query_encoding = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        batch.update(_prefix_keys(dict(query_encoding), "sentence_0_"))

        # 2. Tokenize positives
        positives = [item["positive"] for item in features]
        positive_encoding = self.tokenizer(
            positives,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        batch.update(_prefix_keys(dict(positive_encoding), "sentence_1_"))

        # 3. Tokenize negatives
        negatives = [item["negative"] for item in features]
        negative_encoding = self.tokenizer(
            negatives,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        batch.update(_prefix_keys(dict(negative_encoding), "sentence_2_"))

        # 4. Generate numeric_labels from char_spans
        batch["label"] = self._build_labels(
            features=features,
            query_offsets=query_encoding["offset_mapping"],
            positive_offsets=positive_encoding["offset_mapping"],
            negative_offsets=negative_encoding["offset_mapping"],
        )

        # Remove offset_mapping as it's not needed for training
        for prefix in ["sentence_0_", "sentence_1_", "sentence_2_"]:
            batch.pop(f"{prefix}offset_mapping", None)

        return batch

    def _build_labels(
        self,
        features: list[dict[str, Any]],
        query_offsets: Tensor,
        positive_offsets: Tensor,
        negative_offsets: Tensor,
    ) -> dict[str, Any]:
        """Build numeric labels and auxiliary targets.

        Args:
            features: List of dataset items
            query_offsets: Query offset_mapping (B, L, 2)
            positive_offsets: Positive offset_mapping (B, L, 2)
            negative_offsets: Negative offset_mapping (B, L, 2)

        Returns:
            Label dictionary:
                - numeric_labels: Numeric token mask for each role
                - unit_id: Unit ID for each role
                - mantissa: Mantissa for each role
                - exponent: Exponent for each role
        """
        labels: dict[str, Any] = {}

        # Has numeric flag (per sample, per role)
        has_numeric = {
            role: torch.tensor([bool(item.get("has_numeric", {}).get(role, False)) for item in features], dtype=torch.bool)
            for role in ["query", "positive", "negative"]
        }

        # Generate numeric_labels
        labels["numeric_labels"] = {
            "query": self._char_spans_to_token_labels(
                char_spans_list=[item.get("numeric", {}).get("query", {}).get("char_spans", []) for item in features],
                offset_mapping=query_offsets,
            ),
            "positive": self._char_spans_to_token_labels(
                char_spans_list=[item.get("numeric", {}).get("positive", {}).get("char_spans", []) for item in features],
                offset_mapping=positive_offsets,
            ),
            "negative": self._char_spans_to_token_labels(
                char_spans_list=[item.get("numeric", {}).get("negative", {}).get("char_spans", []) for item in features],
                offset_mapping=negative_offsets,
            ),
        }

        # Auxiliary targets (unit_id, mantissa, exponent)
        labels["unit_id"] = {
            "query": torch.tensor(
                [item.get("numeric", {}).get("query", {}).get("unit_id", 0) for item in features], dtype=torch.long
            ),
            "positive": torch.tensor(
                [item.get("numeric", {}).get("positive", {}).get("unit_id", 0) for item in features], dtype=torch.long
            ),
            "negative": torch.tensor(
                [item.get("numeric", {}).get("negative", {}).get("unit_id", 0) for item in features], dtype=torch.long
            ),
        }

        labels["mantissa"] = {
            "query": torch.tensor(
                [item.get("numeric", {}).get("query", {}).get("mantissa", 0.0) for item in features], dtype=torch.float32
            ),
            "positive": torch.tensor(
                [item.get("numeric", {}).get("positive", {}).get("mantissa", 0.0) for item in features], dtype=torch.float32
            ),
            "negative": torch.tensor(
                [item.get("numeric", {}).get("negative", {}).get("mantissa", 0.0) for item in features], dtype=torch.float32
            ),
        }

        labels["exponent"] = {
            "query": torch.tensor(
                [item.get("numeric", {}).get("query", {}).get("exponent", 0.0) for item in features], dtype=torch.float32
            ),
            "positive": torch.tensor(
                [item.get("numeric", {}).get("positive", {}).get("exponent", 0.0) for item in features], dtype=torch.float32
            ),
            "negative": torch.tensor(
                [item.get("numeric", {}).get("negative", {}).get("exponent", 0.0) for item in features], dtype=torch.float32
            ),
        }

        # Condition type labels (valid for query only, positive/negative are zero-filled)
        condition_map = {"equal": 0, "less_than": 1, "greater_than": 2, "between": 3}
        labels["condition_id"] = {
            "query": torch.tensor(
                [
                    condition_map.get(item.get("numeric", {}).get("query", {}).get("condition_type", "equal"), 0)
                    for item in features
                ],
                dtype=torch.long,
            ),
            "positive": torch.zeros(len(features), dtype=torch.long),  # N/A for documents
            "negative": torch.zeros(len(features), dtype=torch.long),  # N/A for documents
        }

        labels["has_numeric"] = has_numeric

        return labels

    def _char_spans_to_token_labels(
        self,
        char_spans_list: list[list[list[int]]],
        offset_mapping: Tensor,
    ) -> Tensor:
        """Convert char_spans to token-level binary labels.

        Args:
            char_spans_list: List of char_spans for each sample [[start, end], ...]
            offset_mapping: Token offset_mapping (B, L, 2)

        Returns:
            Token-level binary labels (B, L)
                1 = numeric token, 0 = non-numeric token, -1 = padding

        Example:
            >>> char_spans = [[[10, 15]], [[20, 25]]]  # 2 samples
            >>> offsets = torch.tensor([
            ...     [[0, 5], [6, 10], [10, 15], [16, 20]],  # sample 1
            ...     [[0, 10], [11, 19], [20, 25], [26, 30]]  # sample 2
            ... ])
            >>> labels = collator._char_spans_to_token_labels(char_spans, offsets)
            >>> labels
            tensor([[0, 0, 1, 0],
                    [0, 0, 1, 0]])
        """
        batch_size, seq_len, _ = offset_mapping.shape
        labels = torch.zeros((batch_size, seq_len), dtype=torch.long)

        for batch_idx, char_spans in enumerate(char_spans_list):
            offsets = offset_mapping[batch_idx]  # (L, 2)

            for token_idx, (token_start, token_end) in enumerate(offsets):
                # Skip padding tokens (offset_mapping = [0, 0])
                if token_start == 0 and token_end == 0 and token_idx > 0:
                    labels[batch_idx, token_idx] = -1  # Padding marker
                    continue

                # Detect tokens that overlap with char_spans
                is_numeric = False
                for char_start, char_end in char_spans:
                    # If token overlaps with char_span
                    if token_start < char_end and token_end > char_start:
                        is_numeric = True
                        break

                if is_numeric:
                    labels[batch_idx, token_idx] = 1

        return labels
