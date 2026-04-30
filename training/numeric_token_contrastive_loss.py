"""Numeric token contrastive learning loss function.

Similar design to Sentence Transformers' MultipleNegativesRankingLoss,
applying in-batch negative sampling to numeric token embeddings,
and using dataset numeric condition information (condition_type) to determine
positive/negative examples.

Multiple positives support:
- Builds similarity matrix using all documents in batch (2B) as candidates
- Treats all documents that match conditions as positives for each query
- Computes InfoNCE loss maximizing average log probability of positives
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

if TYPE_CHECKING:
    from models.numcolbert import NumColBERT

logger = logging.getLogger(__name__)

# Constants
EPSILON_ZERO_VECTOR = 1e-6  # Threshold for zero vector detection
EPSILON_NUMERIC_COMPARE = 1e-9  # Prevent division by zero in numeric comparison
CONDITION_EQUAL = 0
CONDITION_LESS_THAN = 1
CONDITION_GREATER_THAN = 2
CONDITION_BETWEEN = 3


class NumColBERTProtocol(Protocol):
    """Protocol defining required interface for NumColBERT."""

    enable_numeric_grouping: bool
    numeric_pooling_strategy: str
    projection_dim: int
    numeric_classifier: Any  # NumericTokenClassifier

    def forward(self, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Forward pass."""
        ...

    def _group_consecutive_numeric_tokens(self, numeric_mask: torch.Tensor) -> list[list[tuple[int, list[int]]]]:
        """Group consecutive numeric tokens."""
        ...


class NumericTokenContrastiveLoss(nn.Module):
    """Contrastive learning loss for numeric token embeddings.

    Computes InfoNCE loss between query numeric tokens and document numeric tokens,
    considering dataset numeric condition information (condition_type: equal/less_than/greater_than/between).

    Attributes:
        model: NumColBERT model
        temperature: Temperature parameter (scaling factor)
        mini_batch_size: Mini-batch size (memory efficiency)
        contrastive_mode: Contrastive learning mode ("joint", "separate", "numeric_only", "unit_only")
        numeric_tolerance: Relative tolerance for equal condition
        separate_mode_weight_ratio: Balance between numeric and unit losses in separate mode (0.0-1.0)
    """

    def __init__(  # noqa: PLR0913
        self,
        model: NumColBERT | NumColBERTProtocol,
        *,
        temperature: float = 0.05,
        mini_batch_size: int = 32,
        contrastive_mode: str = "joint",
        numeric_tolerance: float = 0.1,
        separate_mode_weight_ratio: float = 0.5,
    ) -> None:
        """Initialize the loss function.

        Args:
            model: NumColBERT model
            temperature: Temperature parameter (default: 0.05)
            mini_batch_size: Mini-batch size (default: 32)
            contrastive_mode: Contrastive learning mode
                - "joint": numeric condition match AND unit match -> positive
                - "separate": compute numeric condition match and unit match as separate losses
                - "numeric_only": consider only numeric condition match
                - "unit_only": consider only unit match
            numeric_tolerance: Relative tolerance for equal/between conditions (default: 0.1 = 10%)
            separate_mode_weight_ratio: Weight for numeric loss in separate mode (0.0-1.0, default: 0.5)
                Numeric loss weight = ratio, unit loss weight = 1 - ratio
        """
        super().__init__()
        self.model = model
        self.temperature = temperature
        self.mini_batch_size = mini_batch_size
        self.contrastive_mode = contrastive_mode
        self.numeric_tolerance = numeric_tolerance
        self.separate_mode_weight_ratio = separate_mode_weight_ratio

        # Mode validation
        valid_modes = {"joint", "separate", "numeric_only", "unit_only"}
        if contrastive_mode not in valid_modes:
            raise ValueError(f"Invalid contrastive_mode: {contrastive_mode}. Choose from {valid_modes}")

    def _get_model_attr(self, attr_name: str, default: Any = None) -> Any:  # noqa: ANN401
        """Helper to get model attributes with DDP wrapper support.

        Safely accesses attributes even when the model is wrapped with
        torch.nn.parallel.DistributedDataParallel.

        Args:
            attr_name: Name of the attribute to get
            default: Default value if attribute does not exist

        Returns:
            The model's attribute value, or default if not found
        """
        if hasattr(self.model, attr_name):
            return getattr(self.model, attr_name)
        if hasattr(self.model, "module") and hasattr(self.model.module, attr_name):  # type: ignore[attr-defined]
            return getattr(self.model.module, attr_name)  # type: ignore[attr-defined]
        return default

    def forward(
        self,
        sentence_features: list[dict[str, Tensor]],
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Compute contrastive learning loss (MaxSim scoring).

        Args:
            sentence_features: [query_features, positive_features, negative_features]
            labels: Label dictionary
                - numeric_labels: Numeric token mask for each role (B, L)
                - mantissa, exponent, unit_id, condition_id: Numeric info for each role

        Returns:
            Contrastive learning loss (returns 0 if numeric token count is 0)
        """
        # Token-level scoring mode (MaxSim fixed)
        return self._compute_token_mode_loss(sentence_features, labels)

    def forward_from_cached_embeddings(
        self,
        cached_embeddings: dict[str, dict[str, Tensor]],
        sentence_features: list[dict[str, Tensor]],
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Compute loss using cached embeddings (MaxSim scoring).

        Reuses embeddings computed by CachedContrastive to avoid duplicate
        forward computation and significantly reduce memory usage.
        Embeddings preserve gradients, allowing gradient flow from
        NumericTokenContrastiveLoss to BERT.

        Args:
            cached_embeddings: Embeddings and hidden states from CachedContrastive
                {
                    "query": {
                        "token_embeddings": Tensor (B, L, D),
                        "hidden_token_embeddings": Tensor,
                        "hidden_cls": Tensor
                    },
                    "positive": {...},
                    "negative": {...}
                }
            sentence_features: [query_features, positive_features, negative_features]
            labels: Label dictionary

        Returns:
            Contrastive learning loss (returns 0 if numeric token count is 0)
        """
        device = sentence_features[0]["input_ids"].device

        # Extract required information from cached embeddings
        query_tokens = cached_embeddings["query"]["token_embeddings"]  # (B, L, D)
        positive_tokens = cached_embeddings["positive"]["token_embeddings"]  # (B, L, D)
        negative_tokens = cached_embeddings["negative"]["token_embeddings"]  # (B, L, D)

        # Get numeric masks
        numeric_labels = labels["numeric_labels"]
        query_numeric_mask = numeric_labels["query"]  # (B, L)

        # Token-level mode (MaxSim fixed)
        # Query is aggregated, documents are token-level
        query_embeddings = self._pool_numeric_tokens(query_tokens, query_numeric_mask)

        # Concatenate document token embeddings (unify sequence length)
        max_length = max(positive_tokens.size(1), negative_tokens.size(1))

        # Padding function
        def pad_embeddings(embeddings: Tensor, target_length: int) -> Tensor:
            """Pad embeddings to target length (right-side zero padding)."""
            if embeddings.size(1) >= target_length:
                return embeddings[:, :target_length, :]
            padding = (0, 0, 0, target_length - embeddings.size(1))
            return torch.nn.functional.pad(embeddings, padding, value=0.0)

        # Pad embeddings
        positive_tokens_padded = pad_embeddings(positive_tokens, max_length)
        negative_tokens_padded = pad_embeddings(negative_tokens, max_length)
        doc_token_embeddings = torch.cat([positive_tokens_padded, negative_tokens_padded], dim=0)  # (2B, L, D)

        # Pad attention_mask as well
        positive_attention = sentence_features[1]["attention_mask"]
        negative_attention = sentence_features[2]["attention_mask"]

        def pad_attention_mask(mask: Tensor, target_length: int) -> Tensor:
            """Pad attention_mask to target length (right-side zero padding)."""
            if mask.size(1) >= target_length:
                return mask[:, :target_length]
            padding = (0, target_length - mask.size(1))
            return torch.nn.functional.pad(mask, padding, value=0)

        positive_attention_padded = pad_attention_mask(positive_attention, max_length)
        negative_attention_padded = pad_attention_mask(negative_attention, max_length)
        doc_attention_mask = torch.cat([positive_attention_padded, negative_attention_padded], dim=0)  # (2B, L)

        # Exclude queries with 0 numeric tokens
        valid_indices = query_embeddings.norm(dim=1) > EPSILON_ZERO_VECTOR
        # Exclude samples without numeric values
        has_numeric = labels.get("has_numeric", {}).get("query") if isinstance(labels, dict) else None
        if has_numeric is not None:
            valid_indices = valid_indices & has_numeric.to(valid_indices.device)

        if not valid_indices.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        query_embeddings = query_embeddings[valid_indices]
        filtered_labels = self._filter_labels(labels, torch.where(valid_indices)[0])

        return self._compute_token_level_loss(
            query_embeddings,
            doc_token_embeddings,
            doc_attention_mask,
            filtered_labels,
        )

    def _pool_numeric_tokens(self, token_embeddings: Tensor, numeric_mask: Tensor) -> Tensor:
        """Extract and pool only numeric tokens (average).

        Args:
            token_embeddings: Token embeddings (B, L, D)
            numeric_mask: Numeric token mask (B, L), 1=numeric, 0=non-numeric

        Returns:
            Pooled embeddings (B, D)
        """
        # Extract only numeric tokens
        numeric_embeddings = token_embeddings * numeric_mask.unsqueeze(-1)  # (B, L, D)

        # Average pooling
        numeric_count = numeric_mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
        return numeric_embeddings.sum(dim=1) / numeric_count  # (B, D)

    def _compute_token_mode_loss(
        self,
        sentence_features: list[dict[str, Tensor]],
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Token-level scoring mode: contrastive learning between query aggregated embeddings and document token embeddings (MaxSim fixed).

        MEMORY OPTIMIZATION: Gets embeddings and hidden_states for all roles in a single forward,
        caching and reusing to avoid multiple forward calls.

        Args:
            sentence_features: [query_features, positive_features, negative_features]
            labels: Label dictionary

        Returns:
            Contrastive learning loss
        """
        # MEMORY OPTIMIZATION: Process all roles in single forward and cache
        cached_outputs = self._extract_all_embeddings_once(
            sentence_features[0],
            sentence_features[1],
            sentence_features[2],
            labels["numeric_labels"],
        )

        # Query embeddings (aggregated version)
        query_pooled = cached_outputs["query_pooled"]
        assert isinstance(query_pooled, Tensor), "query_pooled must be a Tensor"
        query_embeddings = query_pooled

        # Document token-level embeddings (positive + negative)
        positive_tokens = cached_outputs["positive_tokens"]
        negative_tokens = cached_outputs["negative_tokens"]
        assert isinstance(positive_tokens, Tensor), "positive_tokens must be a Tensor"
        assert isinstance(negative_tokens, Tensor), "negative_tokens must be a Tensor"
        doc_token_embeddings = torch.cat([positive_tokens, negative_tokens], dim=0)  # (2B, L, D)

        positive_attention = cached_outputs["positive_attention"]
        negative_attention = cached_outputs["negative_attention"]
        assert isinstance(positive_attention, Tensor), "positive_attention must be a Tensor"
        assert isinstance(negative_attention, Tensor), "negative_attention must be a Tensor"
        doc_attention_mask = torch.cat([positive_attention, negative_attention], dim=0)  # (2B, L)

        # Exclude queries with 0 numeric tokens (documents are token-level so keep all)
        valid_indices = query_embeddings.norm(dim=1) > EPSILON_ZERO_VECTOR
        has_numeric = labels.get("has_numeric", {}).get("query") if isinstance(labels, dict) else None
        if has_numeric is not None:
            valid_indices = valid_indices & has_numeric.to(valid_indices.device)

        if not valid_indices.any():
            return torch.tensor(0.0, device=sentence_features[0]["input_ids"].device, requires_grad=True)

        # Filter
        query_embeddings = query_embeddings[valid_indices]
        filtered_labels = self._filter_labels(labels, torch.where(valid_indices)[0])

        # Compute token-level loss (MaxSim fixed)
        return self._compute_token_level_loss(
            query_embeddings,
            doc_token_embeddings,
            doc_attention_mask,
            filtered_labels,
        )

    def _extract_all_embeddings_once(
        self,
        query_features: dict[str, Tensor],
        positive_features: dict[str, Tensor],
        negative_features: dict[str, Tensor],
        numeric_labels: dict[str, Tensor],
    ) -> dict[str, Tensor | None]:
        """Get embeddings and hidden_states for all roles in a single forward (memory efficiency).

        This method consolidates multiple forward calls (3B + 2B + 2B = 7B equivalent) from
        _extract_numeric_embeddings_batched, _extract_document_token_embeddings_batched,
        and _get_numeric_token_prediction_probs into a single 3B forward.

        Args:
            query_features: Query features
            positive_features: Positive features
            negative_features: Negative features
            numeric_labels: Numeric label dict {"query": Tensor, "positive": Tensor, "negative": Tensor}

        Returns:
            Cached output dictionary:
            {
                "query_pooled": Tensor,  # Pooled query embeddings (B, D)
                "positive_tokens": Tensor,  # Positive token embeddings (B, L, D)
                "negative_tokens": Tensor,  # Negative token embeddings (B, L, D)
                "positive_attention": Tensor,  # Positive attention_mask (B, L)
                "negative_attention": Tensor,  # Negative attention_mask (B, L)
                "positive_hidden": Tensor | None,  # Positive hidden_states (B, L, D), may be None
                "negative_hidden": Tensor | None,  # Negative hidden_states (B, L, D), may be None
            }
        """
        batch_size = query_features["input_ids"].size(0)
        query_numeric_labels = numeric_labels["query"]
        positive_numeric_labels = numeric_labels["positive"]
        negative_numeric_labels = numeric_labels["negative"]

        # Pad all inputs to same length
        max_length = max(
            query_features["input_ids"].size(1),
            positive_features["input_ids"].size(1),
            negative_features["input_ids"].size(1),
        )

        def pad_tensor(tensor: Tensor, target_length: int, pad_value: int = 0) -> Tensor:
            """Pad tensor to target length."""
            if tensor.size(1) >= target_length:
                return tensor
            padding = (0, target_length - tensor.size(1))
            return torch.nn.functional.pad(tensor, padding, value=pad_value)

        # Pad and concatenate all features
        combined_input_ids = torch.cat(
            [
                pad_tensor(query_features["input_ids"], max_length),
                pad_tensor(positive_features["input_ids"], max_length),
                pad_tensor(negative_features["input_ids"], max_length),
            ],
            dim=0,
        )
        combined_attention_mask = torch.cat(
            [
                pad_tensor(query_features["attention_mask"], max_length),
                pad_tensor(positive_features["attention_mask"], max_length),
                pad_tensor(negative_features["attention_mask"], max_length),
            ],
            dim=0,
        )
        combined_numeric_labels = torch.cat(
            [
                pad_tensor(query_numeric_labels, max_length),
                pad_tensor(positive_numeric_labels, max_length),
                pad_tensor(negative_numeric_labels, max_length),
            ],
            dim=0,
        )

        # Set is_query flag: True for query, False for documents (positive + negative)
        device = combined_input_ids.device
        is_query_flags = torch.cat(
            [
                torch.ones(batch_size, dtype=torch.bool, device=device),  # query
                torch.zeros(2 * batch_size, dtype=torch.bool, device=device),  # positive + negative
            ],
            dim=0,
        )

        combined_features = {
            "input_ids": combined_input_ids,
            "attention_mask": combined_attention_mask,
            "is_query": is_query_flags,
        }

        # Single forward pass for all (3B samples)
        model = self._get_model_attr("module", self.model)
        outputs = model.forward({**combined_features, "numeric_labels": combined_numeric_labels})
        combined_embeddings = outputs["token_embeddings"]  # (3B, L, D)
        combined_hidden = outputs.get("hidden_token_embeddings")  # (3B, L, D)

        # Split back into query, positive, negative
        query_embeddings_raw = combined_embeddings[:batch_size]
        positive_embeddings_raw = combined_embeddings[batch_size : 2 * batch_size]
        negative_embeddings_raw = combined_embeddings[2 * batch_size :]

        query_mask = combined_numeric_labels[:batch_size]
        positive_attention = combined_attention_mask[batch_size : 2 * batch_size]
        negative_attention = combined_attention_mask[2 * batch_size :]

        # Pool query embeddings
        query_pooled = self._pool_numeric_embeddings_batch(query_embeddings_raw, query_mask)

        # Split hidden states if available
        positive_hidden: Tensor | None = None
        negative_hidden: Tensor | None = None
        if combined_hidden is not None:
            positive_hidden = combined_hidden[batch_size : 2 * batch_size]
            negative_hidden = combined_hidden[2 * batch_size :]

        return {
            "query_pooled": query_pooled,
            "positive_tokens": positive_embeddings_raw,
            "negative_tokens": negative_embeddings_raw,
            "positive_attention": positive_attention,
            "negative_attention": negative_attention,
            "positive_hidden": positive_hidden,
            "negative_hidden": negative_hidden,
        }

    def _extract_numeric_embeddings(self, features: dict[str, Tensor], numeric_labels: Tensor) -> Tensor:
        """Extract numeric token embeddings and aggregate to one embedding per sample.

        Processes according to model's grouping settings:
        - enable_numeric_grouping=True: Pool per group, then average all groups in sample
        - enable_numeric_grouping=False: Average all numeric tokens

        Args:
            features: Feature dictionary (input_ids, attention_mask, etc.)
            numeric_labels: Numeric token mask (B, L)

        Returns:
            Numeric token embeddings per sample (B, D)
        """
        device = features["input_ids"].device
        batch_size = features["input_ids"].size(0)

        # Get embeddings from model's forward pass
        # Keep gradient flow for numeric contrastive learning
        model = self._get_model_attr("module", self.model)
        outputs = model.forward({**features, "numeric_labels": numeric_labels})
        embeddings = outputs["token_embeddings"]  # (B, L, D)

        # Get numeric mask (True=numeric token)
        numeric_mask = numeric_labels == 1  # (B, L)

        # If grouping is enabled
        if self._get_model_attr("enable_numeric_grouping", False):  # noqa: FBT003
            group_fn = self._get_model_attr("_group_consecutive_numeric_tokens")
            numeric_groups = group_fn(numeric_mask)
            pooled_embeddings = []

            for batch_idx in range(batch_size):
                groups = numeric_groups[batch_idx]
                if not groups:
                    # Zero vector if no numeric tokens
                    emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                    pooled_embeddings.append(torch.zeros((emb_size,), device=device))
                    continue

                # Pool each group
                group_embeddings = []
                for group in groups:
                    if not group:
                        continue
                    group_indices = torch.tensor(group, device=device, dtype=torch.long)
                    group_emb = embeddings[batch_idx, group_indices, :]  # (K, D)

                    # Follow pooling strategy
                    pooling_strategy = self._get_model_attr("numeric_pooling_strategy", "mean")
                    pooled = group_emb.mean(dim=0) if pooling_strategy == "mean" else group_emb[0]
                    group_embeddings.append(pooled)

                # Average all groups to generate sample embedding
                if group_embeddings:
                    sample_embedding = torch.stack(group_embeddings).mean(dim=0)
                else:
                    emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                    sample_embedding = torch.zeros(
                        (emb_size,),
                        device=device,
                    )

                pooled_embeddings.append(sample_embedding)

            return torch.stack(pooled_embeddings)  # (B, D)

        # If grouping is disabled: average all numeric tokens
        pooled_embeddings = []
        for batch_idx in range(batch_size):
            mask = numeric_mask[batch_idx]  # (L,)
            if mask.sum() == 0:
                # No numeric tokens
                emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                pooled_embeddings.append(torch.zeros((emb_size,), device=device))
            else:
                numeric_tokens = embeddings[batch_idx, mask, :]  # (N, D)
                pooled_embeddings.append(numeric_tokens.mean(dim=0))

        return torch.stack(pooled_embeddings)  # (B, D)

    def _extract_numeric_embeddings_batched(  # noqa: PLR0913
        self,
        query_features: dict[str, Tensor],
        positive_features: dict[str, Tensor],
        negative_features: dict[str, Tensor],
        query_numeric_labels: Tensor,
        positive_numeric_labels: Tensor,
        negative_numeric_labels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Extract numeric token embeddings in batch (consolidate 3 forward passes into 1).

        Args:
            query_features: Query features
            positive_features: Positive features
            negative_features: Negative features
            query_numeric_labels: Query numeric mask (B, L)
            positive_numeric_labels: Positive numeric mask (B, L)
            negative_numeric_labels: Negative numeric mask (B, L)

        Returns:
            (query_embeddings, positive_embeddings, negative_embeddings)
        """
        batch_size = query_numeric_labels.size(0)

        # Pad all tensors to max length for concatenation
        max_length = max(
            query_features["input_ids"].size(1),
            positive_features["input_ids"].size(1),
            negative_features["input_ids"].size(1),
        )

        def pad_tensor(tensor: Tensor, target_length: int, pad_value: int = 0) -> Tensor:
            """Pad tensor to target length."""
            if tensor.size(1) >= target_length:
                return tensor
            padding = (0, target_length - tensor.size(1))
            return torch.nn.functional.pad(tensor, padding, value=pad_value)

        # Pad input_ids (pad with 0)
        query_input_ids = pad_tensor(query_features["input_ids"], max_length, pad_value=0)
        positive_input_ids = pad_tensor(positive_features["input_ids"], max_length, pad_value=0)
        negative_input_ids = pad_tensor(negative_features["input_ids"], max_length, pad_value=0)

        # Pad attention_mask (pad with 0)
        query_attention_mask = pad_tensor(query_features["attention_mask"], max_length, pad_value=0)
        positive_attention_mask = pad_tensor(positive_features["attention_mask"], max_length, pad_value=0)
        negative_attention_mask = pad_tensor(negative_features["attention_mask"], max_length, pad_value=0)

        # Pad numeric_labels (pad with 0)
        query_numeric_labels_padded = pad_tensor(query_numeric_labels, max_length, pad_value=0)
        positive_numeric_labels_padded = pad_tensor(positive_numeric_labels, max_length, pad_value=0)
        negative_numeric_labels_padded = pad_tensor(negative_numeric_labels, max_length, pad_value=0)

        # Concatenate all features for single forward pass
        combined_input_ids = torch.cat([query_input_ids, positive_input_ids, negative_input_ids], dim=0)
        combined_attention_mask = torch.cat([query_attention_mask, positive_attention_mask, negative_attention_mask], dim=0)
        combined_numeric_labels = torch.cat(
            [query_numeric_labels_padded, positive_numeric_labels_padded, negative_numeric_labels_padded], dim=0
        )

        # Set is_query flag: True for query, False for documents (positive + negative)
        device = combined_input_ids.device
        is_query_flags = torch.cat(
            [
                torch.ones(batch_size, dtype=torch.bool, device=device),  # query
                torch.zeros(2 * batch_size, dtype=torch.bool, device=device),  # positive + negative
            ],
            dim=0,
        )

        combined_features = {
            "input_ids": combined_input_ids,
            "attention_mask": combined_attention_mask,
            "is_query": is_query_flags,
        }

        # Single forward pass for all (3B samples)
        # When grouping is enabled, forward() applies zeroing so group[0] has the transformed embedding
        # Keep gradient flow for numeric contrastive learning
        model = self._get_model_attr("module", self.model)
        outputs = model.forward({**combined_features, "numeric_labels": combined_numeric_labels})
        # Extract embeddings (with zeroing applied if grouping enabled)
        combined_embeddings = outputs["token_embeddings"]  # (3B, L, D)

        # Split back into query, positive, negative
        query_embeddings_raw = combined_embeddings[:batch_size]
        positive_embeddings_raw = combined_embeddings[batch_size : 2 * batch_size]
        negative_embeddings_raw = combined_embeddings[2 * batch_size :]

        # Split numeric labels
        query_mask = combined_numeric_labels[:batch_size]
        positive_mask = combined_numeric_labels[batch_size : 2 * batch_size]
        negative_mask = combined_numeric_labels[2 * batch_size :]

        # Apply pooling to each split
        query_embeddings = self._pool_numeric_embeddings_batch(query_embeddings_raw, query_mask)
        positive_embeddings = self._pool_numeric_embeddings_batch(positive_embeddings_raw, positive_mask)
        negative_embeddings = self._pool_numeric_embeddings_batch(negative_embeddings_raw, negative_mask)

        return query_embeddings, positive_embeddings, negative_embeddings

    def _pool_numeric_embeddings_batch(self, embeddings: Tensor, numeric_labels: Tensor) -> Tensor:
        """Pool numeric token embeddings with batch processing.

        Args:
            embeddings: Token embeddings (B, L, D)
            numeric_labels: Numeric token mask (B, L)

        Returns:
            Pooled embeddings (B, D)
        """
        device = embeddings.device
        batch_size = embeddings.size(0)
        numeric_mask = numeric_labels == 1  # (B, L)

        if self._get_model_attr("enable_numeric_grouping", False):  # noqa: FBT003
            # Grouping processing (use existing logic)
            group_fn = self._get_model_attr("_group_consecutive_numeric_tokens")
            numeric_groups = group_fn(numeric_mask)
            pooled_embeddings = []

            for batch_idx in range(batch_size):
                groups = numeric_groups[batch_idx]
                if not groups:
                    emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                    pooled_embeddings.append(torch.zeros((emb_size,), device=device))
                    continue

                group_embeddings = []
                for group in groups:
                    if not group:
                        continue
                    # When grouping is enabled, only group[0] has the transformed embedding
                    # (other members are zeroed), so we always use group[0]
                    group_indices = torch.tensor(group, device=device, dtype=torch.long)
                    pooled = embeddings[batch_idx, group_indices[0], :]
                    group_embeddings.append(pooled)

                if group_embeddings:
                    sample_embedding = torch.stack(group_embeddings).mean(dim=0)
                else:
                    emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                    sample_embedding = torch.zeros((emb_size,), device=device)

                pooled_embeddings.append(sample_embedding)

            return torch.stack(pooled_embeddings)

        # Grouping disabled: average pooling
        pooled_embeddings = []
        for batch_idx in range(batch_size):
            mask = numeric_mask[batch_idx]
            if mask.sum() == 0:
                emb_size: int = int(self._get_model_attr("projection_dim", 128))  # type: ignore[arg-type]
                pooled_embeddings.append(torch.zeros((emb_size,), device=device))
            else:
                numeric_tokens = embeddings[batch_idx, mask, :]
                pooled_embeddings.append(numeric_tokens.mean(dim=0))

        return torch.stack(pooled_embeddings)

    def _extract_document_token_embeddings_batched(
        self,
        positive_features: dict[str, Tensor],
        negative_features: dict[str, Tensor],
        positive_numeric_labels: Tensor,
        negative_numeric_labels: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Get all token embeddings and attention_mask for documents (combine positive/negative).

        Args:
            positive_features: Positive features
            negative_features: Negative features
            positive_numeric_labels: Positive numeric mask (B, L)
            negative_numeric_labels: Negative numeric mask (B, L)

        Returns:
            (doc_token_embeddings, doc_attention_mask)
            - doc_token_embeddings: (2B, L, D) all token embeddings
            - doc_attention_mask: (2B, L) attention mask
        """
        # Pad to max length
        max_length = max(
            positive_features["input_ids"].size(1),
            negative_features["input_ids"].size(1),
        )

        def pad_tensor(tensor: Tensor, target_length: int, pad_value: int = 0) -> Tensor:
            if tensor.size(1) >= target_length:
                return tensor
            padding = (0, target_length - tensor.size(1))
            return torch.nn.functional.pad(tensor, padding, value=pad_value)

        # Pad features
        positive_input_ids = pad_tensor(positive_features["input_ids"], max_length, pad_value=0)
        negative_input_ids = pad_tensor(negative_features["input_ids"], max_length, pad_value=0)
        positive_attention_mask = pad_tensor(positive_features["attention_mask"], max_length, pad_value=0)
        negative_attention_mask = pad_tensor(negative_features["attention_mask"], max_length, pad_value=0)
        positive_numeric_labels_padded = pad_tensor(positive_numeric_labels, max_length, pad_value=0)
        negative_numeric_labels_padded = pad_tensor(negative_numeric_labels, max_length, pad_value=0)

        # Concatenate for single forward pass
        combined_input_ids = torch.cat([positive_input_ids, negative_input_ids], dim=0)
        combined_attention_mask = torch.cat([positive_attention_mask, negative_attention_mask], dim=0)
        combined_numeric_labels = torch.cat([positive_numeric_labels_padded, negative_numeric_labels_padded], dim=0)

        # Set is_query flag: False for all documents (positive + negative)
        batch_size = positive_input_ids.size(0)
        device = combined_input_ids.device
        is_query_flags = torch.zeros(2 * batch_size, dtype=torch.bool, device=device)

        combined_features = {
            "input_ids": combined_input_ids,
            "attention_mask": combined_attention_mask,
            "is_query": is_query_flags,
        }

        # Single forward pass (2B samples)
        # Keep gradient flow for numeric contrastive learning
        model = self._get_model_attr("module", self.model)
        outputs = model.forward({**combined_features, "numeric_labels": combined_numeric_labels})
        doc_token_embeddings = outputs["token_embeddings"]  # (2B, L, D)

        # Ensure attention_mask matches the actual embedding sequence length
        actual_seq_len = doc_token_embeddings.size(1)
        if combined_attention_mask.size(1) < actual_seq_len:
            # Pad attention_mask to match embeddings
            padding = (0, actual_seq_len - combined_attention_mask.size(1))
            combined_attention_mask = torch.nn.functional.pad(combined_attention_mask, padding, value=0)
        elif combined_attention_mask.size(1) > actual_seq_len:
            # Truncate attention_mask if model returned shorter sequence
            combined_attention_mask = combined_attention_mask[:, :actual_seq_len]

        return doc_token_embeddings, combined_attention_mask

    def _get_numeric_token_prediction_probs(
        self,
        positive_features: dict[str, Tensor],
        negative_features: dict[str, Tensor],
    ) -> Tensor:
        """Get numeric token prediction probabilities from NumericTokenClassifier.

        Args:
            positive_features: Positive features
            negative_features: Negative features

        Returns:
            Numeric token prediction probabilities (2B, L) - class 1 (numeric token) probability
        """
        # Pad to max length
        max_length = max(
            positive_features["input_ids"].size(1),
            negative_features["input_ids"].size(1),
        )

        def pad_tensor(tensor: Tensor, target_length: int, pad_value: int = 0) -> Tensor:
            if tensor.size(1) >= target_length:
                return tensor
            padding = (0, target_length - tensor.size(1))
            return torch.nn.functional.pad(tensor, padding, value=pad_value)

        # Pad and concatenate
        positive_input_ids = pad_tensor(positive_features["input_ids"], max_length, pad_value=0)
        negative_input_ids = pad_tensor(negative_features["input_ids"], max_length, pad_value=0)
        positive_attention_mask = pad_tensor(positive_features["attention_mask"], max_length, pad_value=0)
        negative_attention_mask = pad_tensor(negative_features["attention_mask"], max_length, pad_value=0)

        combined_input_ids = torch.cat([positive_input_ids, negative_input_ids], dim=0)
        combined_attention_mask = torch.cat([positive_attention_mask, negative_attention_mask], dim=0)

        # Set is_query flag: False for all documents (positive + negative)
        batch_size = positive_input_ids.size(0)
        device = combined_input_ids.device
        is_query_flags = torch.zeros(2 * batch_size, dtype=torch.bool, device=device)

        combined_features = {
            "input_ids": combined_input_ids,
            "attention_mask": combined_attention_mask,
            "is_query": is_query_flags,
        }

        # Forward pass to get hidden states
        # Keep gradient flow for numeric contrastive learning
        model = self._get_model_attr("module", self.model)
        outputs = model.forward(combined_features)
        hidden_embeddings = outputs["hidden_token_embeddings"]  # (2B, L, D)

        # Get predictions from classifier
        numeric_classifier = self._get_model_attr("numeric_classifier")
        classifier_output = numeric_classifier.forward(hidden_embeddings)
        probs = classifier_output["probs"]  # (2B, L, 2)

        # Extract class 1 (numeric) probabilities
        return probs[:, :, 1]  # (2B, L)

    def _mask_attention(self, scores: Tensor, attention_mask: Tensor, fill_value: float = -1e9) -> Tensor:
        """Mask padding positions using attention_mask.

        Args:
            scores: Score tensor (..., L)
            attention_mask: Attention mask (B, L) or (..., L)
            fill_value: Value to set for padding positions (default: -1e9, used before softmax)

        Returns:
            Masked scores
        """
        # attention_mask: 1=valid, 0=padding
        mask = attention_mask.bool()

        # Ensure mask and scores have matching sequence length at the last dimension
        scores_seq_len = scores.size(-1)
        mask_seq_len = mask.size(-1)

        if mask_seq_len != scores_seq_len:
            if mask_seq_len < scores_seq_len:
                # Pad mask to match scores
                padding_size = scores_seq_len - mask_seq_len
                padding = (0, padding_size) + (0, 0) * (mask.dim() - 2)
                mask = torch.nn.functional.pad(mask, padding, value=False)
            else:
                # Truncate mask to match scores
                mask = mask[..., :scores_seq_len]

        return scores.masked_fill(~mask, fill_value)

    def _get_valid_sample_indices(
        self, query_embeddings: Tensor, positive_embeddings: Tensor, negative_embeddings: Tensor
    ) -> Tensor:
        """Get indices of samples where numeric token count is not 0.

        Args:
            query_embeddings: Query embeddings (B, D)
            positive_embeddings: Positive embeddings (B, D)
            negative_embeddings: Negative embeddings (B, D)

        Returns:
            Indices of valid samples (N,)
        """
        # Detect samples that are not zero vectors
        query_valid = query_embeddings.norm(dim=1) > EPSILON_ZERO_VECTOR
        positive_valid = positive_embeddings.norm(dim=1) > EPSILON_ZERO_VECTOR
        negative_valid = negative_embeddings.norm(dim=1) > EPSILON_ZERO_VECTOR

        # Query is valid and at least one of positive/negative is valid
        valid_mask = query_valid & (positive_valid | negative_valid)

        return torch.where(valid_mask)[0]

    def _filter_labels(self, labels: dict[str, dict[str, Tensor]], valid_indices: Tensor) -> dict[str, dict[str, Tensor]]:
        """Filter to only valid samples.

        Args:
            labels: Original label dictionary
            valid_indices: Indices of valid samples

        Returns:
            Filtered label dictionary
        """
        filtered = {}
        for key in ["mantissa", "exponent", "unit_id", "condition_id"]:
            if key in labels:
                filtered[key] = {role: tensor[valid_indices] for role, tensor in labels[key].items()}
        return filtered

    def _compute_joint_loss(
        self,
        query_embeddings: Tensor,
        positive_embeddings: Tensor,
        negative_embeddings: Tensor,
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Joint mode: numeric condition match AND unit match -> positive (multiple positives support).

        Args:
            query_embeddings: Query embeddings (B, D)
            positive_embeddings: Positive embeddings (B, D)
            negative_embeddings: Negative embeddings (B, D)
            labels: Filtered label dictionary

        Returns:
            InfoNCE loss
        """
        # Document embeddings: (B, 2, D)
        doc_embeddings = torch.stack([positive_embeddings, negative_embeddings], dim=1)

        # Similarity matrix: (B, 2B) - In-Batch Negative
        similarity_matrix = self._compute_similarity_matrix(query_embeddings, doc_embeddings)

        # Relevance matrix: (B, 2B) - includes multiple positives
        relevance_matrix = self._compute_relevance_matrix(labels, mode="joint")

        # Loss with multiple positives support
        return self._compute_infonce_loss_with_multiple_positives(similarity_matrix, relevance_matrix)

    def _compute_separate_loss(
        self,
        query_embeddings: Tensor,
        positive_embeddings: Tensor,
        negative_embeddings: Tensor,
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Separate mode: compute numeric condition match and unit match as separate losses (multiple positives support).

        Args:
            query_embeddings: Query embeddings (B, D)
            positive_embeddings: Positive embeddings (B, D)
            negative_embeddings: Negative embeddings (B, D)
            labels: Filtered label dictionary

        Returns:
            Weighted sum of losses
        """
        # Document embeddings: (B, 2, D)
        doc_embeddings = torch.stack([positive_embeddings, negative_embeddings], dim=1)

        # Similarity matrix: (B, 2B)
        similarity_matrix = self._compute_similarity_matrix(query_embeddings, doc_embeddings)

        # Numeric loss
        numeric_relevance = self._compute_relevance_matrix(labels, mode="numeric")
        numeric_loss = self._compute_infonce_loss_with_multiple_positives(similarity_matrix, numeric_relevance)

        # Unit loss
        unit_relevance = self._compute_relevance_matrix(labels, mode="unit")
        unit_loss = self._compute_infonce_loss_with_multiple_positives(similarity_matrix, unit_relevance)

        # Weighted sum
        return self.separate_mode_weight_ratio * numeric_loss + (1 - self.separate_mode_weight_ratio) * unit_loss

    def _compute_numeric_only_loss(
        self,
        query_embeddings: Tensor,
        positive_embeddings: Tensor,
        negative_embeddings: Tensor,
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Loss considering only numeric condition match (multiple positives support)."""
        doc_embeddings = torch.stack([positive_embeddings, negative_embeddings], dim=1)
        similarity_matrix = self._compute_similarity_matrix(query_embeddings, doc_embeddings)
        numeric_relevance = self._compute_relevance_matrix(labels, mode="numeric")
        return self._compute_infonce_loss_with_multiple_positives(similarity_matrix, numeric_relevance)

    def _compute_unit_only_loss(
        self,
        query_embeddings: Tensor,
        positive_embeddings: Tensor,
        negative_embeddings: Tensor,
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Loss considering only unit match (multiple positives support)."""
        doc_embeddings = torch.stack([positive_embeddings, negative_embeddings], dim=1)
        similarity_matrix = self._compute_similarity_matrix(query_embeddings, doc_embeddings)
        unit_relevance = self._compute_relevance_matrix(labels, mode="unit")
        return self._compute_infonce_loss_with_multiple_positives(similarity_matrix, unit_relevance)

    def _compute_similarity_matrix(self, query_embeddings: Tensor, doc_embeddings: Tensor) -> Tensor:
        """Compute cosine similarity matrix between queries and documents (In-Batch Negative support).

        Args:
            query_embeddings: Query embeddings (B, D)
            doc_embeddings: Document embeddings (B, 2, D) - [positive, negative] per query

        Returns:
            Similarity matrix (B, 2B), with temperature scaling applied
            Computes similarity between each query and all documents in batch (2B)
        """
        # Reshape doc_embeddings from (B, 2, D) to (2B, D)
        all_docs = doc_embeddings.view(-1, doc_embeddings.size(-1))  # (2B, D)

        # L2 normalization
        query_norm = F.normalize(query_embeddings, p=2, dim=1)  # (B, D)
        doc_norm = F.normalize(all_docs, p=2, dim=1)  # (2B, D)

        # Cosine similarity: (B, D) @ (D, 2B) -> (B, 2B)
        similarity = torch.mm(query_norm, doc_norm.t())  # (B, 2B)

        # Temperature scaling
        return similarity / self.temperature

    def _compute_relevance_matrix(
        self,
        labels: dict[str, dict[str, Tensor]],
        mode: str,
    ) -> Tensor:
        """Compute relevance matrix for all documents in batch (multiple positives support).

        Args:
            labels: Label dictionary
            mode: Evaluation mode
                - "joint": numeric condition AND unit match
                - "numeric": numeric condition only
                - "unit": unit match only

        Returns:
            Relevance matrix (B, 2B), 1.0=positive, 0.0=negative
        """
        # Concatenate labels for all documents: [positive_batch, negative_batch]
        all_doc_mantissa = torch.cat([labels["mantissa"]["positive"], labels["mantissa"]["negative"]], dim=0)  # (2B,)

        all_doc_exponent = torch.cat([labels["exponent"]["positive"], labels["exponent"]["negative"]], dim=0)  # (2B,)

        all_doc_unit_id = torch.cat([labels["unit_id"]["positive"], labels["unit_id"]["negative"]], dim=0)  # (2B,)

        # Vectorized relevance matrix computation (B, 2B) - fully on GPU
        if mode == "joint":
            numeric_match = self._check_numeric_condition_batch(
                labels["mantissa"]["query"],
                labels["exponent"]["query"],
                labels["condition_id"]["query"],
                all_doc_mantissa,
                all_doc_exponent,
            )
            unit_match = self._check_unit_match_batch(labels["unit_id"]["query"], all_doc_unit_id)
            relevance_matrix = (numeric_match & unit_match).float()

        elif mode == "numeric":
            numeric_match = self._check_numeric_condition_batch(
                labels["mantissa"]["query"],
                labels["exponent"]["query"],
                labels["condition_id"]["query"],
                all_doc_mantissa,
                all_doc_exponent,
            )
            relevance_matrix = numeric_match.float()

        elif mode == "unit":
            unit_match = self._check_unit_match_batch(labels["unit_id"]["query"], all_doc_unit_id)
            relevance_matrix = unit_match.float()

        else:
            raise ValueError(f"Unknown mode: {mode}")

        return relevance_matrix

    def _compute_infonce_loss_with_multiple_positives(
        self,
        similarity_scores: Tensor,
        relevance_matrix: Tensor,
    ) -> Tensor:
        """InfoNCE loss with multiple positives support.

        Maximizes the average log probability of positives for each query.

        Args:
            similarity_scores: Temperature-scaled similarity matrix (B, 2B)
            relevance_matrix: Relevance matrix (B, 2B), 1.0=positive, 0.0=negative

        Returns:
            InfoNCE loss
        """
        # log-softmax: log(exp(s_i) / sum(exp(s_j)))
        log_probs = F.log_softmax(similarity_scores, dim=1)  # (B, 2B)

        # Positive mask
        positive_mask = relevance_matrix.bool()  # (B, 2B)

        # Count positives for each query
        num_positives = positive_mask.sum(dim=1).float()  # (B,)

        # Exclude samples with no positives (prevent division by zero)
        valid_samples = num_positives > 0

        if not valid_samples.any():
            # Loss is 0 if no samples have positives
            return torch.tensor(0.0, device=similarity_scores.device, requires_grad=True)

        # Extract and sum log probabilities of positives
        positive_log_probs = log_probs * relevance_matrix  # (B, 2B)
        total_positive_log_prob = positive_log_probs.sum(dim=1)  # (B,)

        # Average by number of positives (average log probability per query)
        avg_positive_log_prob = total_positive_log_prob / num_positives.clamp(min=1.0)  # (B,)

        # Compute loss only for valid samples
        return -avg_positive_log_prob[valid_samples].mean()

    def _check_numeric_condition_batch(
        self,
        query_mantissa: Tensor,
        query_exponent: Tensor,
        query_condition_id: Tensor,
        doc_mantissa: Tensor,
        doc_exponent: Tensor,
    ) -> Tensor:
        """Determine numeric condition match (batch version, full GPU implementation).

        Args:
            query_mantissa: Query mantissa (B,)
            query_exponent: Query exponent (B,)
            query_condition_id: Query condition type ID (B,)
            doc_mantissa: Document mantissa (2B,)
            doc_exponent: Document exponent (2B,)

        Returns:
            Condition match mask (B, 2B), True=match, False=no match
        """
        # Reconstruct values: (B, 1) and (1, 2B) -> broadcast to (B, 2B)
        query_value = query_mantissa.unsqueeze(1) * (10.0 ** query_exponent.unsqueeze(1))  # (B, 1)
        doc_value = doc_mantissa.unsqueeze(0) * (10.0 ** doc_exponent.unsqueeze(0))  # (1, 2B)

        # Evaluation masks for each condition type (B, 2B)
        # CONDITION_EQUAL (0) or CONDITION_BETWEEN (3): relative error evaluation
        relative_error = torch.abs(doc_value - query_value) / torch.clamp(
            torch.abs(query_value), min=EPSILON_NUMERIC_COMPARE
        )
        equal_match = relative_error <= self.numeric_tolerance

        # CONDITION_LESS_THAN (1): doc < query
        less_match = doc_value < query_value

        # CONDITION_GREATER_THAN (2): doc > query
        greater_match = doc_value > query_value

        # Select appropriate mask based on condition ID (B, 2B)
        condition_id_expanded = query_condition_id.unsqueeze(1)  # (B, 1)
        is_equal = (condition_id_expanded == CONDITION_EQUAL) | (condition_id_expanded == CONDITION_BETWEEN)
        is_less = condition_id_expanded == CONDITION_LESS_THAN
        is_greater = condition_id_expanded == CONDITION_GREATER_THAN

        # Final mask: evaluation result based on each condition
        return (is_equal & equal_match) | (is_less & less_match) | (is_greater & greater_match)

    def _check_unit_match_batch(self, query_unit_id: Tensor, doc_unit_id: Tensor) -> Tensor:
        """Determine unit match (batch version, full GPU implementation).

        Args:
            query_unit_id: Query unit ID (B,)
            doc_unit_id: Document unit ID (2B,)

        Returns:
            Unit match mask (B, 2B), True=match, False=no match
        """
        # Broadcast: (B, 1) == (1, 2B) -> (B, 2B)
        return query_unit_id.unsqueeze(1) == doc_unit_id.unsqueeze(0)

    def _check_numeric_condition_match(
        self,
        query_mantissa: float,
        query_exponent: float,
        query_condition_id: int,
        doc_mantissa: float,
        doc_exponent: float,
    ) -> bool:
        """Determine numeric condition match (scalar version, kept for backward compatibility).

        Args:
            query_mantissa: Query mantissa
            query_exponent: Query exponent
            query_condition_id: Query condition type ID (0=equal, 1=less_than, 2=greater_than, 3=between)
            doc_mantissa: Document mantissa
            doc_exponent: Document exponent

        Returns:
            True if condition is satisfied
        """
        # Reconstruct values
        query_value = query_mantissa * (10**query_exponent)
        doc_value = doc_mantissa * (10**doc_exponent)

        # Evaluate by condition type
        if query_condition_id == CONDITION_EQUAL:  # equal
            # Evaluate by relative error
            relative_error = abs(doc_value - query_value) / max(abs(query_value), EPSILON_NUMERIC_COMPARE)
            return relative_error <= self.numeric_tolerance
        if query_condition_id == CONDITION_LESS_THAN:  # less_than
            # Strict evaluation (no tolerance)
            return doc_value < query_value
        if query_condition_id == CONDITION_GREATER_THAN:  # greater_than
            # Strict evaluation (no tolerance)
            return doc_value > query_value
        # between (3) - treated same as equal
        relative_error = abs(doc_value - query_value) / max(abs(query_value), EPSILON_NUMERIC_COMPARE)
        return relative_error <= self.numeric_tolerance

    def _check_unit_match(self, query_unit_id: int, doc_unit_id: int) -> bool:
        """Determine unit match (scalar version, kept for backward compatibility).

        Args:
            query_unit_id: Query unit ID
            doc_unit_id: Document unit ID

        Returns:
            True if units match
        """
        return query_unit_id == doc_unit_id

    def _compute_token_level_loss(
        self,
        query_embeddings: Tensor,
        doc_token_embeddings: Tensor,
        doc_attention_mask: Tensor,
        labels: dict[str, dict[str, Tensor]],
    ) -> Tensor:
        """Contrastive learning loss with token-level scoring (MaxSim fixed).

        Args:
            query_embeddings: Query embeddings (B, D)
            doc_token_embeddings: Document token embeddings (2B, L, D)
            doc_attention_mask: Document attention mask (2B, L)
            labels: Filtered label dictionary

        Returns:
            Contrastive learning loss
        """
        # Filter documents to match query filtering before scoring
        # labels are assumed to contain only filtered queries
        if query_embeddings.size(0) != labels["mantissa"]["query"].size(0):
            raise RuntimeError("query_embeddings and labels are misaligned after filtering")

        filtered_size = query_embeddings.size(0)

        # Document tensors are in order [positive, negative] for 2B. Align after query filtering.
        # When queries are reduced, reduce docs at same indices, so simply use first filtered_size.
        # Query order is preserved in previous filtering, so truncate doc side here.
        doc_token_embeddings = doc_token_embeddings[: 2 * filtered_size]
        doc_attention_mask = doc_attention_mask[: 2 * filtered_size]

        # MaxSim scoring (fixed)
        similarity_matrix = self._compute_maxsim_similarity(query_embeddings, doc_token_embeddings, doc_attention_mask)

        # Compute relevance matrix
        if self.contrastive_mode == "joint":
            relevance_matrix = self._compute_relevance_matrix(labels, mode="joint")
        elif self.contrastive_mode == "separate":
            # Separate mode: compute numeric and unit separately
            numeric_relevance = self._compute_relevance_matrix(labels, mode="numeric")
            unit_relevance = self._compute_relevance_matrix(labels, mode="unit")
            numeric_loss = self._compute_infonce_loss_with_multiple_positives(similarity_matrix, numeric_relevance)
            unit_loss = self._compute_infonce_loss_with_multiple_positives(similarity_matrix, unit_relevance)
            return self.separate_mode_weight_ratio * numeric_loss + (1 - self.separate_mode_weight_ratio) * unit_loss
        elif self.contrastive_mode == "numeric_only":
            relevance_matrix = self._compute_relevance_matrix(labels, mode="numeric")
        else:  # unit_only
            relevance_matrix = self._compute_relevance_matrix(labels, mode="unit")

        # InfoNCE loss
        return self._compute_infonce_loss_with_multiple_positives(similarity_matrix, relevance_matrix)

    def _compute_maxsim_similarity(
        self, query_embeddings: Tensor, doc_token_embeddings: Tensor, doc_attention_mask: Tensor
    ) -> Tensor:
        """MaxSim-style scoring: maximum similarity between query and document tokens.

        Args:
            query_embeddings: (B, D)
            doc_token_embeddings: (2B, L, D)
            doc_attention_mask: (2B, L)

        Returns:
            Similarity matrix (B, 2B) - with temperature scaling applied
        """
        # L2 normalization
        query_norm = F.normalize(query_embeddings, p=2, dim=1)  # (B, D)
        doc_norm = F.normalize(doc_token_embeddings, p=2, dim=2)  # (2B, L, D)

        # Compute similarity: (B, D) @ (2B, L, D).T -> (B, 2B, L)
        scores = torch.einsum("bd,ndl->bnd", query_norm, doc_norm.transpose(1, 2))  # (B, 2B, L)

        # Mask padding positions (set to -inf before taking max)
        # doc_attention_mask: (2B, L) -> broadcast to (B, 2B, L) with scores
        # Expand doc_attention_mask: (2B, L) -> (1, 2B, L) -> broadcast to (B, 2B, L)
        mask_expanded = doc_attention_mask.unsqueeze(0)  # (1, 2B, L)
        scores = self._mask_attention(scores, mask_expanded, fill_value=-1e9)  # (B, 2B, L)

        # Max over document token axis
        max_scores, _ = scores.max(dim=2)  # (B, 2B)

        # Temperature scaling
        return max_scores / self.temperature

