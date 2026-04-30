"""Loss functions for NumColBERT.

Integrates CachedContrastive loss (retrieval loss) + numeric token contrastive loss
+ numeric token detection loss + auxiliary losses (unit/mantissa/exponent).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as torch_functional
from pylate.losses.cached_contrastive import CachedContrastive
from pylate.losses.contrastive import extract_skiplist_mask
from pylate.scores import colbert_scores
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Iterable

    from models.numcolbert import NumColBERT

from .numeric_token_contrastive_loss import NumericTokenContrastiveLoss


class CachedContrastiveWithEmbeddings(CachedContrastive):
    """Extended version of CachedContrastive that caches embeddings and hidden states during forward.

    Caches token_embeddings, hidden_token_embeddings, and hidden_cls obtained from a single
    BERT forward pass, and reuses them for retrieval loss, numeric contrastive loss, and
    auxiliary losses. This reduces BERT forward calls to 3 (one per role) while maintaining
    gradient flow from all losses.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        """Initialize."""
        super().__init__(*args, **kwargs)
        self.cached_embeddings: dict[str, dict[str, Tensor]] | None = None

    def forward(
        self,
        sentence_features: Iterable[dict[str, Tensor]],
        labels: Tensor | None = None,  # noqa: ARG002
    ) -> Tensor:
        """Cache embeddings during forward and compute loss using the cache.

        Computes and caches embeddings for each role once, then uses them to calculate loss.
        This avoids duplicate forward passes in the parent class, requiring only 3 forwards.
        """
        # Convert Iterable to list
        sentence_features_list = list(sentence_features)

        # Compute and cache embeddings for each role once (preserve gradients)
        embeddings_list: list[Tensor] = []
        self.cached_embeddings = {}
        for idx, role in enumerate(["query", "positive", "negative"]):
            if idx < len(sentence_features_list):
                # Set is_query flag for GateHead to be applied correctly
                # Only query (idx=0) has is_query=True, others False
                features = (
                    sentence_features_list[idx].copy()
                    if isinstance(sentence_features_list[idx], dict)
                    else dict(sentence_features_list[idx])
                )
                features["is_query"] = idx == 0  # type: ignore[assignment]

                outputs = self.model(features)
                # Use token_embeddings as-is for CachedContrastive compatibility
                # (trust the model's normalization even if L2 normalized inside)
                embeddings = outputs["token_embeddings"]
                embeddings_list.append(embeddings)

                # Cache all tensors for NumericContrastiveLoss (preserve gradients)
                self.cached_embeddings[role] = {
                    "token_embeddings": embeddings,
                    "hidden_token_embeddings": outputs.get("hidden_token_embeddings"),
                    "hidden_cls": outputs.get("hidden_cls"),
                    "numeric_predictions": outputs.get("numeric_predictions"),
                    "numeric_classifier_output": outputs.get("numeric_classifier_output"),
                }

        # Get skiplist mask (exclude zeroed tokens from score calculation)
        skiplist: list[int] = []
        if hasattr(self.model, "skiplist"):
            skiplist = self.model.skiplist  # type: ignore[assignment]
        elif hasattr(self.model, "module") and hasattr(self.model.module, "skiplist"):
            skiplist = self.model.module.skiplist  # type: ignore[union-attr,assignment]
        masks = extract_skiplist_mask(sentence_features=sentence_features_list, skiplist=skiplist)

        # Get batch size and labels
        batch_size = embeddings_list[0].size(0)
        labels_tensor = torch.arange(0, batch_size, device=embeddings_list[0].device)

        # Score calculation (MaxSim): query vs positive, query vs negative
        # embeddings_list[0]: query (B, Lq, D)
        # embeddings_list[1]: positive (B, Ld, D)
        # embeddings_list[2]: negative (B, Ld, D)
        # masks[0]: query mask, masks[1]: positive mask, masks[2]: negative mask
        scores_list = []
        for group_embeddings, documents_mask in zip(embeddings_list[1:], masks[1:], strict=True):
            score = colbert_scores(
                queries_embeddings=embeddings_list[0],
                documents_embeddings=group_embeddings,
                documents_mask=documents_mask,
            )
            scores_list.append(score)

        scores = torch.cat(scores_list, dim=1)

        # Cross-entropy loss
        loss = torch_functional.cross_entropy(
            input=scores / self.temperature,
            target=labels_tensor,
            reduction="mean" if self.size_average else "sum",
        )
        return loss

    def get_cached_embeddings(self) -> dict[str, dict[str, Tensor]] | None:
        """Get cached embeddings."""
        return self.cached_embeddings

    def clear_cache(self) -> None:
        """Clear the cache."""
        self.cached_embeddings = None


class NumColBERTLoss(nn.Module):
    """Integrated loss function for NumColBERT.

    Components:
        1. CachedContrastive or Contrastive loss (triplet retrieval)
        2. Numeric token contrastive loss (contrastive learning for numeric conditions and units)
        3. Numeric token detection loss (BCE between prediction and ground truth mask)
        4. Auxiliary losses (unit/mantissa/exponent prediction)

    Attributes:
        model: NumColBERT model
        retrieval_loss: CachedContrastive loss module
        numeric_contrastive_loss: Numeric token contrastive loss module (optional)
        enable_numeric_token_contrastive: Whether to enable numeric token contrastive learning
        numeric_contrastive_weight: Weight for numeric token contrastive loss
        numeric_detection_weight: Weight for detection loss
        unit_weight: Weight for unit prediction loss
        mantissa_weight: Weight for mantissa prediction loss
        exponent_weight: Weight for exponent prediction loss
        enable_auxiliary_loss: Whether to enable auxiliary losses
    """

    def __init__(  # noqa: PLR0913
        self,
        model: NumColBERT,
        *,
        temperature: float = 0.02,
        mini_batch_size: int = 32,
        enable_numeric_token_contrastive: bool = False,
        numeric_contrastive_weight: float = 1.0,
        numeric_contrastive_temperature: float = 0.05,
        contrastive_mode: str = "joint",
        numeric_tolerance: float = 0.1,
        numeric_contrastive_mini_batch_size: int = 32,
        separate_mode_weight_ratio: float = 0.5,
        numeric_detection_weight: float = 1.0,
        unit_weight: float = 1.0,
        mantissa_weight: float = 1.0,
        exponent_weight: float = 1.0,
        condition_weight: float = 1.0,
        enable_auxiliary_loss: bool = True,
    ) -> None:
        """Initialize the loss function.

        Args:
            model: NumColBERT model
            temperature: Temperature parameter for retrieval loss
            mini_batch_size: Mini-batch size for CachedContrastive
            enable_numeric_token_contrastive: Whether to enable numeric token contrastive learning
            numeric_contrastive_weight: Weight for numeric token contrastive loss
            numeric_contrastive_temperature: Temperature parameter for numeric token contrastive learning
            contrastive_mode: Contrastive learning mode ("joint", "separate", "numeric_only", "unit_only")
            numeric_tolerance: Relative tolerance for equal/between conditions
            numeric_contrastive_mini_batch_size: Mini-batch size for numeric token contrastive learning
            separate_mode_weight_ratio: Balance between numeric and unit losses in separate mode
            numeric_detection_weight: Weight for numeric detection loss
            unit_weight: Weight for unit prediction loss
            mantissa_weight: Weight for mantissa prediction loss
            exponent_weight: Weight for exponent prediction loss
            condition_weight: Weight for condition type prediction loss
            enable_auxiliary_loss: Whether to enable auxiliary losses
        """
        super().__init__()
        self.model = model
        self.enable_numeric_token_contrastive = enable_numeric_token_contrastive
        self.numeric_contrastive_weight = numeric_contrastive_weight
        self.numeric_detection_weight = numeric_detection_weight
        self.unit_weight = unit_weight
        self.mantissa_weight = mantissa_weight
        self.exponent_weight = exponent_weight
        self.condition_weight = condition_weight
        self.enable_auxiliary_loss = enable_auxiliary_loss

        # Retrieval loss: CachedContrastive (mini-batch splitting, embedding caching)
        self.retrieval_loss = CachedContrastiveWithEmbeddings(
            model=model,
            temperature=temperature,
            mini_batch_size=mini_batch_size,
        )

        # Numeric token contrastive loss (optional)
        self.numeric_contrastive_loss = None
        if enable_numeric_token_contrastive:
            self.numeric_contrastive_loss = NumericTokenContrastiveLoss(
                model=model,
                temperature=numeric_contrastive_temperature,
                mini_batch_size=numeric_contrastive_mini_batch_size,
                contrastive_mode=contrastive_mode,
                numeric_tolerance=numeric_tolerance,
                separate_mode_weight_ratio=separate_mode_weight_ratio,
            )

        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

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
        labels: dict[str, Any] | None = None,
    ) -> Tensor:
        """Compute the loss.

        Args:
            sentence_features: List of tokenized features
                [query_features, positive_features, negative_features]
            labels: Label dictionary (optional)
                - numeric_labels: Numeric token mask for each role
                - unit_id: Unit ID for each role
                - mantissa: Mantissa for each role
                - exponent: Exponent for each role

        Returns:
            Total loss value
        """
        # 1. Retrieval loss (CachedContrastive or Contrastive)
        loss_retrieval = self.retrieval_loss(sentence_features=sentence_features, labels=None)

        # Return retrieval loss only if no labels
        if labels is None or "numeric_labels" not in labels:
            return loss_retrieval

        device = loss_retrieval.device
        batch_size = sentence_features[0]["input_ids"].size(0)
        has_numeric: dict[str, Tensor] = labels.get(
            "has_numeric",
            {role: torch.ones(batch_size, dtype=torch.bool, device=device) for role in ["query", "positive", "negative"]},
        )
        # has_numeric tensors might still be on CPU; move to device
        has_numeric = {role: tensor.to(device) for role, tensor in has_numeric.items()}

        # Get embedding cache from retrieval loss (gradients preserved)
        cached_embeddings = self.retrieval_loss.get_cached_embeddings()

        # 2. Numeric token contrastive loss (optional) - reuse cached embeddings (with gradients)
        loss_numeric_contrastive = torch.tensor(0.0, device=device)
        if self.enable_numeric_token_contrastive and self.numeric_contrastive_loss is not None:
            if cached_embeddings is not None:
                # Use cached embeddings (no new forward, gradients preserved)
                loss_numeric_contrastive = self.numeric_contrastive_loss.forward_from_cached_embeddings(
                    cached_embeddings=cached_embeddings,
                    sentence_features=sentence_features,
                    labels=labels,
                )
            else:
                # Fallback: normal forward
                loss_numeric_contrastive = self.numeric_contrastive_loss(sentence_features=sentence_features, labels=labels)

        # 3. Numeric detection loss (prediction vs ground truth mask)
        loss_detection = torch.tensor(0.0, device=device)
        if cached_embeddings is not None:
            loss_detection = self._compute_detection_loss(
                cached_embeddings=cached_embeddings,
                numeric_labels=labels["numeric_labels"],
                has_numeric=has_numeric,
                device=device,
            )

        # 4. Auxiliary losses (unit/mantissa/exponent)
        loss_auxiliary = torch.tensor(0.0, device=device)
        if (
            self.enable_auxiliary_loss
            and self._get_model_attr("enable_prediction_heads", False)  # noqa: FBT003
            and cached_embeddings is not None
        ):
            loss_auxiliary = self._compute_auxiliary_loss(
                cached_embeddings=cached_embeddings,
                labels=labels,
                has_numeric=has_numeric,
                device=device,
            )

        # Note: Removed torch.cuda.empty_cache() to avoid forced CUDA synchronization

        # Total loss
        return (
            loss_retrieval
            + self.numeric_contrastive_weight * loss_numeric_contrastive
            + self.numeric_detection_weight * loss_detection
            + loss_auxiliary
        )

    def _compute_detection_loss(
        self,
        cached_embeddings: dict[str, dict[str, Tensor]],
        numeric_labels: dict[str, Tensor],
        has_numeric: dict[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        """Compute numeric token detection loss (BCE between prediction and ground truth mask).

        Args:
            cached_embeddings: Cached embeddings and hidden_states
            numeric_labels: numeric_labels tensor for each role
            has_numeric: Flag indicating whether sample contains numeric values
            device: Device

        Returns:
            Detection loss (average over 3 roles)
        """
        detection_loss = torch.tensor(0.0, device=device)
        roles = ["query", "positive", "negative"]

        for role in roles:
            # Ground truth mask
            ground_truth = numeric_labels[role].to(device)  # (B, L)
            role_has_numeric = has_numeric.get(role, torch.ones(ground_truth.size(0), device=device, dtype=torch.bool))

            # Use cached output (use pre-computed values from forward pass for DDP compatibility)
            classifier_output = cached_embeddings[role].get("numeric_classifier_output")

            if classifier_output is not None:
                classifier_output = cast("dict[str, Tensor]", classifier_output)
                predicted_logits = classifier_output["logits"]  # (B, L, 2)
            else:
                # Fallback (existing logic) - may cause errors in DDP
                hidden_states = cached_embeddings[role].get("hidden_token_embeddings")
                if hidden_states is not None:
                    numeric_classifier = self._get_model_attr("numeric_classifier")
                    if numeric_classifier is not None:
                        output = numeric_classifier(hidden_states)
                        predicted_logits = output["logits"]
                    else:
                        continue
                else:
                    continue

            # Extract positive class logits for BCE (B, L, 2) -> (B, L)
            predicted_logits = predicted_logits[..., 1]  # Index 1 = numeric class

            # Exclude padding (ground_truth == -1)
            valid_mask = (ground_truth != -1) & role_has_numeric.unsqueeze(1)
            if valid_mask.any():
                valid_logits = predicted_logits[valid_mask]
                valid_labels = ground_truth[valid_mask].float()

                # BCE loss
                detection_loss = detection_loss + self.bce_loss(valid_logits, valid_labels)

        # Average over 3 roles
        return detection_loss / len(roles)

    def _compute_auxiliary_loss(  # noqa: PLR0915, PLR0912, C901
        self,
        cached_embeddings: dict[str, dict[str, Tensor]],
        labels: dict[str, Any],
        has_numeric: dict[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        """Compute auxiliary losses (unit/mantissa/exponent/condition).

        Makes predictions from numeric token portions for all prediction heads.
        Uses pre-computed predictions from the model's forward pass to prevent
        DDP errors (variable marked ready twice).

        Args:
            cached_embeddings: Cached embeddings and hidden_states
                (includes "numeric_predictions" from forward output)
            labels: Label dictionary
            has_numeric: Flag indicating whether sample contains numeric values
            device: Device

        Returns:
            Sum of auxiliary losses
        """
        auxiliary_loss = torch.tensor(0.0, device=device)
        roles = ["query", "positive", "negative"]

        # Collect prediction values computed in model's forward
        # For each role: expects numeric_predictions: dict[str, Tensor]
        # Use existing logic (fallback) if not present

        # Lists to collect targets and predictions
        all_unit_preds = []
        all_mantissa_preds = []
        all_exponent_preds = []
        all_unit_targets = []
        all_mantissa_targets = []
        all_exponent_targets = []

        # For condition prediction (query only)
        condition_pred = None
        condition_target = None

        # Check if fallback is needed (whether all roles have predictions)
        use_precomputed = True
        for role in roles:
            outputs = cached_embeddings.get(role, {})
            # Due to SentenceTransformer's output format, the dict may be nested
            # Normally cached_embeddings[role] is the model output dict itself
            predictions = outputs.get("numeric_predictions")
            role_has_numeric = has_numeric.get(
                role, torch.ones(labels["unit_id"][role].size(0), device=device, dtype=torch.bool)
            )

            if predictions is None or not role_has_numeric.any():
                use_precomputed = False
                break

        if use_precomputed:
            # Use pre-computed predictions
            for role in roles:
                outputs = cached_embeddings[role]
                predictions = cast("dict[str, Any]", outputs.get("numeric_predictions", {}))
                role_has_numeric = has_numeric.get(
                    role, torch.ones(labels["unit_id"][role].size(0), device=device, dtype=torch.bool)
                )

                # Only include samples with numeric labels in loss calculation
                # (samples with only padding may have been excluded)
                # For batch processing, we use all samples and filter with mask,
                # or filter on the target side.
                # Here we simply use all samples (assuming same size as targets).

                if "unit" in predictions and role_has_numeric.any():
                    unit_pred = cast("dict[str, Tensor]", predictions["unit"])
                    all_unit_preds.append(unit_pred["pooled_logits"][role_has_numeric])
                    all_unit_targets.append(labels["unit_id"][role].to(device)[role_has_numeric])

                if "mantissa" in predictions and role_has_numeric.any():
                    mantissa_pred = cast("dict[str, Tensor]", predictions["mantissa"])
                    all_mantissa_preds.append(mantissa_pred["pooled_value"].squeeze(-1)[role_has_numeric])
                    all_mantissa_targets.append(labels["mantissa"][role].to(device)[role_has_numeric])

                if "exponent" in predictions and role_has_numeric.any():
                    exponent_pred = cast("dict[str, Tensor]", predictions["exponent"])
                    all_exponent_preds.append(exponent_pred["pooled_value"].squeeze(-1)[role_has_numeric])
                    all_exponent_targets.append(labels["exponent"][role].to(device)[role_has_numeric])

                # Condition prediction is query only
                if role == "query" and "condition" in predictions and "condition_id" in labels and role_has_numeric.any():
                    condition_pred_dict = cast("dict[str, Tensor]", predictions["condition"])
                    condition_pred = condition_pred_dict["pooled_logits"][role_has_numeric]
                    condition_target = labels["condition_id"]["query"].to(device)[role_has_numeric]

            # Batch and compute losses
            if all_unit_preds and self.unit_weight > 0:
                batched_preds = torch.cat(all_unit_preds, dim=0)
                batched_targets = torch.cat(all_unit_targets, dim=0)
                loss_unit = self.ce_loss(batched_preds, batched_targets)
                auxiliary_loss = auxiliary_loss + self.unit_weight * loss_unit

            if all_mantissa_preds and self.mantissa_weight > 0:
                batched_preds = torch.cat(all_mantissa_preds, dim=0)
                batched_targets = torch.cat(all_mantissa_targets, dim=0)
                loss_mantissa = self.mse_loss(batched_preds, batched_targets)
                auxiliary_loss = auxiliary_loss + self.mantissa_weight * loss_mantissa

            if all_exponent_preds and self.exponent_weight > 0:
                batched_preds = torch.cat(all_exponent_preds, dim=0)
                batched_targets = torch.cat(all_exponent_targets, dim=0)
                loss_exponent = self.mse_loss(batched_preds, batched_targets)
                auxiliary_loss = auxiliary_loss + self.exponent_weight * loss_exponent

            if condition_pred is not None and condition_target is not None and self.condition_weight > 0:
                loss_condition = self.ce_loss(condition_pred, condition_target)
                auxiliary_loss = auxiliary_loss + self.condition_weight * loss_condition

            # Average over 3 roles (condition prediction is query-only, but we divide by 3
            # for overall scaling, consistent with existing logic)
            return auxiliary_loss / len(roles)

        # Fallback: existing logic (may cause errors in DDP)
        # Collect and batch numeric token embeddings from all roles
        all_pooled_numeric_hidden = []
        all_unit_targets = []
        all_mantissa_targets = []
        all_exponent_targets = []
        valid_roles = []

        for role in roles:
            hidden_token_embeddings = cached_embeddings[role].get("hidden_token_embeddings")
            numeric_labels = labels["numeric_labels"][role].to(device)
            role_has_numeric = has_numeric.get(role, torch.ones(numeric_labels.size(0), device=device, dtype=torch.bool))

            if hidden_token_embeddings is not None and role_has_numeric.any():
                # Extract only numeric token portions (positions where numeric_labels == 1)
                numeric_mask = (numeric_labels == 1).unsqueeze(-1).float()  # (B, L, 1)
                numeric_hidden = hidden_token_embeddings * numeric_mask  # (B, L, D)

                # Average pooling of numeric tokens
                numeric_counts = numeric_mask.sum(dim=1).clamp(min=1)  # (B, 1) - avoid division by zero
                pooled_numeric_hidden = numeric_hidden.sum(dim=1) / numeric_counts  # (B, D)

                all_pooled_numeric_hidden.append(pooled_numeric_hidden[role_has_numeric])
                all_unit_targets.append(labels["unit_id"][role].to(device)[role_has_numeric])
                all_mantissa_targets.append(labels["mantissa"][role].to(device)[role_has_numeric])
                all_exponent_targets.append(labels["exponent"][role].to(device)[role_has_numeric])
                valid_roles.append(role)

        if not all_pooled_numeric_hidden:
            return auxiliary_loss

        # Batch numeric token embeddings from all roles: (3*B, D)
        batched_pooled_numeric_hidden = torch.cat(all_pooled_numeric_hidden, dim=0)
        batched_pooled_numeric_hidden_slot = batched_pooled_numeric_hidden.unsqueeze(1)  # (3*B, 1, D)

        # Batch targets
        batched_unit_target = torch.cat(all_unit_targets, dim=0)  # (3*B,)
        batched_mantissa_target = torch.cat(all_mantissa_targets, dim=0)  # (3*B,)
        batched_exponent_target = torch.cat(all_exponent_targets, dim=0)  # (3*B,)

        # Unit prediction loss (process all roles at once, predict from numeric token embeddings)
        unit_head = self._get_model_attr("unit_head")
        if unit_head is not None and self.unit_weight > 0:
            unit_output = unit_head(batched_pooled_numeric_hidden_slot)
            unit_logits = unit_output["pooled_logits"]  # (3*B, num_unit_classes)
            loss_unit = self.ce_loss(unit_logits, batched_unit_target)
            auxiliary_loss = auxiliary_loss + self.unit_weight * loss_unit

        # Mantissa prediction loss (process all roles at once, predict from numeric token embeddings)
        mantissa_head = self._get_model_attr("mantissa_head")
        if mantissa_head is not None and self.mantissa_weight > 0:
            mantissa_output = mantissa_head(batched_pooled_numeric_hidden_slot)
            mantissa_pred = mantissa_output["pooled_value"].squeeze(-1)  # (3*B,)
            loss_mantissa = self.mse_loss(mantissa_pred, batched_mantissa_target)
            auxiliary_loss = auxiliary_loss + self.mantissa_weight * loss_mantissa

        # Exponent prediction loss (process all roles at once, predict from numeric token embeddings)
        exponent_head = self._get_model_attr("exponent_head")
        if exponent_head is not None and self.exponent_weight > 0:
            exponent_output = exponent_head(batched_pooled_numeric_hidden_slot)
            exponent_pred = exponent_output["pooled_value"].squeeze(-1)  # (3*B,)
            loss_exponent = self.mse_loss(exponent_pred, batched_exponent_target)
            auxiliary_loss = auxiliary_loss + self.exponent_weight * loss_exponent

        # Condition prediction loss (query only, predict from numeric token portion)
        condition_head = self._get_model_attr("condition_head")
        if condition_head is not None and self.condition_weight > 0 and "condition_id" in labels and "query" in valid_roles:
            # Get query index
            query_idx = valid_roles.index("query")
            query_pooled_numeric_hidden = all_pooled_numeric_hidden[query_idx]
            query_pooled_numeric_hidden_slot = query_pooled_numeric_hidden.unsqueeze(1)  # (B, 1, D)

            condition_target = labels["condition_id"]["query"].to(device)  # (B,)
            condition_output = condition_head(query_pooled_numeric_hidden_slot)
            condition_logits = condition_output["pooled_logits"]  # (B, 4)
            loss_condition = self.ce_loss(condition_logits, condition_target)
            auxiliary_loss = auxiliary_loss + self.condition_weight * loss_condition

        # Average over 3 roles
        return auxiliary_loss / len(roles)
