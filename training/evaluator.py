"""Evaluator for NumColBERT.

Evaluates numeric token detection accuracy and numeric information prediction accuracy
(Unit Accuracy, Mantissa/Exponent MAE).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from pylate.scores import colbert_scores
from sentence_transformers.evaluation import SentenceEvaluator
from torch import Tensor

if TYPE_CHECKING:
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer


class NumColBERTEvaluator(SentenceEvaluator):
    """Run evaluation on the model.

    Evaluation contents:
        1. Numeric token detection accuracy (Accuracy)
        2. Unit prediction accuracy (Accuracy)
        3. Mantissa prediction error (MAE)
        4. Exponent prediction error (MAE)
        5. Retrieval accuracy (Triplet Accuracy) - Ground Truth version
        6. Retrieval accuracy (Triplet Accuracy) - Model prediction version
        7. Condition type prediction accuracy (Accuracy)

    Attributes:
        eval_dataset: Evaluation dataset
        name: Evaluator name
        batch_size: Batch size
        collator: Data collator (for numeric_labels generation)
    """

    def __init__(
        self,
        eval_dataset: Dataset,
        collator: Any,  # noqa: ANN401
        name: str = "numcolbert_eval",
        batch_size: int = 32,
    ) -> None:
        """Initialize the evaluator.

        Args:
            eval_dataset: Evaluation dataset
            collator: Data collator (for batch generation and label creation)
            name: Evaluator name
            batch_size: Batch size
        """
        self.eval_dataset = eval_dataset
        self.collator = collator
        self.name = name
        self.batch_size = batch_size

    def __call__(
        self,
        model: SentenceTransformer,
        output_path: str | None = None,  # noqa: ARG002
        epoch: int = -1,  # noqa: ARG002
        steps: int = -1,  # noqa: ARG002
    ) -> dict[str, float]:
        """Run evaluation.

        Args:
            model: Model to evaluate (NumColBERT)
            output_path: Output path (unused)
            epoch: Epoch number (unused)
            steps: Step count (unused)

        Returns:
            Evaluation metrics dictionary:
                - eval_numeric_detection_acc: Numeric token detection accuracy
                - eval_unit_acc: Unit prediction accuracy
                - eval_mantissa_mae: Mantissa prediction MAE
                - eval_exponent_mae: Exponent prediction MAE
                - eval_retrieval_acc_gt: Retrieval accuracy (using Ground Truth numeric labels)
                - eval_retrieval_acc_pred: Retrieval accuracy (using model predicted numeric labels)
                - eval_condition_acc: Condition type prediction accuracy
                - eval_condition_acc_equal: Accuracy for equal type
                - eval_condition_acc_less_than: Accuracy for less_than type
                - eval_condition_acc_greater_than: Accuracy for greater_than type
                - eval_condition_acc_between: Accuracy for between type
        """
        model.eval()

        # Accumulate metrics across batches
        stats = {
            "detection_correct": 0,
            "detection_total": 0,
            "unit_correct": 0,
            "unit_total": 0,
            "mantissa_abs_error": 0.0,
            "mantissa_count": 0,
            "exponent_abs_error": 0.0,
            "exponent_count": 0,
            "retrieval_correct_gt": 0,
            "retrieval_correct_pred": 0,
            "retrieval_total": 0,
            "condition_correct": 0,
            "condition_total": 0,
            "condition_per_class_correct": [0, 0, 0, 0],  # [equal, less_than, greater_than, between]
            "condition_per_class_total": [0, 0, 0, 0],
        }

        with torch.no_grad():
            for i in range(0, len(self.eval_dataset), self.batch_size):
                batch_features = self.eval_dataset[i : i + self.batch_size]

                # HuggingFace Datasets returns slices in dict format
                # {key: [values]} -> [{key: value}, {key: value}, ...]
                if isinstance(batch_features, dict):
                    # Convert to list of dicts
                    batch_size = len(next(iter(batch_features.values())))
                    batch_features = [
                        {key: batch_features[key][idx] for key in batch_features} for idx in range(batch_size)
                    ]

                # Collate batch and evaluate
                self._evaluate_batch(model, batch_features, stats)

        return self._compute_metrics(stats)

    def _evaluate_batch(
        self,
        model: SentenceTransformer,
        batch_features: list[dict[str, Any]],
        stats: dict[str, int | float | list[int]],
    ) -> None:
        """Evaluate a single batch and update statistics.

        Args:
            model: Model to evaluate
            batch_features: List of batch features
            stats: Accumulated statistics dictionary (updated in-place)
        """
        # Collate batch (tokenize + generate labels)
        batch = self.collator(batch_features)

        # Get model device
        device = next(model.parameters()).device

        # Move tensors to model device
        # Explicitly set is_query=True to ensure condition_head is computed
        query_features = {
            "input_ids": batch["sentence_0_input_ids"].to(device),
            "attention_mask": batch["sentence_0_attention_mask"].to(device),
            "is_query": True,
        }

        # Forward pass to get hidden states and embeddings
        query_output = model(query_features)

        # Get hidden states from output dictionary
        hidden_states = query_output.get("hidden_token_embeddings")
        if hidden_states is None:
            # Fallback: try token_embeddings
            hidden_states = query_output.get("token_embeddings")

        if hidden_states is None:
            return

        # Ground truth labels (move to device)
        gt_numeric_labels: Tensor = batch["label"]["numeric_labels"]["query"].to(device)
        gt_unit_id: Tensor = batch["label"]["unit_id"]["query"].to(device)
        gt_mantissa: Tensor = batch["label"]["mantissa"]["query"].to(device)
        gt_exponent: Tensor = batch["label"]["exponent"]["query"].to(device)
        gt_condition_id: Tensor = batch["label"]["condition_id"]["query"].to(device)
        has_numeric = batch["label"].get("has_numeric", {})
        query_has_numeric = has_numeric.get("query")
        if query_has_numeric is None:
            query_has_numeric = torch.ones(gt_numeric_labels.size(0), dtype=torch.bool, device=device)
        else:
            query_has_numeric = query_has_numeric.to(device)

        # Get pre-computed predictions from model.forward() output
        # This avoids calling heads directly and prevents DDP "ready twice" errors
        classifier_output = query_output.get("numeric_classifier_output")
        numeric_predictions = query_output.get("numeric_predictions")

        # 1. Evaluate numeric token detection
        if query_has_numeric.any():
            self._evaluate_detection(model, hidden_states, gt_numeric_labels, stats, classifier_output=classifier_output)

        # 2-4. Evaluate prediction heads (check if heads exist directly)
        # Note: Check for actual head modules rather than enable_prediction_heads flag
        has_prediction_heads = (
            hasattr(model, "unit_head") or hasattr(model, "mantissa_head") or hasattr(model, "exponent_head")
        )

        if has_prediction_heads and query_has_numeric.any():
            self._evaluate_prediction_heads(
                model, hidden_states, gt_unit_id, gt_mantissa, gt_exponent, stats, numeric_predictions=numeric_predictions
            )

        # 5. Evaluate condition head (if exists)
        if hasattr(model, "condition_head") and model.condition_head is not None and query_has_numeric.any():  # type: ignore[attr-defined]
            self._evaluate_condition_head(
                model, hidden_states, gt_condition_id, stats, numeric_predictions=numeric_predictions
            )

        # 6-7. Evaluate retrieval (Ground Truth vs Model Prediction)
        self._evaluate_retrieval(model, query_output, gt_numeric_labels, batch, stats)

    def _evaluate_detection(
        self,
        model: SentenceTransformer,
        hidden_states: Tensor,
        gt_numeric_labels: Tensor,
        stats: dict[str, int | float | list[int]],
        classifier_output: dict[str, Tensor] | None = None,
    ) -> None:
        """Evaluate numeric token detection accuracy.

        Args:
            model: Model to evaluate
            hidden_states: Hidden states (B, L, D)
            gt_numeric_labels: Ground truth labels (B, L)
            stats: Accumulated statistics (updated in-place)
            classifier_output: Classifier output from model.forward() (optional)
        """
        if not hasattr(model, "numeric_classifier"):
            return

        # Use pre-computed output from model.forward() if available
        if classifier_output is not None:
            detection_logits = classifier_output.get("logits")
            if detection_logits is None:
                # Fallback: call classifier directly
                classifier = model.numeric_classifier  # type: ignore[attr-defined]
                detection_output = classifier(hidden_states)  # type: ignore[operator]
                if isinstance(detection_output, dict):
                    detection_logits = detection_output.get("logits")
                    if detection_logits is None:
                        return
                else:
                    detection_logits = detection_output
        else:
            # Fallback: call classifier directly
            classifier = model.numeric_classifier  # type: ignore[attr-defined]
            detection_output = classifier(hidden_states)  # type: ignore[operator]
            # Handle both dict and tensor outputs
            if isinstance(detection_output, dict):
                detection_logits = detection_output.get("logits")
                if detection_logits is None:
                    return
            else:
                detection_logits = detection_output

        detection_preds = torch.argmax(detection_logits, dim=-1)

        # Mask out padding tokens (label == -1)
        valid_mask = gt_numeric_labels != -1
        # Use type: ignore to suppress Union type errors for dict value access
        stats["detection_correct"] += int(((detection_preds == gt_numeric_labels) & valid_mask).sum().item())  # type: ignore[operator]
        stats["detection_total"] += int(valid_mask.sum().item())  # type: ignore[operator]

    def _evaluate_prediction_heads(  # noqa: PLR0913, C901, PLR0912, PLR0915
        self,
        model: SentenceTransformer,
        hidden_states: Tensor,
        gt_unit_id: Tensor,
        gt_mantissa: Tensor,
        gt_exponent: Tensor,
        stats: dict[str, int | float | list[int]],
        numeric_predictions: dict[str, dict[str, Tensor]] | None = None,
    ) -> None:
        """Evaluate Unit/Mantissa/Exponent prediction heads.

        Args:
            model: Model to evaluate
            hidden_states: Hidden states (B, L, D)
            gt_unit_id: Ground truth Unit ID (B,)
            gt_mantissa: Ground truth Mantissa (B,)
            gt_exponent: Ground truth Exponent (B,)
            stats: Accumulated statistics (updated in-place)
            numeric_predictions: Predictions from model.forward() output (optional)
        """
        # Use pre-computed predictions from model.forward() if available
        if numeric_predictions is not None:
            # Evaluate unit prediction
            if "unit" in numeric_predictions:
                unit_output = cast("dict[str, Tensor]", numeric_predictions["unit"])
                unit_logits = unit_output.get("pooled_logits")
                if unit_logits is not None:
                    unit_preds = torch.argmax(unit_logits, dim=-1)  # (B,)

                    # Ensure both tensors are 1D
                    if gt_unit_id.dim() > 1:
                        gt_unit_id = gt_unit_id.squeeze()
                    if unit_preds.dim() > 1:
                        unit_preds = unit_preds.squeeze()

                    stats["unit_correct"] += int((unit_preds == gt_unit_id).sum().item())  # type: ignore[operator]
                    stats["unit_total"] += len(gt_unit_id)  # type: ignore[operator]

            # Evaluate mantissa prediction
            if "mantissa" in numeric_predictions:
                mantissa_output = cast("dict[str, Tensor]", numeric_predictions["mantissa"])
                mantissa_preds = mantissa_output.get("pooled_value")
                if mantissa_preds is not None:
                    mantissa_preds = mantissa_preds.squeeze(-1)  # (B, 1) -> (B,)
                    stats["mantissa_abs_error"] += float(torch.abs(mantissa_preds - gt_mantissa).sum().item())  # type: ignore[operator]
                    stats["mantissa_count"] += len(gt_mantissa)  # type: ignore[operator]

            # Evaluate exponent prediction
            if "exponent" in numeric_predictions:
                exponent_output = cast("dict[str, Tensor]", numeric_predictions["exponent"])
                exponent_preds = exponent_output.get("pooled_value")
                if exponent_preds is not None:
                    exponent_preds = exponent_preds.squeeze(-1)  # (B, 1) -> (B,)
                    stats["exponent_abs_error"] += float(torch.abs(exponent_preds - gt_exponent).sum().item())  # type: ignore[operator]
                    stats["exponent_count"] += len(gt_exponent)  # type: ignore[operator]

        # Fallback: call heads directly if predictions not available
        if numeric_predictions is None:
            # Use CLS token for predictions
            hidden_cls = hidden_states[:, 0, :]  # (B, D)
            hidden_cls_expanded = hidden_cls.unsqueeze(1)  # (B, 1, D)

            # Evaluate unit prediction
            if hasattr(model, "unit_head") and model.unit_head is not None:  # type: ignore[attr-defined]
                unit_head = model.unit_head  # type: ignore[attr-defined]
                unit_output: dict[str, Tensor] = unit_head(hidden_cls_expanded)  # type: ignore[operator]
                unit_logits = unit_output["pooled_logits"]  # (B, num_classes)
                unit_preds = torch.argmax(unit_logits, dim=-1)  # (B,)

                # Ensure both tensors are 1D
                if gt_unit_id.dim() > 1:
                    gt_unit_id = gt_unit_id.squeeze()
                if unit_preds.dim() > 1:
                    unit_preds = unit_preds.squeeze()

                stats["unit_correct"] += int((unit_preds == gt_unit_id).sum().item())  # type: ignore[operator]
                stats["unit_total"] += len(gt_unit_id)  # type: ignore[operator]

            # Evaluate mantissa prediction
            if hasattr(model, "mantissa_head") and model.mantissa_head is not None:  # type: ignore[attr-defined]
                mantissa_head = model.mantissa_head  # type: ignore[attr-defined]
                mantissa_output: dict[str, Tensor] = mantissa_head(hidden_cls_expanded)  # type: ignore[operator]
                mantissa_preds = mantissa_output["pooled_value"].squeeze(-1)  # (B, 1) -> (B,)
                stats["mantissa_abs_error"] += float(torch.abs(mantissa_preds - gt_mantissa).sum().item())  # type: ignore[operator]
                stats["mantissa_count"] += len(gt_mantissa)  # type: ignore[operator]

            # Evaluate exponent prediction
            if hasattr(model, "exponent_head") and model.exponent_head is not None:  # type: ignore[attr-defined]
                exponent_head = model.exponent_head  # type: ignore[attr-defined]
                exponent_output: dict[str, Tensor] = exponent_head(hidden_cls_expanded)  # type: ignore[operator]
                exponent_preds = exponent_output["pooled_value"].squeeze(-1)  # (B, 1) -> (B,)
                stats["exponent_abs_error"] += float(torch.abs(exponent_preds - gt_exponent).sum().item())  # type: ignore[operator]
                stats["exponent_count"] += len(gt_exponent)  # type: ignore[operator]

    def _evaluate_condition_head(  # noqa: C901
        self,
        model: SentenceTransformer,
        hidden_states: Tensor,
        gt_condition_id: Tensor,
        stats: dict[str, int | float | list[int]],
        numeric_predictions: dict[str, dict[str, Tensor]] | None = None,
    ) -> None:
        """Evaluate condition type prediction head.

        Args:
            model: Model to evaluate
            hidden_states: Hidden states (B, L, D)
            gt_condition_id: Ground truth condition ID (B,)
            stats: Accumulated statistics (updated in-place)
            numeric_predictions: Predictions from model.forward() output (optional)
        """
        # Use pre-computed predictions from model.forward() if available
        if numeric_predictions is not None and "condition" in numeric_predictions:
            condition_output = cast("dict[str, Tensor]", numeric_predictions["condition"])
            condition_logits = condition_output.get("pooled_logits")
            if condition_logits is not None:
                condition_preds = torch.argmax(condition_logits, dim=-1)  # (B,)

                # Ensure both tensors are 1D
                if gt_condition_id.dim() > 1:
                    gt_condition_id = gt_condition_id.squeeze()
                if condition_preds.dim() > 1:
                    condition_preds = condition_preds.squeeze()

                # Overall accuracy
                stats["condition_correct"] += int((condition_preds == gt_condition_id).sum().item())  # type: ignore[operator]
                stats["condition_total"] += len(gt_condition_id)  # type: ignore[operator]

                # Per-class accuracy
                per_class_correct = cast("list[int]", stats["condition_per_class_correct"])
                per_class_total = cast("list[int]", stats["condition_per_class_total"])
                for class_id in range(4):  # 0=equal, 1=less_than, 2=greater_than, 3=between
                    class_mask = gt_condition_id == class_id
                    if class_mask.any():
                        class_correct = ((condition_preds == gt_condition_id) & class_mask).sum().item()
                        class_total = class_mask.sum().item()
                        per_class_correct[class_id] += int(class_correct)
                        per_class_total[class_id] += int(class_total)
                return

        # Fallback: call head directly if predictions not available
        # Use CLS token for condition prediction
        hidden_cls = hidden_states[:, 0, :]  # (B, D)
        hidden_cls_expanded = hidden_cls.unsqueeze(1)  # (B, 1, D)

        condition_head = model.condition_head  # type: ignore[attr-defined]
        condition_output: dict[str, Tensor] = condition_head(hidden_cls_expanded)  # type: ignore[operator]
        condition_logits = condition_output["pooled_logits"]  # (B, 4)
        condition_preds = torch.argmax(condition_logits, dim=-1)  # (B,)

        # Ensure both tensors are 1D
        if gt_condition_id.dim() > 1:
            gt_condition_id = gt_condition_id.squeeze()
        if condition_preds.dim() > 1:
            condition_preds = condition_preds.squeeze()

        # Overall accuracy
        stats["condition_correct"] += int((condition_preds == gt_condition_id).sum().item())  # type: ignore[operator]
        stats["condition_total"] += len(gt_condition_id)  # type: ignore[operator]

        # Per-class accuracy
        per_class_correct = cast("list[int]", stats["condition_per_class_correct"])
        per_class_total = cast("list[int]", stats["condition_per_class_total"])
        for class_id in range(4):  # 0=equal, 1=less_than, 2=greater_than, 3=between
            class_mask = gt_condition_id == class_id
            if class_mask.any():
                class_correct = ((condition_preds == gt_condition_id) & class_mask).sum().item()
                class_total = class_mask.sum().item()
                per_class_correct[class_id] += int(class_correct)
                per_class_total[class_id] += int(class_total)

    def _evaluate_retrieval(
        self,
        model: SentenceTransformer,
        query_output: dict[str, Tensor],
        gt_numeric_labels: Tensor,
        batch: dict[str, Any],
        stats: dict[str, int | float | list[int]],
    ) -> None:
        """Evaluate retrieval accuracy in 2 versions (Ground Truth / Model Prediction).

        Args:
            model: Model to evaluate
            query_output: Forward output for query
            gt_numeric_labels: Ground Truth numeric labels (B, L)
            batch: Collated batch (including positive/negative labels)
            stats: Accumulated statistics (updated in-place)
        """
        # Get query embeddings from output
        query_embeddings = query_output.get("token_embeddings")  # (B, L, D)
        if query_embeddings is None:
            return

        # Get model device
        device = next(model.parameters()).device

        # Encode positives and negatives with Ground Truth labels
        positive_features_gt = {
            "input_ids": batch["sentence_1_input_ids"].to(device),
            "attention_mask": batch["sentence_1_attention_mask"].to(device),
            "numeric_labels": batch["label"]["numeric_labels"]["positive"].to(device),
        }
        negative_features_gt = {
            "input_ids": batch["sentence_2_input_ids"].to(device),
            "attention_mask": batch["sentence_2_attention_mask"].to(device),
            "numeric_labels": batch["label"]["numeric_labels"]["negative"].to(device),
        }

        # Forward with GT labels
        positive_output_gt = model(positive_features_gt)
        negative_output_gt = model(negative_features_gt)

        positive_embeddings_gt = positive_output_gt.get("token_embeddings")  # (B, L, D)
        negative_embeddings_gt = negative_output_gt.get("token_embeddings")  # (B, L, D)

        if positive_embeddings_gt is None or negative_embeddings_gt is None:
            return

        # Also encode WITHOUT labels for model prediction version
        positive_features_pred = {
            "input_ids": batch["sentence_1_input_ids"].to(device),
            "attention_mask": batch["sentence_1_attention_mask"].to(device),
        }
        negative_features_pred = {
            "input_ids": batch["sentence_2_input_ids"].to(device),
            "attention_mask": batch["sentence_2_attention_mask"].to(device),
        }

        positive_output_pred = model(positive_features_pred)
        negative_output_pred = model(negative_features_pred)

        positive_embeddings_pred = positive_output_pred.get("token_embeddings")  # (B, L, D)
        negative_embeddings_pred = negative_output_pred.get("token_embeddings")  # (B, L, D)

        if positive_embeddings_pred is None or negative_embeddings_pred is None:
            return

        # Also create query embeddings with GT labels for fair comparison
        query_features_gt = {
            "input_ids": batch["sentence_0_input_ids"].to(device),
            "attention_mask": batch["sentence_0_attention_mask"].to(device),
            "numeric_labels": gt_numeric_labels,
        }
        query_output_gt = model(query_features_gt)
        query_embeddings_gt = query_output_gt.get("token_embeddings")  # (B, L, D)

        if query_embeddings_gt is None:
            return

        # Compute ColBERT scores for each triplet
        batch_size = query_embeddings.size(0)
        for i in range(batch_size):
            # Ground Truth version (using GT labels)
            # Detach embeddings to prevent gradient accumulation during evaluation
            q_emb_gt = query_embeddings_gt[i : i + 1].detach()  # (1, L, D)
            pos_emb_gt = positive_embeddings_gt[i : i + 1].detach()  # (1, L, D)
            neg_emb_gt = negative_embeddings_gt[i : i + 1].detach()  # (1, L, D)

            pos_score_gt = colbert_scores(q_emb_gt, pos_emb_gt).item()  # scalar
            neg_score_gt = colbert_scores(q_emb_gt, neg_emb_gt).item()  # scalar

            if pos_score_gt > neg_score_gt:
                stats["retrieval_correct_gt"] += 1  # type: ignore[operator]

            # Model Prediction version (using model's classifier)
            q_emb_pred = query_embeddings[i : i + 1].detach()  # (1, L, D)
            pos_emb_pred = positive_embeddings_pred[i : i + 1].detach()  # (1, L, D)
            neg_emb_pred = negative_embeddings_pred[i : i + 1].detach()  # (1, L, D)

            pos_score_pred = colbert_scores(q_emb_pred, pos_emb_pred).item()  # scalar
            neg_score_pred = colbert_scores(q_emb_pred, neg_emb_pred).item()  # scalar

            if pos_score_pred > neg_score_pred:
                stats["retrieval_correct_pred"] += 1  # type: ignore[operator]

            stats["retrieval_total"] += 1  # type: ignore[operator]

        # Clear GPU cache after evaluation batch to prevent memory accumulation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _compute_metrics(self, stats: dict[str, int | float | list[int]]) -> dict[str, float]:  # noqa: PLR0912
        """Compute metrics from accumulated statistics.

        Args:
            stats: Accumulated statistics

        Returns:
            Evaluation metrics dictionary
        """
        metrics: dict[str, float] = {}

        # Extract scalar values
        detection_correct = cast("int", stats["detection_correct"])
        detection_total = cast("int", stats["detection_total"])
        unit_correct = cast("int", stats["unit_correct"])
        unit_total = cast("int", stats["unit_total"])
        mantissa_abs_error = cast("float", stats["mantissa_abs_error"])
        mantissa_count = cast("int", stats["mantissa_count"])
        exponent_abs_error = cast("float", stats["exponent_abs_error"])
        exponent_count = cast("int", stats["exponent_count"])
        retrieval_correct_gt = cast("int", stats["retrieval_correct_gt"])
        retrieval_correct_pred = cast("int", stats["retrieval_correct_pred"])
        retrieval_total = cast("int", stats["retrieval_total"])
        condition_correct = cast("int", stats["condition_correct"])
        condition_total = cast("int", stats["condition_total"])

        if detection_total > 0:
            metrics["eval_numeric_detection_acc"] = float(detection_correct) / detection_total
        else:
            metrics["eval_numeric_detection_acc"] = 0.0

        if unit_total > 0:
            metrics["eval_unit_acc"] = float(unit_correct) / unit_total
        else:
            metrics["eval_unit_acc"] = 0.0

        if mantissa_count > 0:
            metrics["eval_mantissa_mae"] = mantissa_abs_error / mantissa_count
        else:
            metrics["eval_mantissa_mae"] = 0.0

        if exponent_count > 0:
            metrics["eval_exponent_mae"] = exponent_abs_error / exponent_count
        else:
            metrics["eval_exponent_mae"] = 0.0

        if retrieval_total > 0:
            metrics["eval_retrieval_acc_gt"] = float(retrieval_correct_gt) / retrieval_total
            metrics["eval_retrieval_acc_pred"] = float(retrieval_correct_pred) / retrieval_total
        else:
            metrics["eval_retrieval_acc_gt"] = 0.0
            metrics["eval_retrieval_acc_pred"] = 0.0

        # Condition prediction accuracy
        if condition_total > 0:
            metrics["eval_condition_acc"] = float(condition_correct) / condition_total
        else:
            metrics["eval_condition_acc"] = 0.0

        # Per-class condition accuracy
        condition_class_names = ["equal", "less_than", "greater_than", "between"]
        per_class_correct = cast("list[int]", stats["condition_per_class_correct"])
        per_class_total = cast("list[int]", stats["condition_per_class_total"])
        for class_id, class_name in enumerate(condition_class_names):
            if per_class_total[class_id] > 0:
                metrics[f"eval_condition_acc_{class_name}"] = float(per_class_correct[class_id]) / per_class_total[class_id]
            else:
                metrics[f"eval_condition_acc_{class_name}"] = 0.0

        return metrics
