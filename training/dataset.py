"""Dataset loader for NumColBERT.

Loads triplets (query, positive, negative) from JSONL files with char_spans
and returns them in HuggingFace Dataset format.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from datasets import Dataset

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def build_numcolbert_dataset(
    *,
    jsonl_path: str,
    query_field: str = "query",
    positive_field: str = "positive",
    negative_field: str = "negative",
    numeric_info_fields: dict[str, str] | None = None,
) -> Dataset:
    """Build triplet dataset from JSONL with char_spans.

    Args:
        jsonl_path: Path to JSONL file
        query_field: Field name for query text
        positive_field: Field name for positive text
        negative_field: Field name for negative text
        numeric_info_fields: Field name mapping for numeric info per role (query/positive/negative)

    Returns:
        HuggingFace Dataset (each item contains query, positive, negative, numeric)

    Raises:
        ValueError: If file does not exist or is empty
        FileNotFoundError: If jsonl_path is not found

    Example:
        >>> dataset = build_numcolbert_dataset(
        ...     jsonl_path="data/triplets.jsonl",
        ...     numeric_info_fields={
        ...         "query": "query_numerical_info",
        ...         "positive": "positive_numerical_info",
        ...         "negative": "negative_numerical_info",
        ...     }
        ... )
        >>> len(dataset)
        1000
        >>> dataset[0].keys()
        dict_keys(['query', 'positive', 'negative', 'numeric'])
    """
    roles = numeric_info_fields or {
        "query": "query_numerical_info",
        "positive": "positive_numerical_info",
        "negative": "negative_numerical_info",
    }

    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue

            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_num}: {e}") from e

            # Get top-level condition field (for query)
            top_level_condition = obj.get("condition", "equal")

            # Normalize numeric info
            numeric = {}
            has_numeric = {}
            for role, field in roles.items():
                payload = obj.get(field, {})

                # Treat null or non-dict types as empty, indicating no numeric value
                if not isinstance(payload, dict):
                    payload = {}

                # Pass top-level condition for query
                if role == "query":
                    numeric_info = _normalise_numeric_v3(payload, condition=top_level_condition)
                else:
                    numeric_info = _normalise_numeric_v3(payload)

                # Determine if has numeric based on char_spans presence (empty/missing is False)
                has_numeric[role] = bool(numeric_info.get("char_spans"))
                numeric[role] = numeric_info

            rows.append(
                {
                    "query": str(obj.get(query_field, "")),
                    "positive": str(obj.get(positive_field, "")),
                    "negative": str(obj.get(negative_field, "")),
                    "numeric": numeric,
                    "has_numeric": has_numeric,
                }
            )

    if not rows:
        raise ValueError(f"No triplets loaded from {jsonl_path}")

    return Dataset.from_list(rows)


_FLOAT_CLOSE_TOL = 1e-6
_MANTISSA_NORMALIZE_THRESHOLD = 10.0

# Simple Nutrient -> unit_id map (unknown is 0)
_UNIT_ID_MAP: dict[str, int] = {
    "energy-kcal_100g": 1,
    "sugars_100g": 2,
    "fat_100g": 3,
    "proteins_100g": 4,
    "fiber_100g": 5,
    "salt_100g": 6,
    "sodium_100g": 7,
    "saturated-fat_100g": 8,
}


def _op_to_condition_type(op: str | None, fallback: str = "equal") -> str:
    op_normalized = (op or "").strip()
    if op_normalized == "<":
        return "less_than"
    if op_normalized == ">":
        return "greater_than"
    if op_normalized in {"==", "=", "≈"}:
        return "equal"
    if op_normalized == "between":
        return "between"
    return fallback


def _format_value_variants(value: float) -> list[str]:
    """Generate multiple value string candidates for simple search."""
    candidates: list[str] = []
    candidates.append(str(value))
    candidates.append(f"{value:g}")
    # Try integer notation if close to integer
    if abs(value - round(value)) < _FLOAT_CLOSE_TOL:
        candidates.append(str(round(value)))
    return list(dict.fromkeys(candidates))


def _find_value_spans(text: str, value: float) -> list[list[int]]:
    """Naively extract char_spans corresponding to value from query text."""
    spans: list[list[int]] = []
    for candidate in _format_value_variants(value):
        spans.extend([[match.start(), match.end()] for match in re.finditer(re.escape(candidate), text)])
        if spans:
            break
    return spans


def _safe_float(val: object, default: float = 0.0) -> float:
    """Safely convert None or non-numeric values to float."""
    if val is None:
        return float(default)
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return float(default)
    return float(default)


def _select_constraint(
    constraints: Sequence[Mapping[str, Any]] | None,
    strategy: str,
    priority_fields: Sequence[str] | None,
    rng: random.Random,
) -> Mapping[str, Any]:
    if not constraints:
        raise ValueError("constraints is empty")

    if strategy == "first":
        return constraints[0]

    if strategy == "priority" and priority_fields:
        for field in priority_fields:
            for c in constraints:
                if c.get("field") == field:
                    return c

    # default: random
    return constraints[rng.randrange(len(constraints))]


def build_numcolbert_multi_dataset(  # noqa: C901
    *,
    jsonl_path: str,
    sampling_strategy: str = "random",
    priority_fields: Sequence[str] | None = None,
    seed: int = 42,
) -> Dataset:
    """Sample one condition from multi-condition data and convert to standard format."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    rng = random.Random(seed)  # noqa: S311
    rows: list[dict[str, Any]] = []

    def _decompose_value(value: float) -> tuple[float, float]:
        """Decompose value into mantissa and exponent (value = mantissa * 10**exponent)."""
        if value == 0.0:
            return 0.0, 0.0
        abs_value = abs(value)
        exponent = math.floor(math.log10(abs_value))
        mantissa = value / (10**exponent)
        # Normalize if mantissa approaches 10.0 due to floating point error
        if abs(mantissa) >= _MANTISSA_NORMALIZE_THRESHOLD:
            mantissa = mantissa / _MANTISSA_NORMALIZE_THRESHOLD
            exponent += 1
        return mantissa, float(exponent)

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_num}: {e}") from e

            constraints = obj.get("constraints") or []
            constraint = _select_constraint(constraints, sampling_strategy, priority_fields, rng)

            field = str(constraint.get("field", ""))
            value = _safe_float(constraint.get("value", 0.0), default=0.0)
            op = constraint.get("op")
            condition_type = str(constraint.get("condition_type") or _op_to_condition_type(op))
            eq_rel_tol = constraint.get("eq_rel_tol")

            query_text = str(obj.get("query", ""))
            pos = obj.get("doc_pos", {})
            neg = obj.get("doc_neg", {})

            pos_fields = pos.get("fields", {}) or {}
            neg_fields = neg.get("fields", {}) or {}

            pos_field_info = pos_fields.get(field, {}) or {}
            neg_field_info = neg_fields.get(field, {}) or {}

            def _make_numeric(  # noqa: PLR0913
                role_text: str,
                role_info: Mapping[str, Any],
                condition: str | None = None,
                *,
                field_name: str = field,
                default_value: float = value,
                eq_rel_tol_value: float | None = eq_rel_tol,
            ) -> dict[str, Any]:
                role_value = _safe_float(role_info.get("value", None), default=default_value)
                mantissa, exponent = _decompose_value(role_value)
                char_spans = role_info.get("char_spans") or []
                if not char_spans and role_text:
                    # Query only: simple search from text
                    char_spans = _find_value_spans(role_text, role_value)
                return {
                    "unit_id": _UNIT_ID_MAP.get(field_name, 0),
                    "mantissa": mantissa,
                    "exponent": exponent,
                    "original_value": role_value,
                    "unit_text": field_name,
                    "char_spans": char_spans,
                    "condition_type": condition or "equal",
                    "eq_rel_tol": eq_rel_tol_value,
                }

            numeric = {
                "query": _make_numeric(query_text, constraint, condition_type),
                "positive": _make_numeric(str(pos.get("text", "")), pos_field_info),
                "negative": _make_numeric(str(neg.get("text", "")), neg_field_info),
            }

            rows.append(
                {
                    "query": query_text,
                    "positive": str(pos.get("text", "")),
                    "negative": str(neg.get("text", "")),
                    "numeric": numeric,
                    "has_numeric": {
                        "query": bool(numeric["query"].get("char_spans")),
                        "positive": bool(numeric["positive"].get("char_spans")),
                        "negative": bool(numeric["negative"].get("char_spans")),
                    },
                }
            )

    if not rows:
        raise ValueError(f"No triplets loaded from {jsonl_path}")

    return Dataset.from_list(rows)


def _normalise_numeric_v3(payload: Mapping[str, Any] | None, condition: str | None = None) -> dict[str, Any]:
    """Normalize numeric information (including char_spans).

    Args:
        payload: Numeric info dictionary
        condition: Top-level condition field (for query, optional)

    Returns:
        Normalized numeric info (unit_id, mantissa, exponent, original_value, unit_text, char_spans, condition_type)

    Example:
        >>> info = _normalise_numeric_v3({
        ...     "unit_id": 1,
        ...     "mantissa": 1.5,
        ...     "exponent": 6.0,
        ...     "original_value": 1500000.0,
        ...     "unit_text": "dollar",
        ...     "char_start": 28,
        ...     "char_end": 39
        ... }, condition="greater_than")
        >>> info["char_spans"]
        [[28, 39]]
        >>> info["condition_type"]
        'greater_than'
    """
    # Safely handle non-dict types and None
    if not isinstance(payload, dict):
        payload = {}

    # Process char_spans: support multiple formats
    char_spans = payload.get("char_spans", [])
    if not char_spans:
        # Fallback: build from char_start/char_end (actual data format)
        char_start = payload.get("char_start")
        char_end = payload.get("char_end")
        if char_start is not None and char_end is not None:
            char_spans = [[int(char_start), int(char_end)]]

    # Determine condition_type:
    # 1. condition_type field in payload (priority)
    # 2. condition passed as argument (for query)
    # 3. Default value "equal"
    condition_type = payload.get("condition_type")
    if condition_type is None:
        condition_type = condition if condition is not None else "equal"

    return {
        "unit_id": int(payload.get("unit_id", 0)),
        "mantissa": float(payload.get("mantissa", 0.0)),
        "exponent": float(payload.get("exponent", 0.0)),
        "original_value": float(payload.get("original_value", 0.0)),
        "unit_text": str(payload.get("unit_text", "")),
        "char_spans": char_spans,
        "condition_type": str(condition_type),
    }


def build_text_only_triplet_dataset(tsv_path: str) -> Dataset:
    """Load text-only triplet TSV.

    TSV format: query<TAB>positive<TAB>negative
    Numeric info is treated as empty, and has_numeric is False for all roles.
    """
    path = Path(tsv_path)
    if not path.exists():
        raise FileNotFoundError(f"TSV file not found: {tsv_path}")

    rows = []
    expected_columns = 3
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            parts = raw.split("\t")
            if len(parts) < expected_columns:
                raise ValueError(f"Invalid TSV line {line_num}: expected 3 columns (query, positive, negative)")
            query, positive, negative = parts[0], parts[1], parts[2]
            empty_numeric = _normalise_numeric_v3({}, condition="equal")
            rows.append(
                {
                    "query": query,
                    "positive": positive,
                    "negative": negative,
                    "numeric": {"query": empty_numeric, "positive": empty_numeric, "negative": empty_numeric},
                    "has_numeric": {"query": False, "positive": False, "negative": False},
                }
            )

    if not rows:
        raise ValueError(f"No triplets loaded from {tsv_path}")

    return Dataset.from_list(rows)


class MixedTripletDataset:
    """Mix numeric and text-only datasets at specified ratio and return as HuggingFace Dataset."""

    def __new__(  # noqa: PLR0913
        cls,
        numeric_dataset: Dataset,
        text_dataset: Dataset,
        *,
        numeric_weight: float = 1.0,
        text_weight: float = 1.0,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> Dataset:
        """Build sampled mixed triplets as HuggingFace Dataset."""
        if numeric_weight <= 0 or text_weight <= 0:
            raise ValueError("numeric_weight and text_weight must be positive")
        if max_samples is None:
            raise ValueError("max_samples must be set when using MixedTripletDataset to materialize samples")

        rng = random.Random(seed)  # noqa: S311
        total_weight = numeric_weight + text_weight
        rows: list[dict[str, Any]] = []
        for _ in range(max_samples):
            use_numeric = rng.random() < (numeric_weight / total_weight)
            if use_numeric:
                idx = rng.randrange(len(numeric_dataset))
                rows.append(numeric_dataset[int(idx)])
            else:
                idx = rng.randrange(len(text_dataset))
                rows.append(text_dataset[int(idx)])

        return Dataset.from_list(rows)
