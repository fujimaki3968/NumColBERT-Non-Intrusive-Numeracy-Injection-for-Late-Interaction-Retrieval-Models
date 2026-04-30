"""Utility functions for DeepQuant models."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

SPAN_COORDS = 2


def align_attention_mask(attention_mask: Tensor, target_mask: Tensor) -> Tensor:
    """Align attention_mask to match target_mask's shape.

    Args:
        attention_mask: Attention mask tensor (B, L_attn)
        target_mask: Target mask tensor (B, L_target)

    Returns:
        Aligned attention mask (B, L_target)
    """
    # Ensure same device
    attention_mask = attention_mask.to(target_mask.device)

    # If shapes match, return as-is
    if attention_mask.shape == target_mask.shape:
        return attention_mask

    # Pad or truncate to match target shape
    if attention_mask.shape[1] < target_mask.shape[1]:
        # Pad with zeros
        pad_size = target_mask.shape[1] - attention_mask.shape[1]
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.zeros(
                    (attention_mask.shape[0], pad_size),
                    device=attention_mask.device,
                    dtype=attention_mask.dtype,
                ),
            ],
            dim=1,
        )
    elif attention_mask.shape[1] > target_mask.shape[1]:
        # Truncate
        attention_mask = attention_mask[:, : target_mask.shape[1]]

    return attention_mask


def build_char_spans_from_info(  # noqa: C901
    numeric_info: list[dict[str, Any]] | None,
    expected_len: int,
) -> list[list[tuple[int, int]]]:
    """Extract and sanitize character spans from numeric info dicts.

    Args:
        numeric_info: List of numeric info dicts with char_start/char_end or char_spans
        expected_len: Expected number of items

    Returns:
        List of lists of (start, end) character span tuples
    """
    spans: list[list[tuple[int, int]]] = [[] for _ in range(expected_len)]
    if not numeric_info:
        return spans

    upper = min(expected_len, len(numeric_info))
    for idx in range(upper):
        info = numeric_info[idx] or {}
        # Try char_spans first, then fall back to char_start/char_end
        raw_spans = info.get("char_spans")
        if not raw_spans:
            # Fall back to single span from char_start/char_end
            start = info.get("char_start")
            end = info.get("char_end")
            if start is not None and end is not None:
                try:
                    start_int = int(start)
                    end_int = int(end)
                    if end_int > start_int:
                        raw_spans = [(start_int, end_int)]
                except (TypeError, ValueError):
                    raw_spans = []

        cleaned: list[tuple[int, int]] = []
        if raw_spans:
            for span in raw_spans:
                if not isinstance(span, (list, tuple)) or len(span) != SPAN_COORDS:
                    continue
                start, end = span
                try:
                    start_int = int(start)
                    end_int = int(end)
                except (TypeError, ValueError):
                    continue
                if end_int <= start_int:
                    continue
                cleaned.append((start_int, end_int))
        spans[idx] = cleaned

    return spans


def group_consecutive_numeric_tokens(  # noqa: C901
    labels_or_mask: Tensor,
    offsets: list[tuple[int, int]],
    batch_idx: int = 0,
) -> list[tuple[int, int]]:
    """Group consecutive numeric tokens based on labels/mask and offset_mapping.

    This function groups consecutive tokens that are marked as numeric (label=1 or mask=True)
    AND are physically adjacent in the original text (no character gap between tokens).

    Args:
        labels_or_mask: Token labels (B, L) where 1=numeric, or boolean mask (B, L)
        offsets: offset_mapping list [(char_start, char_end), ...] for this sample
        batch_idx: Batch index to process (default: 0)

    Returns:
        List of (start_token_idx, end_token_idx) tuples representing groups.
        end_token_idx is exclusive (Python slice convention).

    Example:
        tokens: ["price", "is", "10", "##00", "yen"]
        labels: [0, 0, 1, 1, 0]
        offsets: [(0, 5), (6, 8), (9, 11), (11, 13), (14, 17)]
        groups: [(2, 4)]  # tokens 2-3 form one group
    """
    if labels_or_mask.size(0) <= batch_idx:
        return []

    # Extract labels/mask for this sample
    sample_labels = labels_or_mask[batch_idx]  # (L,)

    # Convert boolean mask to int if needed
    if sample_labels.dtype == torch.bool:
        sample_labels = sample_labels.long()

    groups: list[tuple[int, int]] = []
    group_start: int | None = None
    prev_char_end: int | None = None

    for token_idx in range(min(len(offsets), sample_labels.size(0))):
        tok_start, tok_end = offsets[token_idx]

        # Skip special tokens (CLS, SEP, PAD) with (0, 0) offsets
        if tok_start == tok_end:
            if group_start is not None:
                # End current group
                groups.append((group_start, token_idx))
                group_start = None
                prev_char_end = None
            continue

        # Check if this token is numeric
        is_numeric = int(sample_labels[token_idx].item()) == 1

        if is_numeric:
            # Check if physically adjacent to previous token
            if group_start is None:
                # Start new group
                group_start = token_idx
                prev_char_end = tok_end
            elif prev_char_end == tok_start:
                # Continue current group (no gap)
                prev_char_end = tok_end
            else:
                # Gap detected: end current group and start new one
                groups.append((group_start, token_idx))
                group_start = token_idx
                prev_char_end = tok_end
        # Non-numeric token: end current group if any
        elif group_start is not None:
            groups.append((group_start, token_idx))
            group_start = None
            prev_char_end = None

    # Close final group if open
    if group_start is not None:
        groups.append((group_start, len(offsets)))

    return groups
