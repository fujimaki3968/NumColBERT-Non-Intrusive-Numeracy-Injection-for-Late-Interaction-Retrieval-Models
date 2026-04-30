"""Minimal smoke test for NumColBERT.

Run from the repository root:
  uv run python -m src.NumColBERT-Non-Intrusive-Numeracy-Injection-for-Late-Interaction-Retrieval-Models.scripts.smoke_test

This script checks:
  - imports work
  - model can be instantiated from a pretrained base model
  - a single forward pass runs on a tiny batch
"""

from __future__ import annotations

from typing import Any

import torch

from ..models import NumColBERT


def main() -> None:
    # Instantiate a new NumColBERT model from a pretrained ColBERT checkpoint
    model = NumColBERT(
        model_name_or_path="colbert-ir/colbertv2.0",
        embedding_size=128,
        enable_prediction_heads=False,
        enable_gate_head=True,  # Enable the Numerical Gate
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    texts = ["products under 500 dollars", "laptops with price less than 1000"]
    features: dict[str, Any] = model.tokenize(texts, is_query=True)
    features = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in features.items()}
    features["is_query"] = True

    with torch.no_grad():
        out = model(features)

    token_embeddings = out.get("token_embeddings")
    if not isinstance(token_embeddings, torch.Tensor):
        raise RuntimeError("token_embeddings missing from model output")

    print("Smoke test OK")
    print(f"Device: {device}")
    print(f"Token embeddings shape: {tuple(token_embeddings.shape)}")


if __name__ == "__main__":
    main()

