"""Inference demo for NumColBERT.

This script demonstrates how to:
1. Load a trained NumColBERT checkpoint
2. Encode queries and documents
3. Compute MaxSim scores for retrieval

Usage (run from this repository's root directory):

    uv run python -m scripts.inference_demo --model_path /path/to/checkpoint
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

# Make ``models`` (NumColBERT) importable when invoked as a script.
_numcolbert_root = Path(__file__).resolve().parents[1]
if str(_numcolbert_root) not in sys.path:
    sys.path.insert(0, str(_numcolbert_root))

from models import NumColBERT  # noqa: E402
from pylate.scores import colbert_scores  # noqa: E402


def compute_maxsim(query_embeddings: Tensor, doc_embeddings: Tensor) -> Tensor:
    """Compute MaxSim scores between queries and documents using pylate.
    
    Uses pylate's colbert_scores which properly handles zero vectors
    (from skiplist masking) by ignoring them in the MaxSim computation.
    
    MaxSim: S(Q, D) = Σ_i max_j (q_i · d_j)
    
    Args:
        query_embeddings: Query token embeddings (num_queries, query_len, dim)
        doc_embeddings: Document token embeddings (num_docs, doc_len, dim)
    
    Returns:
        Scores tensor (num_queries, num_docs)
    """
    # pylate's colbert_scores computes (num_queries, num_docs) MaxSim matrix
    # It handles zero vectors (skiplist) internally via the mask parameter
    # When no mask is provided, it still computes correctly for L2-normalized embeddings
    return colbert_scores(
        queries_embeddings=query_embeddings,
        documents_embeddings=doc_embeddings,
    )


def encode_texts(
    model: NumColBERT,
    texts: list[str],
    is_query: bool,
    device: torch.device,
) -> Tensor:
    """Encode texts using the model.
    
    Args:
        model: NumColBERT model
        texts: List of texts to encode
        is_query: Whether these are queries (applies gate) or documents
        device: Device to use
    
    Returns:
        Token embeddings (batch_size, seq_len, dim)
    """
    features: dict[str, Any] = model.tokenize(texts, is_query=is_query)
    features = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in features.items()}
    features["is_query"] = is_query
    
    with torch.no_grad():
        out = model(features)
    
    return out["token_embeddings"]


def main() -> None:
    parser = argparse.ArgumentParser(description="NumColBERT Inference Demo")
    parser.add_argument(
        "--model_path",
        type=str,
        help="Path to the trained NumColBERT checkpoint",
    )
    args = parser.parse_args()
    
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        print("Please provide a valid path to a trained NumColBERT checkpoint.")
        return
    
    print(f"Loading model from: {model_path}")
    
    # Load the trained model
    model = NumColBERT(
        model_name_or_path=str(model_path),
        enable_gate_head=True,  # Enable the Numerical Gate
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    print(f"Model loaded on device: {device}")
    print(f"Gate head enabled: {model.gate_head is not None}")
    
    # Example queries with numerical conditions
    queries = [
        "smartphones under 500 dollars",
        "laptops with RAM greater than 16GB",
        "apartments less than 2000 per month",
    ]
    
    # Example documents (some satisfy conditions, some don't)
    documents = [
        "iPhone 14 Pro - Price: $999, 6GB RAM, 128GB storage",
        "Samsung Galaxy A54 - Price: $449, 6GB RAM, 128GB storage",
        "MacBook Pro M3 - Price: $1999, 18GB RAM, 512GB storage",
        "Dell XPS 15 - Price: $1299, 32GB RAM, 1TB SSD",
        "Studio apartment in downtown - $1800/month, 450 sq ft",
        "Luxury penthouse - $5500/month, 2000 sq ft",
    ]
    
    print("\n=== Encoding Queries ===")
    query_embeddings = encode_texts(model, queries, is_query=True, device=device)
    print(f"Query embeddings shape: {tuple(query_embeddings.shape)}")
    
    print("\n=== Encoding Documents ===")
    doc_embeddings = encode_texts(model, documents, is_query=False, device=device)
    print(f"Document embeddings shape: {tuple(doc_embeddings.shape)}")
    
    print("\n=== Computing MaxSim Scores ===")
    scores = compute_maxsim(query_embeddings, doc_embeddings)
    
    print("\n=== Retrieval Results ===")
    for q_idx, query in enumerate(queries):
        print(f"\nQuery: {query}")
        doc_scores = scores[q_idx]
        ranked_indices = torch.argsort(doc_scores, descending=True)
        for rank, d_idx in enumerate(ranked_indices[:3], 1):
            print(f"  #{rank} (score: {doc_scores[d_idx]:.2f}): {documents[d_idx][:60]}...")
    
    print("\n=== Demo Complete ===")


if __name__ == "__main__":
    main()
