# NumColBERT: Non-Intrusive Numeracy Injection for Late-Interaction Retrieval Models

This repository contains the implementation of NumColBERT, a method that enhances ColBERT for numerically conditioned retrieval while preserving the original Late Interaction mechanism.

## Key Features

- **Numerical Token Detector**: Binary classifier (P_num) to identify numeric tokens with threshold τ (default: 0.5)
- **Numerical Gate**: g_i = |Q| × σ(MLP(q_i)) applied only to numeric tokens on query side
- **Standard MaxSim Scoring**: Document index is identical to standard ColBERT, enabling full ecosystem compatibility

## Architecture

```
Query: "smartphones under 500 dollars"
         ↓
    [BERT Encoder]
         ↓
    [Projection Layer]
         ↓
    [Numeric Token Detection]  ← P_num identifies "500" as numeric
         ↓
    [L2 Normalization]
         ↓
    [Numerical Gate]  ← g_i = |Q| × σ(MLP(q_i)) amplifies "500"
         ↓
    MaxSim with document embeddings
```

## Layout

- `models/`: Core model implementation
  - `numcolbert.py`: NumColBERT and GateHead
  - `numeric_token_classifier.py`: NumericTokenClassifier for P_num
  - `condition_head.py`, `unit_head.py`, `value_head.py`: Prediction heads for training
- `training/`: Hydra-based training pipeline
- `scripts/`: Runnable scripts for testing and inference

## Quick Start

### Load a Trained Model

```python
from models import NumColBERT

# Load from a trained checkpoint
model = NumColBERT(
    model_name_or_path="path/to/checkpoint/final_model",
    enable_gate_head=True,
)
model.eval()

# Encode queries (with numerical gate)
queries = ["products under 500 dollars"]
query_features = model.tokenize(queries, is_query=True)
query_features["is_query"] = True
query_embeddings = model(query_features)["token_embeddings"]

# Encode documents (standard ColBERT)
docs = ["iPhone 14 Pro - Price: $999"]
doc_features = model.tokenize(docs, is_query=False)
doc_features["is_query"] = False
doc_embeddings = model(doc_features)["token_embeddings"]
```

### Inference Demo

Run from this repository's root directory:

```bash
uv run python -m scripts.inference_demo --model_path /path/to/checkpoint
```

### Smoke Test

```bash
uv run python -m scripts.smoke_test
```

## Training

See `training/README.md` for training instructions. The model is trained with:
- Retrieval loss (standard ColBERT)
- Numerical contrastive loss
- Detection loss for P_num
- Property prediction loss (unit, mantissa, exponent, condition)

## Benchmark Evaluation

`scripts/benchmark_eval.py` evaluates a trained checkpoint on the FinQuant or
MedQuant benchmark. It encodes the entire collection with the released
`NumColBERT` model class (or PyLate's stock `ColBERT` for the fine-tuned
baseline), runs an exhaustive MaxSim search, and writes a per-query CSV with
`nDCG@{10,100}`, `R@{10,100}`, `RR@{10,100}`, `P@10` (computed via
`ir_measures`).

```bash
uv run python -m scripts.benchmark_eval \
    --model-type numcolbert \
    --model-path /path/to/checkpoint \
    --benchmark-dir /path/to/Benchmarks/FinQuant \
    --output-csv per_query.csv
```

The benchmark directory must contain `queries.tsv`, `collection.csv`, and a
relevance JSON (default `qrel_compelete.json`, override with `--qrel-file`).

For the ColBERT baseline pass `--model-type colbert`. The script also accepts
`--top-k`, `--device`, `--doc-batch-size`, `--query-batch-size`, and
`--limit-queries` for sanity checks.

## Paper Reference

NumColBERT introduces:
1. **Numerical Token Detector** (P_num): Two-layer MLP with sigmoid, threshold τ = 0.5
2. **Numerical Gate**: g_i = |Q| × σ(MLP(q_i)) ∈ (0, |Q|) for query numeric tokens
3. **Multi-task Training**: L_ret + λ_cont × L_cont + λ_det × L_det + λ_prop × L_prop
