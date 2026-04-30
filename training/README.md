# NumColBERT Training

This directory contains the training pipeline for NumColBERT, a ColBERT variant that enhances numerical sensitivity through a gating mechanism and multi-task learning objectives.

## Overview

NumColBERT training uses a multi-task learning framework that combines four complementary objectives:

1. **Retrieval Loss** ($\mathcal{L}_{\text{ret}}$): Standard ColBERT ranking objective using in-batch cross-entropy loss based on MaxSim scores.

2. **Numerical Contrastive Loss** ($\mathcal{L}_{\text{cont}}$): Explicitly shapes the embedding space so that documents satisfying numerical conditions are closer to the query than those violating them.

3. **Detection Loss** ($\mathcal{L}_{\text{det}}$): Trains the numerical token detector ($P_{\text{num}}$) to accurately identify numerical expressions using binary cross-entropy.

4. **Numerical Property Prediction Loss** ($\mathcal{L}_{\text{prop}}$): Regularizes the encoder by predicting numerical properties:
   - Unit classification (cross-entropy)
   - Mantissa prediction (MSE)
   - Exponent prediction (MSE)
   - Comparison operator prediction (cross-entropy for =, >, <)

The final training objective:
```
L = L_ret + λ_cont·L_cont + λ_det·L_det + λ_prop·L_prop
```

## Quick Start

```bash
# Install dependencies
uv sync

# Run training with default config
uv run python -m training.main \
    data.jsonl_path=/path/to/triplets.jsonl

# Run training with custom parameters
uv run python -m training.main \
    training.num_epochs=5 \
    training.batch_size=8 \
    data.jsonl_path=/path/to/triplets.jsonl
```

## Directory Structure

```
training/
├── main.py                     # Hydra entrypoint
├── loss.py                     # NumColBERTLoss (composite loss)
├── numeric_token_contrastive_loss.py  # Numerical contrastive loss
├── collator.py                 # NumColBERTCollator (batch tokenization)
├── dataset.py                  # Dataset loading utilities
├── evaluator.py                # NumColBERTEvaluator
└── conf/                       # Hydra configuration
    ├── config.yaml             # Root config
    ├── data/default.yaml       # Data settings
    ├── model/default.yaml      # Model settings
    ├── training/default.yaml   # Training hyperparameters
    └── loss/default.yaml       # Loss function settings
```

## Data Format

Training data should be in JSONL format with the following structure:

```json
{
  "query": "Find SSDs with capacity over 500 GB",
  "positive": "Samsung 870 EVO 1TB SATA III SSD",
  "negative": "Kingston A400 240GB SSD",
  "query_numerical_info": [
    {
      "start": 28,
      "end": 34,
      "value": 500.0,
      "mantissa": 5.0,
      "exponent": 2,
      "unit": "GB",
      "condition": "greater_than"
    }
  ],
  "positive_numerical_info": [...],
  "negative_numerical_info": [...]
}
```

### Numerical Info Fields

Each numerical annotation contains:
- `start`, `end`: Character offsets in the text
- `value`: Parsed numerical value
- `mantissa`, `exponent`: Scientific notation components (value = mantissa × 10^exponent)
- `unit`: Unit string (e.g., "GB", "USD", "%")
- `condition`: Comparison operator ("equal", "greater_than", "less_than")

## Configuration

### Loss Settings (`conf/loss/default.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temperature` | 0.02 | Temperature for retrieval contrastive loss |
| `enable_numeric_token_contrastive` | true | Enable numerical contrastive loss |
| `numeric_contrastive_weight` | 1.0 | Weight for $\mathcal{L}_{\text{cont}}$ |
| `numeric_contrastive_temperature` | 0.02 | Temperature for numerical contrastive loss |
| `contrastive_mode` | "joint" | Positive set strategy (see below) |
| `numeric_tolerance` | 0.1 | Relative tolerance for equality (10%) |
| `numeric_detection_weight` | 0.05 | Weight for $\mathcal{L}_{\text{det}}$ |
| `unit_weight` | 0.05 | Weight for unit prediction loss |
| `mantissa_weight` | 0.05 | Weight for mantissa prediction loss |
| `exponent_weight` | 0.05 | Weight for exponent prediction loss |
| `condition_weight` | 0.05 | Weight for condition prediction loss |

### Contrastive Modes

The `contrastive_mode` parameter controls how positive sets are constructed for numerical contrastive learning:

- **`joint`**: A document is positive only if both unit compatibility AND numerical satisfaction hold.
- **`separate`**: Unit and numeric criteria are applied as independent contrastive objectives.
- **`numeric_only`**: Consider only whether the numerical condition is satisfied.
- **`unit_only`**: Consider only unit matching.

### Training Settings (`conf/training/default.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_epochs` | 10 | Number of training epochs |
| `batch_size` | 16 | Batch size per device |
| `learning_rate` | 2e-5 | Learning rate |
| `warmup_ratio` | 0.1 | Warmup ratio |
| `fp16` | true | Use mixed precision (auto-disabled on MPS) |
| `output_dir` | ./outputs/numcolbert | Output directory |
| `save_strategy` | epoch | Checkpoint save strategy |

### Model Settings (`conf/model/default.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_model_name_or_path` | colbert-ir/colbertv2.0 | Base ColBERT model |
| `embedding_size` | 128 | ColBERT embedding dimension |
| `num_unit_classes` | 1000 | Number of unit classes |
| `enable_prediction_heads` | true | Enable auxiliary prediction heads |
| `enable_gate_head` | true | Enable numerical gate |
| `numeric_classifier_threshold` | 0.5 | Threshold τ for $P_{\text{num}}$ |

## Architecture

```
Query: "SSDs over 500 GB"
         ↓
    [BERT Encoder]
         ↓
    [Projection Layer] → d-dimensional embeddings
         ↓
    [Numerical Token Detector] ← P_num identifies "500" as numeric
         ↓
    [L2 Normalization]
         ↓
    [Numerical Gate] ← g_i = |Q| × σ(MLP(q_i)) amplifies numeric tokens
         ↓
    Gated query embeddings for MaxSim scoring
```

The **Numerical Gate** learns to amplify tokens carrying critical numerical constraints while preserving the standard ColBERT scoring:

```
S(Q, D) = Σ max(q̃_i · d_j)
```

where `q̃_i = g_i · q_i` for numeric tokens and `q̃_i = q_i` otherwise.

## Output

After training, the model is saved to `{output_dir}/final_model/` with:
- Model weights (`.safetensors`)
- Tokenizer files
- `modules.json` for SentenceTransformers loading
- Configuration files

## Example Commands

```bash
# Full training with all losses
uv run python -m training.main \
    training.num_epochs=10 \
    training.batch_size=16 \
    loss.enable_numeric_token_contrastive=true \
    loss.enable_auxiliary_loss=true \
    data.jsonl_path=/path/to/data.jsonl

# Training with retrieval loss only (ablation)
uv run python -m training.main \
    loss.enable_numeric_token_contrastive=false \
    loss.enable_auxiliary_loss=false \
    data.jsonl_path=/path/to/data.jsonl

# Resume from checkpoint
uv run python -m training.main \
    training.resume_checkpoint_path=./outputs/numcolbert/checkpoint-1000 \
    data.jsonl_path=/path/to/data.jsonl
```

## References

For more details on the methodology, see the paper:
- Section 3.3: Proposed Method (Numerical Token Detector, Numerical Gate)
- Section 3.4: Training Objectives (L_ret, L_cont, L_det, L_prop)
