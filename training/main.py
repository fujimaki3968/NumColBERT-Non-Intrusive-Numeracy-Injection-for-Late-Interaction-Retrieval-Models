"""Hydra entrypoint to train NumColBERT (public snapshot).

Example (run from this repository's root directory):
    uv run python -m training.main training.num_epochs=1 training.batch_size=4
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

# Add the parent directory to sys.path so we can import models
_NUMCOLBERT_ROOT = Path(__file__).resolve().parents[1]
if str(_NUMCOLBERT_ROOT) not in sys.path:
    sys.path.insert(0, str(_NUMCOLBERT_ROOT))

import hydra
from hydra.utils import to_absolute_path
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
import torch

if TYPE_CHECKING:
    from datasets import Dataset as HFDataset
    from omegaconf import DictConfig
    from transformers.data.data_collator import DataCollator

from models.numcolbert import (
    NumColBERT,
    sanitize_sentence_transformers_config,
    _fix_checkpoint_config_if_needed,
)

from training.collator import NumColBERTCollator
from training.dataset import (
    MixedTripletDataset,
    build_numcolbert_dataset,
    build_numcolbert_multi_dataset,
    build_text_only_triplet_dataset,
)
from training.evaluator import NumColBERTEvaluator
from training.loss import NumColBERTLoss

logger = logging.getLogger(__name__)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:  # noqa: PLR0915, C901 - training orchestration needs statements
    """Run NumColBERT training.

    Args:
        cfg: Hydra configuration
    """
    logger.info("Starting NumColBERT training")
    logger.info("Config: %s", cfg)

    # Disable fp16 on MPS as it can cause NaN issues
    if torch.backends.mps.is_available() and cfg.training.fp16:
        cfg.training.fp16 = False

    # 1. Load dataset
    logger.info("Loading dataset...")
    # Resolve paths to absolute paths since Hydra changes the working directory
    jsonl_path = to_absolute_path(cfg.data.jsonl_path)
    logger.info("Training data path: %s", jsonl_path)

    loader_mode = cfg.data.get("loader_mode", "standard")
    if loader_mode == "multi_single_sample":
        multi_path = cfg.data.get("multi_jsonl_path") or jsonl_path
        if cfg.data.get("multi_jsonl_path"):
            multi_path = to_absolute_path(multi_path)
        numeric_dataset = build_numcolbert_multi_dataset(
            jsonl_path=multi_path,
            sampling_strategy=cfg.data.get("multi_sampling", {}).get("strategy", "random"),
            priority_fields=cfg.data.get("multi_sampling", {}).get("priority_fields", []),
            seed=cfg.data.get("multi_sampling", {}).get("seed", cfg.training.seed),
        )
    else:
        numeric_dataset = build_numcolbert_dataset(
            jsonl_path=jsonl_path,
            query_field=cfg.data.query_field,
            positive_field=cfg.data.positive_field,
            negative_field=cfg.data.negative_field,
            numeric_info_fields=dict(cfg.data.numeric_info_fields),
        )
    logger.info("Numeric dataset size: %d", len(numeric_dataset))

    # Evaluation dataset (optional)
    eval_dataset: HFDataset | None = None
    if cfg.data.eval_jsonl_path:
        eval_jsonl_path = to_absolute_path(cfg.data.eval_jsonl_path)
        logger.info("Loading eval dataset from: %s", eval_jsonl_path)
        if loader_mode == "multi_single_sample":
            eval_dataset = build_numcolbert_multi_dataset(
                jsonl_path=eval_jsonl_path,
                sampling_strategy=cfg.data.get("multi_sampling", {}).get("strategy", "random"),
                priority_fields=cfg.data.get("multi_sampling", {}).get("priority_fields", []),
                seed=cfg.data.get("multi_sampling", {}).get("seed", cfg.training.seed),
            )
        else:
            eval_dataset = build_numcolbert_dataset(
                jsonl_path=eval_jsonl_path,
                query_field=cfg.data.query_field,
                positive_field=cfg.data.positive_field,
                negative_field=cfg.data.negative_field,
                numeric_info_fields=dict(cfg.data.numeric_info_fields),
            )
        logger.info("Eval dataset size: %d", len(eval_dataset))
    elif hasattr(cfg.data, "eval_size") and cfg.data.eval_size > 0:
        # Split evaluation data from training data
        eval_size = min(cfg.data.eval_size, len(numeric_dataset) // 10)  # max 10%
        if eval_size > 0 and len(numeric_dataset) > eval_size:
            logger.info("Splitting %d samples for evaluation...", eval_size)
            split_dataset = numeric_dataset.train_test_split(test_size=eval_size, seed=cfg.training.seed)
            numeric_dataset = split_dataset["train"]
            eval_dataset = split_dataset["test"]
            logger.info(f"Training dataset size: {len(numeric_dataset)}")
            logger.info(f"Eval dataset size: {len(eval_dataset)}")

    # Training dataset (mixed mode support)
    train_dataset: HFDataset = numeric_dataset
    if cfg.data.get("mix_text_only", {}).get("enabled", False):
        logger.info("Loading text-only TSV...")
        text_dataset = build_text_only_triplet_dataset(tsv_path=cfg.data.mix_text_only.tsv_path)
        logger.info(f"Text-only dataset size: {len(text_dataset)}")
        max_train_samples = cfg.data.mix_text_only.get("max_train_samples")
        train_dataset = cast(
            "HFDataset",
            MixedTripletDataset(
                numeric_dataset=numeric_dataset,
                text_dataset=text_dataset,
                numeric_weight=cfg.data.mix_text_only.get("numeric_weight", 1.0),
                text_weight=cfg.data.mix_text_only.get("text_weight", 1.0),
                max_samples=max_train_samples,
                seed=cfg.training.seed,
            ),
        )
        logger.info(
            "Mixed mode: numeric_weight=%.2f, text_weight=%.2f, max_samples=%s",
            cfg.data.mix_text_only.get("numeric_weight", 1.0),
            cfg.data.mix_text_only.get("text_weight", 1.0),
            str(max_train_samples),
        )

    # 2. Initialize model
    logger.info("Initializing model...")
    model = NumColBERT(
        model_name_or_path=cfg.model.base_model_name_or_path,
        embedding_size=cfg.model.embedding_size,
        num_unit_classes=cfg.model.num_unit_classes,
        enable_prediction_heads=cfg.model.enable_prediction_heads,
        numeric_classifier_threshold=cfg.model.get("numeric_classifier_threshold", 0.5),
        enable_gate_head=cfg.model.get("enable_gate_head", True),
    )
    logger.info("Model: %s", type(model).__name__)
    logger.info("Gate head enabled: %s", model.gate_head is not None)
    logger.info("Prediction heads enabled: %s", model.enable_prediction_heads)

    # 3. Data collator
    logger.info("Initializing collator...")
    collator: DataCollator = cast(  # type: ignore
        "DataCollator",  # type: ignore
        NumColBERTCollator(
            tokenize_fn=model.tokenize,
            tokenizer=model[0].tokenizer,
        ),
    )

    # 4. Loss function
    logger.info("Initializing loss...")
    loss = NumColBERTLoss(
        model=model,
        temperature=cfg.loss.temperature,
        mini_batch_size=cfg.loss.mini_batch_size,
        enable_numeric_token_contrastive=cfg.loss.enable_numeric_token_contrastive,
        numeric_contrastive_weight=cfg.loss.numeric_contrastive_weight,
        numeric_contrastive_temperature=cfg.loss.numeric_contrastive_temperature,
        contrastive_mode=cfg.loss.contrastive_mode,
        numeric_tolerance=cfg.loss.numeric_tolerance,
        numeric_contrastive_mini_batch_size=cfg.loss.numeric_contrastive_mini_batch_size,
        separate_mode_weight_ratio=cfg.loss.separate_mode_weight_ratio,
        numeric_detection_weight=cfg.loss.numeric_detection_weight,
        unit_weight=cfg.loss.unit_weight,
        mantissa_weight=cfg.loss.mantissa_weight,
        exponent_weight=cfg.loss.exponent_weight,
        condition_weight=cfg.loss.condition_weight,
        enable_auxiliary_loss=cfg.loss.enable_auxiliary_loss,
    )
    if cfg.loss.enable_numeric_token_contrastive:
        logger.info(
            f"Numeric token contrastive learning: enabled (mode: {cfg.loss.contrastive_mode}, "
            f"scoring: MaxSim (fixed), weight: {cfg.loss.numeric_contrastive_weight})"
        )

    # 5. Evaluator (optional)
    evaluator = None
    if eval_dataset is not None:
        logger.info("Initializing evaluator...")
        evaluator = NumColBERTEvaluator(
            eval_dataset=eval_dataset,
            collator=collator,
            name="numcolbert_eval",
            batch_size=cfg.training.batch_size,
        )
        logger.info("Evaluator initialized")

    # 6. Training configuration
    logger.info("Building training configuration...")
    if cfg.training.max_steps is not None and cfg.training.max_steps > 0:
        logger.info(f"Setting max training steps: {cfg.training.max_steps} (num_epochs will be ignored)")
    training_args = SentenceTransformerTrainingArguments(
        output_dir=cfg.training.output_dir,
        num_train_epochs=cfg.training.num_epochs,
        max_steps=cfg.training.max_steps if cfg.training.max_steps else -1,
        per_device_train_batch_size=cfg.training.batch_size,
        per_device_eval_batch_size=cfg.training.batch_size,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        fp16=cfg.training.fp16,
        bf16=cfg.training.bf16,
        save_strategy=cfg.training.save_strategy,
        save_total_limit=cfg.training.save_total_limit,
        eval_strategy=cfg.training.eval_strategy if evaluator else "no",  # Run evaluation only when custom evaluator is used
        logging_steps=cfg.training.logging_steps,
        logging_first_step=cfg.training.logging_first_step,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        max_grad_norm=cfg.training.max_grad_norm,
        gradient_checkpointing=cfg.training.gradient_checkpointing,
        gradient_checkpointing_kwargs=dict(cfg.training.gradient_checkpointing_kwargs)
        if cfg.training.gradient_checkpointing
        else None,
        seed=cfg.training.seed,
        remove_unused_columns=False,  # Important: retain numeric_labels
        dataloader_drop_last=True,  # Avoid hangs from uneven batches in DDP environments
        run_name=cfg.training.run_name,
        report_to=cfg.training.report_to,
    )

    # 7. Trainer
    logger.info("Initializing trainer...")
    # In multi-GPU environments, eval_dataset must be None when using a custom evaluator
    # to avoid conflicts with HuggingFace's standard evaluation pipeline (prediction_step).
    # The custom evaluator holds the eval_dataset internally and runs its own evaluation loop.
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,  # type:ignore
        eval_dataset=None,  # Custom evaluator manages its own dataset
        loss=loss,
        data_collator=collator,
        evaluator=evaluator,
    )

    # 8. Run training
    logger.info("Starting training...")

    # Resume from checkpoint if resume_checkpoint_path is specified
    resume_cfg_path = None
    if hasattr(cfg.training, "resume_checkpoint_path") and cfg.training.resume_checkpoint_path:
        # Convert to absolute path regardless of Hydra execution directory
        resume_cfg_path = to_absolute_path(cfg.training.resume_checkpoint_path)
        resume_path = Path(resume_cfg_path)
        # Strict existence check (exit on error)
        if not resume_path.exists():
            logger.error(f"Specified checkpoint path does not exist: {resume_cfg_path}")
            sys.exit(1)
        logger.info(f"Resuming from checkpoint: {resume_cfg_path}")
        # Remove invalid similarity_fn_name from checkpoint's config.json and config_sentence_transformers.json
        _fix_checkpoint_config_if_needed(resume_cfg_path)
        sanitize_sentence_transformers_config(resume_cfg_path)
        trainer.train(resume_from_checkpoint=str(resume_cfg_path))
    else:
        trainer.train()

    # 9. Save model
    final_model_path = f"{cfg.training.output_dir}/final_model"
    logger.info(f"Saving model: {final_model_path}")
    trainer.save_model(final_model_path)
    # Remove invalid similarity_fn_name from saved model's config_sentence_transformers.json
    sanitize_sentence_transformers_config(final_model_path)

    logger.info("Training complete")


if __name__ == "__main__":
    main()
