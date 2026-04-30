"""NumColBERT: PyLate ColBERT with numeric token transformation.

This module implements NumColBERT, a ColBERT variant that:
1. Learns numeric token detection from dataset labels during training
2. Uses NumericTokenClassifier predictions during inference
3. Applies configurable transforms to numeric token embeddings before L2 normalization
4. Maintains gradient flow through numeric transformations
5. Does NOT insert [NUM] tokens (standard ColBERT tokenization)

Design:
- Inherits from PyLate ColBERT for standard forward logic
- Copies and modifies forward method to insert transform before L2 normalization
- Uses DeepQuant-style numeric heads (NumericTokenClassifier, MantissaHead, ExponentHead, UnitHead)
- Empty GateHead implementation for future extension
- Dual mode: numeric_labels argument switches between ground truth (training) and prediction (inference)

Key differences from DeepQuantColBERT:
- No quantity scoring or comparison operators
- Focus on numeric token transformation only
- Simplified architecture for ablation studies

Key differences from NumColBERTSimple:
- No [NUM] token insertion
- Dataset-based learning instead of rule-based detection
- Compatible with standard ColBERT pipelines

Note: This model was previously named NumColBERTv3 in the codebase.
      NumColBERT is the official name used in the paper.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

try:
    from pylate.models.colbert import ColBERT
except Exception as e:  # pragma: no cover
    raise RuntimeError("pylate.models.colbert.ColBERT is required") from e

try:
    from safetensors.torch import load_model as load_safetensors_model
    from safetensors.torch import save_model as save_safetensors_model
except ImportError:  # pragma: no cover
    load_safetensors_model = None
    save_safetensors_model = None

from .condition_head import ConditionHead
from .numeric_token_classifier import NumericTokenClassifier
from .unit_head import UnitHead
from .utils import build_char_spans_from_info
from .value_head import ExponentHead, MantissaHead
from torch.nn import functional as F

logger = logging.getLogger(__name__)


class GateHead(nn.Module):
    """Token-level gate head for NumColBERT.

    Implements the paper formula: g_i = |Q| * σ(MLP(q_i)) ∈ (0, |Q|)

    The gate amplifies numerical token embeddings based on query length,
    allowing numerical conditions to exert proportionally larger effects
    on the MaxSim ranking score.

    Architecture:
        hidden_dim -> hidden_dim//2 (ReLU, Dropout) -> 1 (Sigmoid) -> * query_length
    """

    def __init__(
        self,
        input_dim: int,
        dropout: float = 0.1,
        # Legacy parameters for checkpoint compatibility (ignored at runtime)
        gate_min: float = 0.5,  # noqa: ARG002
        gate_max: float = 2.0,  # noqa: ARG002
        enable_length_adjustment: bool = True,  # noqa: ARG002
        gate_length_mode: str = "legacy",  # noqa: ARG002
    ) -> None:
        """Initialize gate network.

        Args:
            input_dim: Input dimension (typically backbone hidden dimension, e.g., 768)
            dropout: Dropout rate (default: 0.1)
            gate_min: (Legacy, ignored) Kept for checkpoint compatibility
            gate_max: (Legacy, ignored) Kept for checkpoint compatibility
            enable_length_adjustment: (Legacy, ignored) Always uses query length scaling
            gate_length_mode: (Legacy, ignored) Always uses paper formula
        """
        super().__init__()
        self.input_dim = input_dim
        self.dropout = dropout

        # MLP: input_dim -> input_dim//2 -> 1
        hidden_dim = max(1, input_dim // 2)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Xavier uniform initialization
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:  # type: ignore[override]
        """Pass-through for SentenceTransformer compatibility."""
        return features

    def compute_gate_values(
        self,
        hidden_states: Tensor,
        query_length: Tensor,
    ) -> Tensor:
        """Compute token-level gate values: g_i = |Q| * σ(MLP(q_i)).

        Args:
            hidden_states: Token hidden states (B, L, D)
            query_length: Query length tensor (B,) from attention_mask.sum(dim=1)

        Returns:
            Gate values (B, L) in range (0, |Q|) per sample
        """
        # Compute logits: (B, L, D) -> (B, L, 1)
        logits = self.mlp(hidden_states)

        # Apply sigmoid: [0, 1] -> squeeze to (B, L)
        sigmoid_values = torch.sigmoid(logits).squeeze(-1)

        # Scale by query length: g_i = |Q| * σ(MLP(q_i))
        qlen = query_length.float().clamp_min(1.0)
        gate_values = sigmoid_values * qlen.unsqueeze(-1)  # (B, L)

        return gate_values

    def get_config_dict(self) -> dict[str, Any]:
        """Serialize configuration for checkpoint saves."""
        return {
            "input_dim": self.input_dim,
            "dropout": self.dropout,
        }

    def save(self, output_path: str, safe_serialization: bool = True) -> None:
        """Persist gate parameters and configuration."""
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        config_path = output_dir / "config.json"
        config_path.write_text(
            json.dumps(self.get_config_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if safe_serialization and save_safetensors_model is not None:
            save_safetensors_model(self, str(output_dir / "model.safetensors"))
        else:
            torch.save(self.state_dict(), str(output_dir / "pytorch_model.bin"))

    @classmethod
    def load(cls, input_path: str) -> GateHead:
        """Load gate configuration and weights."""
        input_dir = Path(input_path)

        config_path = input_dir / "config.json"
        with config_path.open(encoding="utf-8") as f:
            config = json.load(f)

        # Extract only required params (ignore legacy fields from old checkpoints)
        model = cls(
            input_dim=config["input_dim"],
            dropout=config.get("dropout", 0.1),
        )

        safetensors_path = input_dir / "model.safetensors"
        if safetensors_path.exists() and load_safetensors_model is not None:
            load_safetensors_model(model, str(safetensors_path))
        else:
            pytorch_path = input_dir / "pytorch_model.bin"
            state_dict = torch.load(str(pytorch_path), map_location=torch.device("cpu"), weights_only=True)
            model.load_state_dict(state_dict)

        return model


class NumColBERT(ColBERT):
    """NumColBERT: ColBERT with Numerical Gate for numerical condition queries.

    This model implements NumColBERT from the paper, which enhances ColBERT with:
    1. Numerical Token Detector (P_num): Binary classifier to identify numeric tokens
    2. Numerical Gate: g_i = |Q| * σ(MLP(q_i)) applied to numeric tokens on query side
    3. Standard MaxSim scoring with gated query embeddings

    The key insight is that rather than computing a separate numerical score,
    we redistribute influence within the existing MaxSim aggregation so that
    numerical conditions contribute more decisively to the final ranking.

    Architecture:
    - Standard ColBERT tokenization (no [NUM] tokens)
    - NumericTokenClassifier: Detects numeric tokens with threshold τ (default: 0.5)
    - GateHead: Computes g_i = |Q| * σ(MLP(q_i)) for numeric tokens
    - Prediction heads (training only): UnitHead, MantissaHead, ExponentHead, ConditionHead

    Forward flow:
    1. Tokenize input (standard ColBERT)
    2. BERT encoding (captured via hook)
    3. Projection layer (backbone → colbert_dim)
    4. Get numeric mask (from labels in training, from classifier in inference)
    5. Apply gate to numeric tokens: g_i * q_i (query only)
    6. L2 normalization
    7. Apply skiplist (standard ColBERT)
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        tokenizer_kwargs: dict | None = None,
        embedding_size: int | None = None,
        hidden_dim: int | None = None,
        num_unit_classes: int | None = None,
        enable_prediction_heads: bool = False,
        numeric_classifier_threshold: float = 0.5,
        enable_gate_head: bool = True,
    ) -> None:
        """Initialize NumColBERT model.

        Args:
            model_name_or_path: Base encoder checkpoint or pretrained model
            tokenizer_kwargs: Extra kwargs for tokenizer
            embedding_size: Projection output dimension (default: 128)
            hidden_dim: Backbone hidden dimension (auto-detected if None)
            num_unit_classes: Number of unit classes for UnitHead (required if enable_prediction_heads=True)
            enable_prediction_heads: Whether to enable prediction heads for training
            enable_gate_head: Whether to enable the Numerical Gate (default: True)
        """
        self._init_num_unit_classes = num_unit_classes
        self._init_enable_prediction_heads = enable_prediction_heads
        self._init_hidden_dim = hidden_dim
        self._init_enable_gate_head = enable_gate_head
        self._init_embedding_size = embedding_size
        self._init_model_name_or_path = model_name_or_path
        self.numeric_classifier_threshold = numeric_classifier_threshold

        super().__init__(
            model_name_or_path=model_name_or_path,
            tokenizer_kwargs=tokenizer_kwargs,
            embedding_size=embedding_size,
        )

        # Get backbone hidden dimension
        backbone_module = self._first_module()
        if self._init_hidden_dim is None:
            self._init_hidden_dim = int(
                getattr(backbone_module, "get_word_embedding_dimension", lambda: self._init_embedding_size or 768)()
            )
        self.backbone_hidden_dim = self._init_hidden_dim
        self.projection_dim = self._init_embedding_size or 128

        # Setup numeric modules (checks for checkpoint-loaded modules AFTER super().__init__())
        self._setup_numeric_modules()

        # Register hook to capture hidden states from BERT before projection
        self._hidden_hook_handle = backbone_module.register_forward_hook(self._capture_hidden_states)

    def _setup_numeric_modules(self) -> None:
        """Setup numeric modules after super().__init__() completes.

        This method checks if modules were loaded from a checkpoint by SentenceTransformer.
        If modules exist, they are reused; otherwise new modules are created.
        """
        # Check if this is a checkpoint load by looking for modules.json
        checkpoint_path = (
            Path(self._init_model_name_or_path)
            if hasattr(self, "_init_model_name_or_path") and isinstance(self._init_model_name_or_path, str)
            else None
        )
        modules_json_path = checkpoint_path / "modules.json" if checkpoint_path and checkpoint_path.is_dir() else None

        # Try to load custom modules from checkpoint
        if modules_json_path and modules_json_path.exists() and checkpoint_path is not None:
            logger.info(f"[CHECKPOINT] Loading custom modules from {modules_json_path}")
            loaded_modules = self._load_custom_modules_from_checkpoint(checkpoint_path)

            if loaded_modules:
                logger.info(
                    f"[CHECKPOINT] Successfully loaded {len(loaded_modules)} custom modules: {list(loaded_modules.keys())}"
                )

                # Check if gate_head should be disabled
                checkpoint_has_gate_head = "gate_head" in loaded_modules
                if checkpoint_has_gate_head and not self._init_enable_gate_head:
                    logger.warning(
                        "[CHECKPOINT WARNING] Gate head found in checkpoint but enable_gate_head=False. "
                        "Gate head will be DISABLED."
                    )
                    del loaded_modules["gate_head"]

                # Set loaded modules as attributes
                for name, module in loaded_modules.items():
                    setattr(self, name, module)

                # Auto-detect enable_prediction_heads
                self.enable_prediction_heads = all(
                    name in loaded_modules for name in ["unit_head", "mantissa_head", "exponent_head"]
                )

                # Set gate_head to None if not loaded
                if not checkpoint_has_gate_head or not self._init_enable_gate_head:
                    self.gate_head = None

                logger.info(f"[CHECKPOINT] Prediction heads enabled: {self.enable_prediction_heads}")
                logger.info(f"[CHECKPOINT] Gate head enabled: {self.gate_head is not None}")
                return

        # If no checkpoint or loading failed, create new modules
        logger.info("[NEW] Creating new NumColBERT model (no checkpoint found)")

        # Numeric token classifier (operates on backbone hidden states)
        self.numeric_classifier = NumericTokenClassifier(
            hidden_dim=self.backbone_hidden_dim,
            num_classes=2,
            dropout=0.1,
        )

        # Prediction heads (training only)
        self.enable_prediction_heads = self._init_enable_prediction_heads
        if self.enable_prediction_heads:
            if self._init_num_unit_classes is None:
                raise ValueError("num_unit_classes must be specified when enable_prediction_heads=True")
            self.unit_head = UnitHead(
                hidden_dim=self.backbone_hidden_dim, num_classes=self._init_num_unit_classes, dropout=0.1
            )
            self.mantissa_head = MantissaHead(hidden_dim=self.backbone_hidden_dim, dropout=0.1)
            self.exponent_head = ExponentHead(hidden_dim=self.backbone_hidden_dim, dropout=0.1)
            self.condition_head = ConditionHead(
                hidden_dim=self.backbone_hidden_dim,
                num_classes=4,
                dropout=0.1,
            )
        else:
            self.unit_head = None
            self.mantissa_head = None
            self.exponent_head = None
            self.condition_head = None

        # GateHead for numeric token emphasis: g_i = |Q| * σ(MLP(q_i))
        if self._init_enable_gate_head:
            self.gate_head = GateHead(
                input_dim=self.backbone_hidden_dim,
                dropout=0.1,
            )
            logger.info("[NEW] Created GateHead: g_i = |Q| * σ(MLP(q_i))")
        else:
            self.gate_head = None
            logger.info("[NEW] GateHead disabled")

    def _load_custom_modules_from_checkpoint(self, checkpoint_path: Path) -> dict[str, nn.Module]:
        """Load custom modules (numeric_classifier, heads) from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint directory

        Returns:
            Dictionary mapping module names to loaded modules
        """
        modules_json_path = checkpoint_path / "modules.json"
        if not modules_json_path.exists():
            return {}

        with modules_json_path.open() as f:
            modules_config = json.load(f)

        loaded_modules = {}

        # Define which modules to load and their expected classes
        module_loaders = {
            "numeric_classifier": NumericTokenClassifier,
            "unit_head": UnitHead,
            "mantissa_head": MantissaHead,  # Aliased to ValueHead
            "exponent_head": ExponentHead,  # Aliased to ValueHead
            "gate_head": GateHead,
            "condition_head": ConditionHead,
        }

        for module_info in modules_config:
            module_name = module_info.get("name")
            module_path = module_info.get("path")

            if module_name in module_loaders:
                module_dir = checkpoint_path / module_path
                if module_dir.exists():
                    try:
                        loader_class = module_loaders[module_name]
                        module = loader_class.load(str(module_dir))
                        loaded_modules[module_name] = module
                        logger.info(f"[CHECKPOINT] Loaded {module_name} from {module_path}")
                    except (OSError, RuntimeError, ValueError) as e:
                        logger.warning(f"[CHECKPOINT] Failed to load {module_name}: {e}")

        return loaded_modules

    def _capture_hidden_states(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: dict[str, Tensor],
    ) -> None:
        """Forward hook to capture BERT hidden states before projection.

        This hook captures the BERT output (backbone hidden states) before the
        projection layer. These hidden states are used for:
        - NumericTokenClassifier: Detecting numeric tokens
        - Prediction heads: Predicting mantissa, exponent, unit

        Args:
            _module: Module that triggered the hook (backbone transformer)
            _inputs: Input tensors to the module (unused)
            output: Output dictionary from the module
        """
        if not isinstance(output, dict):
            return
        token_embeddings = output.get("token_embeddings")
        if not isinstance(token_embeddings, Tensor):
            return
        # Capture all token hidden states (B, L, backbone_hidden_dim)
        # Keep gradient flow enabled for training (DDP requires connected computation graph)
        output["hidden_token_embeddings"] = token_embeddings
        # Also capture CLS for potential future use
        output["hidden_cls"] = token_embeddings[:, 0, :]

    def tokenize(
        self,
        texts: list[str] | list[dict] | list[tuple[str, str]] | str,
        is_query: bool = True,
        pad_document: bool = False,
    ) -> dict[str, Tensor]:
        """Tokenize texts (standard ColBERT, no NumSlot insertion).

        Args:
            texts: Input texts (string or list of strings)
            is_query: Whether these are queries (affects prefix)
            pad_document: Whether to pad documents to max length

        Returns:
            Tokenized features dict with input_ids, attention_mask, etc.
        """
        # Convert str to list for super().tokenize
        if isinstance(texts, str):
            texts_list: list[str] | list[dict[str, Any]] | list[tuple[str, str]] = [texts]
        else:
            texts_list = texts
        try:
            return super().tokenize(texts_list, is_query=is_query, pad_document=pad_document)
        except TypeError:
            # Older PyLate ColBERT.tokenize does not accept pad_document
            return super().tokenize(texts_list, is_query=is_query)

    def _get_numeric_mask(
        self,
        features: dict[str, Any],
        hidden_token_embeddings: Tensor,
    ) -> Tensor:
        """Get numeric token mask from labels or classifier.

        This method implements dual-mode numeric token detection:
        1. Training mode (numeric_labels provided): Use ground truth labels from dataset
        2. Inference mode (numeric_labels not provided): Use NumericTokenClassifier predictions

        Args:
            features: Feature dictionary that may contain numeric_labels
            hidden_token_embeddings: BERT hidden states (B, L, backbone_hidden_dim)

        Returns:
            Boolean mask (B, L) where True indicates numeric tokens
        """
        # Check if ground truth labels are provided (training mode)
        numeric_labels = features.get("numeric_labels")
        if numeric_labels is not None:
            # Convert integer labels to boolean mask
            # Expected format: 1=numeric, 0=non-numeric, -1=padding
            # Return True for numeric tokens (label==1)
            return numeric_labels == 1

        # Inference mode: Use classifier prediction
        # Prefer cached classifier output (computed in forward) to avoid multiple passes
        cached_classifier_output = features.get("numeric_classifier_output")
        attention_mask = features.get("attention_mask")
        if cached_classifier_output is not None:
            try:
                logits = cached_classifier_output["logits"]  # type: ignore[index]
                probs = torch.softmax(logits, dim=-1)
                threshold = 0.5
                numeric_mask = probs[..., 1] >= threshold  # (B, L)
                return numeric_mask & attention_mask.bool() if attention_mask is not None else numeric_mask
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to use cached numeric_classifier_output: %s", exc)

        # Fallback: run classifier once
        attention_mask = features.get("attention_mask")
        return self.numeric_classifier.predict_numeric_mask(
            hidden_token_embeddings,
            attention_mask,
            threshold=0.5,
        )

    def _apply_numeric_gate(
        self,
        embeddings: Tensor,
        numeric_mask: Tensor,
        gate_values: Tensor | None = None,
    ) -> Tensor:
        """Apply gate values to numeric token embeddings.

        Gate formula from paper: g_i = |Q| * σ(MLP(q_i))
        Applied only to numeric tokens identified by numeric_mask.

        Args:
            embeddings: Token embeddings (B, L, D)
            numeric_mask: Boolean mask (B, L) indicating numeric tokens
            gate_values: Gate values (B, L) computed by GateHead

        Returns:
            Gated embeddings (B, L, D) where numeric tokens are scaled by gate values
        """
        if gate_values is None or self.gate_head is None:
            return embeddings

        # Apply gate only to numeric tokens
        gate_mask = numeric_mask.unsqueeze(-1).float()  # (B, L, 1)
        gate_expanded = gate_values.unsqueeze(-1)  # (B, L, 1)
        gate_multiplier = torch.where(
            gate_mask.bool(),
            gate_expanded,
            torch.ones_like(gate_expanded),
        )
        return embeddings * gate_multiplier

    def _pool_numeric_for_heads(self, hidden_token_embeddings: Tensor, numeric_mask: Tensor) -> Tensor:
        """Pool numeric token embeddings for prediction heads.

        Args:
            hidden_token_embeddings: BERT hidden states (B, L, D)
            numeric_mask: Boolean mask indicating numeric tokens (B, L)

        Returns:
            Pooled embeddings (B, 1, D) for head input
        """
        # Mask out non-numeric tokens
        numeric_hidden = hidden_token_embeddings * numeric_mask.unsqueeze(-1).float()  # (B, L, D)

        # Count numeric tokens per sample
        numeric_counts = numeric_mask.sum(dim=1).clamp(min=1)  # (B,)

        # Mean pooling
        pooled = numeric_hidden.sum(dim=1) / numeric_counts.unsqueeze(-1)  # (B, D)

        # Add slot dimension for heads
        return pooled.unsqueeze(1)  # (B, 1, D)

    def forward(self, input: dict[str, Any], **kwargs: object) -> dict[str, Any]:  # noqa: ARG002, A002, C901, PLR0912
        """Forward pass with numeric token transformation.

        This method is copied from PyLate ColBERT and modified to insert numeric
        token transformation before L2 normalization. The original PyLate logic
        is preserved except for the insertion point.

        Forward flow:
        1. [ORIGINAL] Call parent modules sequentially (BERT → projection)
        2. [ORIGINAL] Extract token embeddings from output
        3. [MODIFICATION] Get numeric mask (from labels or classifier)
        4. [MODIFICATION] Apply numeric transform to masked embeddings
        5. [ORIGINAL] L2 normalize all embeddings
        6. [ORIGINAL] Apply skiplist mask

        Args:
            input: Input feature dict with:
                - input_ids: Token IDs (B, L)
                - attention_mask: Attention mask (B, L)
                - numeric_labels (optional): Ground truth numeric labels (B, L)
                    Format: 1=numeric, 0=non-numeric, -1=padding
            **kwargs: Additional arguments (ignored)

        Returns:
            Output feature dict with:
                - token_embeddings: Final ColBERT embeddings (B, L, D)
                - attention_mask: Preserved attention mask
                - hidden_token_embeddings: BERT hidden states (captured by hook)
                - hidden_cls: CLS hidden state (captured by hook)
                - numeric_predictions (optional): Dict of prediction head outputs
        """
        features: dict[str, Any] = input
        # ========== ORIGINAL PyLate ColBERT logic: Call modules sequentially ==========
        # This calls: [0] Transformer (BERT) → [1] Dense (projection)
        # The hook captures hidden states during [0] Transformer
        for module in self:
            features = module(features)

        # ========== ORIGINAL PyLate ColBERT logic: Extract embeddings ==========
        token_embeddings = features["token_embeddings"]  # (B, L, projection_dim)

        # ========== MODIFICATION: Get numeric mask and apply transform ==========
        # This is the key difference from standard ColBERT
        hidden_token_embeddings = features.get("hidden_token_embeddings")

        # Initialize numeric_mask to ensure it's always defined
        numeric_mask = torch.zeros_like(features["attention_mask"], dtype=torch.bool)

        if hidden_token_embeddings is not None:
            # Get mask (from labels during training, from classifier during inference)
            # Note: _get_numeric_mask logic might call classifier if labels are missing.
            # We want to ensure classifier is called ONCE and result stored if supervision is needed.

            # Compute numeric classifier logits ALWAYS if supervised training is intended
            # This ensures parameters participate in DDP graph
            if self.numeric_classifier is not None:
                # Store full output (logits, probs, predicted)
                classifier_output = self.numeric_classifier(hidden_token_embeddings)
                features["numeric_classifier_output"] = classifier_output

            numeric_mask = self._get_numeric_mask(features, hidden_token_embeddings)

            # ========== NEW: Compute auxiliary predictions inside forward (DDP fix) ==========
            if self.enable_prediction_heads:
                # Pool embeddings for heads
                pooled_numeric = self._pool_numeric_for_heads(hidden_token_embeddings, numeric_mask)  # (B, 1, D)

                predictions = {}

                # Execute UnitHead
                if self.unit_head is not None:
                    predictions["unit"] = self.unit_head(pooled_numeric)

                # Execute MantissaHead
                if self.mantissa_head is not None:
                    predictions["mantissa"] = self.mantissa_head(pooled_numeric)

                # Execute ExponentHead
                if self.exponent_head is not None:
                    predictions["exponent"] = self.exponent_head(pooled_numeric)

                # Execute ConditionHead (only for queries)
                is_query_value = features.get("is_query", True)
                is_query = is_query_value if isinstance(is_query_value, bool) else True

                if hasattr(self, "condition_head") and is_query and self.condition_head is not None:
                    predictions["condition"] = self.condition_head(pooled_numeric)

                # Store predictions in features (training-time only)
                features["numeric_predictions"] = predictions  # type: ignore[index]

            # Extract is_query flag from features (defaults to True if not present)
            is_query_value = features.get("is_query", True)
            is_query: bool | None = is_query_value if isinstance(is_query_value, bool) else True

            # Compute gate values if gate head is enabled (query only)
            # Gate formula: g_i = |Q| * σ(MLP(q_i))
            gate_values: Tensor | None = None
            if self.gate_head is not None and self._init_enable_gate_head and is_query:
                attention_mask = features.get("attention_mask")
                if attention_mask is not None:
                    # Compute query length from attention mask (B,)
                    query_length = attention_mask.sum(dim=1)
                    # Compute token-level gate values: g_i = |Q| * σ(MLP(q_i))
                    gate_values = self.gate_head.compute_gate_values(
                        hidden_token_embeddings,
                        query_length=query_length,
                    )


            # Apply gate to numeric tokens: g_i * q_i
            token_embeddings = self._apply_numeric_gate(
                token_embeddings,
                numeric_mask,
                gate_values=gate_values,
            )

            # Update features with transformed embeddings
            features["token_embeddings"] = token_embeddings
        # If hidden states not captured (shouldn't happen), skip transform

        # ========== ORIGINAL PyLate ColBERT logic: Apply skiplist BEFORE normalization ==========
        # Mask out punctuation and special tokens
        # IMPORTANT: Protect numeric tokens from skiplist to prevent zeroing numeric embeddings
        if hasattr(self, "skiplist") and self.skiplist:
            # Note: skiplist is created in ColBERT.__init__ from skiplist_words
            # Use skiplist_mask static method to create the mask
            input_ids = features.get("input_ids")
            if input_ids is not None:
                # Create boolean mask using PyLate's skiplist_mask method
                # mask is True for kept tokens, False for skipped tokens
                skiplist_keep_mask = self.skiplist_mask(input_ids, self.skiplist)

                # Protect numeric tokens: ensure numeric tokens are never skipped by skiplist
                # Combine skiplist mask with numeric mask (OR operation: keep if either is True)
                if hidden_token_embeddings is not None:
                    combined_keep_mask = skiplist_keep_mask | numeric_mask
                else:
                    combined_keep_mask = skiplist_keep_mask

                # Apply combined mask
                features["token_embeddings"] = features["token_embeddings"] * combined_keep_mask.unsqueeze(-1).float()

        # Final normalization (public snapshot): normalize after optional gating/grouping.
        # Use eps to avoid NaN when normalizing zero vectors (from skiplist masking)
        features["token_embeddings"] = F.normalize(features["token_embeddings"], p=2, dim=-1, eps=1e-12)

        return features

    def _generate_numeric_mask_from_spans(
        self,
        texts: list[str],
        numeric_info: list[dict[str, Any]],
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Generate token-level numeric mask from character-level spans.

        This utility method converts character-level spans (char_spans) from the
        dataset to token-level boolean masks. Used during training when ground
        truth labels are available.

        Args:
            texts: Original text strings
            numeric_info: List of dicts with "char_spans" field
            input_ids: Token IDs (B, L)
            attention_mask: Attention mask (B, L)

        Returns:
            Boolean mask (B, L) where True indicates numeric tokens
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Initialize mask (all False)
        numeric_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)

        for idx, (_text, info) in enumerate(zip(texts, numeric_info, strict=True)):
            char_spans = info.get("char_spans")
            if not char_spans:
                continue

            # Simplified: Use build_char_spans_from_info utility
            token_spans_list = build_char_spans_from_info(
                numeric_info=[info],
                expected_len=1,
            )
            token_spans = token_spans_list[0] if token_spans_list else []

            # Mark numeric tokens as True
            for start_tok, end_tok in token_spans:
                # Clamp to sequence length
                start_clamped = min(start_tok, seq_len - 1)
                end_clamped = min(end_tok, seq_len)
                numeric_mask[idx, start_clamped:end_clamped] = True

        # Mask out padding tokens
        if attention_mask is not None:
            numeric_mask = numeric_mask & attention_mask.bool()

        return numeric_mask

    def get_config_dict(self) -> dict[str, Any]:
        """Get configuration dictionary for checkpoint saving.

        Overrides parent class to remove similarity_fn_name which is not compatible
        with SentenceTransformers' SimilarityFunction enum. ColBERT uses its own
        MaxSim similarity calculation, so similarity_fn_name is not needed.

        Returns:
            Configuration dictionary without similarity_fn_name
        """
        # Get parent config (from ColBERT)
        # ColBERT (pylate) may have get_config_dict, but it's not guaranteed in type system
        config: dict[str, Any] = (
            super().get_config_dict() if hasattr(super(), "get_config_dict") else {}  # type: ignore[misc]
        )

        # Remove similarity_fn_name if present (ColBERT may set it to "MaxSim"
        # which is not a valid SimilarityFunction enum value in SentenceTransformers)
        config.pop("similarity_fn_name", None)

        return config
