"""
models/wav2vec2_classifier.py
==============================
Wav2Vec2-base fine-tuned for speech disfluency classification.

Architecture:
    Wav2Vec2FeatureExtractor (CNN, FROZEN)
    → Wav2Vec2 Transformer (last 4 layers unfrozen)
    → Mean pooling over time
    → ClassificationHead: Linear(768→256) → GELU → Dropout → Linear(256→6)

Input  : (B, 48000)  raw 16kHz waveform
Output : (B, 6)      class logits

VRAM usage at batch_size=16, bf16: ~3.2 GB
"""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model
from typing import Optional


class ClassificationHead(nn.Module):
    """Shared classification head for all transformer backbones."""

    def __init__(self, hidden_size: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.dense    = nn.Linear(hidden_size, 256)
        self.act      = nn.GELU()
        self.dropout  = nn.Dropout(dropout)
        self.out_proj = nn.Linear(256, n_classes)

        nn.init.xavier_uniform_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        x = self.dense(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class Wav2Vec2Classifier(nn.Module):
    """
    Wav2Vec2-base fine-tuned for 6-class disfluency detection.

    Args:
        model_id               : HuggingFace model identifier
        n_classes              : number of output classes (6)
        freeze_feature_extractor: freeze CNN feature extractor (recommended)
        unfreeze_layers        : number of transformer layers to fine-tune (from top)
        dropout                : dropout in classification head
    """

    def __init__(
        self,
        model_id:                str   = "facebook/wav2vec2-base",
        n_classes:               int   = 6,
        freeze_feature_extractor: bool = True,
        unfreeze_layers:         int   = 4,
        dropout:                 float = 0.3,
    ):
        super().__init__()

        # Load pretrained backbone
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(
            model_id,
            output_hidden_states = False,
        )

        # ── Freeze strategy ────────────────────────────────
        # 1. Freeze everything
        for param in self.wav2vec2.parameters():
            param.requires_grad = False

        # 2. Unfreeze CNN feature extractor projection (always)
        for param in self.wav2vec2.feature_projection.parameters():
            param.requires_grad = True

        # 3. Unfreeze last N transformer encoder layers
        encoder_layers = self.wav2vec2.encoder.layers
        n_total = len(encoder_layers)
        for i, layer in enumerate(encoder_layers):
            if i >= n_total - unfreeze_layers:
                for param in layer.parameters():
                    param.requires_grad = True

        # 4. Always unfreeze layer norm after encoder
        for param in self.wav2vec2.encoder.layer_norm.parameters():
            param.requires_grad = True

        # Keep CNN feature extractor frozen if requested
        if freeze_feature_extractor:
            self.wav2vec2.feature_extractor._freeze_parameters()

        # ── Classification head ────────────────────────────
        hidden_size = self.wav2vec2.config.hidden_size  # 768
        self.head   = ClassificationHead(hidden_size, n_classes, dropout)

        # Enable gradient checkpointing to save VRAM
        self.wav2vec2.gradient_checkpointing_enable()

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_values : (B, 48000) normalised waveform
            attention_mask: (B, 48000) optional mask
        Returns:
            logits : (B, 6)
        """
        outputs = self.wav2vec2(
            input_values   = input_values,
            attention_mask = attention_mask,
        )
        hidden = outputs.last_hidden_state   # (B, T', 768)  T' ≈ 149

        # Mean pooling over time
        pooled = hidden.mean(dim=1)          # (B, 768)

        logits = self.head(pooled)           # (B, 6)
        return logits

    def get_embedding(self, input_values: torch.Tensor) -> torch.Tensor:
        """Extract 768-dim embedding for ensemble use."""
        with torch.no_grad():
            outputs = self.wav2vec2(input_values=input_values)
            return outputs.last_hidden_state.mean(dim=1)

    def count_parameters(self):
        total    = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ── Sanity check ───────────────────────────────────────────
if __name__ == "__main__":
    model = Wav2Vec2Classifier()
    total, trainable = model.count_parameters()

    x = torch.randn(2, 48000)
    with torch.no_grad():
        logits = model(x)

    print(f"Input shape   : {x.shape}")
    print(f"Output shape  : {logits.shape}")
    print(f"Total params  : {total:,}")
    print(f"Trainable     : {trainable:,}  ({100*trainable/total:.1f}%)")
    print(f"Frozen        : {total - trainable:,}  ({100*(total-trainable)/total:.1f}%)")