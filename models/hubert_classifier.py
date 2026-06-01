"""
models/hubert_classifier.py
============================
HuBERT-base fine-tuned for speech disfluency classification.

Identical architecture to Wav2Vec2Classifier but uses HuBERT
backbone. HuBERT uses offline k-means clustering targets
during pre-training → often slightly better on downstream
speech tasks than Wav2Vec2.

Input  : (B, 48000)  raw 16kHz waveform
Output : (B, 6)      class logits

VRAM usage at batch_size=16, bf16: ~3.4 GB
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from transformers import HubertModel
from typing import Optional

from models.wav2vec2_classifier import ClassificationHead


class HubertClassifier(nn.Module):
    """
    HuBERT-base fine-tuned for 6-class disfluency detection.

    Args:
        model_id               : HuggingFace model identifier
        n_classes              : number of output classes (6)
        freeze_feature_extractor: freeze CNN feature extractor
        unfreeze_layers        : transformer layers to fine-tune (from top)
        dropout                : classification head dropout
    """

    def __init__(
        self,
        model_id:                str   = "facebook/hubert-base-ls960",
        n_classes:               int   = 6,
        freeze_feature_extractor: bool = True,
        unfreeze_layers:         int   = 4,
        dropout:                 float = 0.3,
    ):
        super().__init__()

        self.hubert = HubertModel.from_pretrained(
            model_id,
            output_hidden_states = False,
        )

        # ── Freeze strategy ────────────────────────────────
        for param in self.hubert.parameters():
            param.requires_grad = False

        # Unfreeze feature projection
        for param in self.hubert.feature_projection.parameters():
            param.requires_grad = True

        # Unfreeze last N transformer layers
        encoder_layers = self.hubert.encoder.layers
        n_total = len(encoder_layers)
        for i, layer in enumerate(encoder_layers):
            if i >= n_total - unfreeze_layers:
                for param in layer.parameters():
                    param.requires_grad = True

        # Unfreeze final layer norm
        for param in self.hubert.encoder.layer_norm.parameters():
            param.requires_grad = True

        if freeze_feature_extractor:
            self.hubert.feature_extractor._freeze_parameters()

        # ── Classification head ────────────────────────────
        hidden_size = self.hubert.config.hidden_size   # 768
        self.head   = ClassificationHead(hidden_size, n_classes, dropout)

        self.hubert.gradient_checkpointing_enable()

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_values : (B, 48000)
        Returns:
            logits : (B, 6)
        """
        outputs = self.hubert(
            input_values   = input_values,
            attention_mask = attention_mask,
        )
        hidden = outputs.last_hidden_state   # (B, T', 768)
        pooled = hidden.mean(dim=1)          # (B, 768)
        return self.head(pooled)

    def get_embedding(self, input_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.hubert(input_values=input_values)
            return outputs.last_hidden_state.mean(dim=1)

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ── Sanity check ───────────────────────────────────────────
if __name__ == "__main__":
    model = HubertClassifier()
    total, trainable = model.count_parameters()

    x = torch.randn(2, 48000)
    with torch.no_grad():
        logits = model(x)

    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Total params : {total:,}")
    print(f"Trainable    : {trainable:,}  ({100*trainable/total:.1f}%)")
    print(f"Frozen       : {total-trainable:,}  ({100*(total-trainable)/total:.1f}%)")