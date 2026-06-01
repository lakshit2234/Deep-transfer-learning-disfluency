"""
models/whisper_classifier.py
=============================
Whisper-small encoder used as a FROZEN feature extractor
for speech disfluency classification.

Whisper uses log-Mel spectrograms internally (80 mels).
The WhisperFeatureExtractor handles this automatically.
We freeze the entire encoder and only train the head.

Architecture:
    WhisperFeatureExtractor (computes 80-mel internally)
    → WhisperEncoder (ALL layers frozen)
    → Mean pooling
    → ClassificationHead: Linear(512→256) → GELU → Dropout → Linear(256→6)

Input  : (B, 3000) log-Mel feature frames (computed by processor)
Output : (B, 6)    class logits

Note: Whisper-small encoder hidden_size = 512 (vs 768 for Wav2Vec2/HuBERT)
VRAM usage at batch_size=32, bf16: ~2.1 GB
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from transformers import WhisperModel
from typing import Optional

from models.wav2vec2_classifier import ClassificationHead


class WhisperClassifier(nn.Module):
    """
    Whisper-small encoder (frozen) + trainable classification head.

    The Whisper encoder is kept completely frozen — it acts as a
    strong frozen feature extractor. Only the classification head
    is trained. This is the fastest model in Phase 2 and serves
    as a strong baseline for the ensemble.

    Args:
        model_id  : HuggingFace Whisper model id
        n_classes : output classes
        dropout   : classification head dropout
        freeze_encoder: if False, fine-tunes last N encoder layers
        unfreeze_layers: layers to unfreeze if freeze_encoder=False
    """

    def __init__(
        self,
        model_id:        str   = "openai/whisper-small",
        n_classes:       int   = 6,
        dropout:         float = 0.3,
        freeze_encoder:  bool  = True,
        unfreeze_layers: int   = 0,
    ):
        super().__init__()

        # Load full Whisper model (encoder only needed)
        whisper = WhisperModel.from_pretrained(model_id)
        self.encoder = whisper.encoder   # WhisperEncoder

        # Free decoder memory — we don't need it
        del whisper

        # ── Freeze strategy ────────────────────────────────
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            # Freeze all first
            for param in self.encoder.parameters():
                param.requires_grad = False
            # Unfreeze last N layers
            for layer in self.encoder.layers[-unfreeze_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        # ── Classification head (always trainable) ─────────
        # whisper-small hidden_size = 512
        hidden_size = self.encoder.config.d_model   # 512
        self.head   = ClassificationHead(hidden_size, n_classes, dropout)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_features : (B, 80, 3000) log-Mel from WhisperFeatureExtractor
        Returns:
            logits : (B, 6)
        """
        outputs = self.encoder(input_features=input_features)
        hidden  = outputs.last_hidden_state   # (B, T', 512)
        pooled  = hidden.mean(dim=1)          # (B, 512)
        return self.head(pooled)

    def get_embedding(self, input_features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.encoder(input_features=input_features)
            return outputs.last_hidden_state.mean(dim=1)

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


# ── Sanity check ───────────────────────────────────────────
if __name__ == "__main__":
    model = WhisperClassifier()
    total, trainable = model.count_parameters()

    # Whisper expects (B, 80, 3000) mel features
    x = torch.randn(2, 80, 3000)
    with torch.no_grad():
        logits = model(x)

    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {logits.shape}")
    print(f"Total params : {total:,}")
    print(f"Trainable    : {trainable:,}  ({100*trainable/total:.1f}%)")
    print(f"Frozen       : {total-trainable:,}  ({100*(total-trainable)/total:.1f}%)")