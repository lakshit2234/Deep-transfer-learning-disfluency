"""
models/bilstm_classifier.py
============================
Wav2Vec2 (frozen) + BiLSTM + Attention Pooling classifier.

Why this works where mean-pooling failed:
  - Mean pool: 149 frames → 1 vector → loses ALL temporal structure
  - BiLSTM: processes each frame sequentially → captures repetitions,
    prolongations, and blocks as temporal patterns
  - Attention pooling: learns to focus on disfluency-relevant frames
    rather than averaging over fluent + disfluent frames equally

Architecture:
  Wav2Vec2 (ALL FROZEN) → frame features (B, 149, 768)
  → BiLSTM(768→256, 2 layers)  → (B, 149, 512)
  → Attention pooling           → (B, 512)
  → FC(512→128) → ReLU → Dropout → FC(128→6)

Only the BiLSTM + attention + head are trained (~2.5M params).
No risk of catastrophic forgetting.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model
from typing import Optional


class AttentionPooling(nn.Module):
    """
    Learns a scalar attention weight per frame.
    Lets the model focus on disfluency frames, ignoring fluent ones.
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H)
        weights = torch.softmax(self.attn(x), dim=1)   # (B, T, 1)
        pooled  = (weights * x).sum(dim=1)              # (B, H)
        return pooled


class Wav2Vec2BiLSTMClassifier(nn.Module):
    """
    Frozen Wav2Vec2 feature extractor + trainable BiLSTM head.

    Args:
        model_id   : HuggingFace Wav2Vec2 model string
        n_classes  : number of output classes
        lstm_hidden: BiLSTM hidden size per direction
        lstm_layers: number of BiLSTM layers
        dropout    : dropout probability
    """

    def __init__(
        self,
        model_id:    str   = "facebook/wav2vec2-base",
        n_classes:   int   = 6,
        lstm_hidden: int   = 256,
        lstm_layers: int   = 2,
        dropout:     float = 0.3,
    ):
        super().__init__()

        # ── Frozen backbone ────────────────────────────────
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_id)
        for p in self.wav2vec2.parameters():
            p.requires_grad = False          # completely frozen
        self.wav2vec2.feature_extractor._freeze_parameters()

        input_size = self.wav2vec2.config.hidden_size   # 768

        # ── Trainable temporal model ───────────────────────
        self.lstm = nn.LSTM(
            input_size    = input_size,
            hidden_size   = lstm_hidden,
            num_layers    = lstm_layers,
            bidirectional = True,
            dropout       = dropout if lstm_layers > 1 else 0,
            batch_first   = True,
        )

        lstm_out_size = lstm_hidden * 2   # 512 (bidirectional)

        self.attention = AttentionPooling(lstm_out_size)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_values : (B, 48000) normalised waveform
        Returns:
            logits : (B, n_classes)
        """
        # Extract frozen frame-level features
        with torch.no_grad():
            out    = self.wav2vec2(input_values=input_values)
            frames = out.last_hidden_state   # (B, ~149, 768)

        # Temporal modelling
        lstm_out, _ = self.lstm(frames)      # (B, ~149, 512)

        # Attention-weighted pooling
        pooled = self.attention(lstm_out)    # (B, 512)

        return self.classifier(pooled)       # (B, 6)

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


if __name__ == "__main__":
    model = Wav2Vec2BiLSTMClassifier()
    total, trainable = model.count_parameters()

    x = torch.randn(4, 48000)
    with torch.no_grad():
        logits = model(x)

    print(f"Input shape   : {x.shape}")
    print(f"Output shape  : {logits.shape}")
    print(f"Total params  : {total:,}")
    print(f"Trainable     : {trainable:,}  ({100*trainable/total:.1f}%) ← BiLSTM+head only")
    print(f"Frozen        : {total-trainable:,}  ({100*(total-trainable)/total:.1f}%) ← Wav2Vec2")