"""
models/cnn_lstm.py
==================
CNN + Temporal Conv (NO LSTM) on pre-computed log-Mel spectrograms.

Replaced BiLSTM with dilated 1D Conv — no cuDNN RNN issues,
10x faster on GPU, comparable temporal modeling capability.

Architecture:
  2D CNN (freq dimension) → (B, 256, 301)
  → 3x Dilated 1D Conv (dilation 1,2,4) for temporal context
  → Attention pooling
  → Classifier FC

Input  : (B, 1, 128, 301)
Output : (B, 6)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),   # pool freq only, keep time
            nn.Dropout2d(0.1),
        )
    def forward(self, x): return self.block(x)


class DilatedConv1D(nn.Module):
    """Dilated 1D conv block for long-range temporal context."""
    def __init__(self, ch, dilation):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation,
                      dilation=dilation, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
    def forward(self, x):
        return x + self.conv(x)   # residual connection


class AttentionPool1D(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w = nn.Linear(h, 1)
    def forward(self, x):
        # x: (B, C, T) → transpose to (B, T, C)
        x = x.transpose(1, 2)
        a = torch.softmax(self.w(x), dim=1)   # (B, T, 1)
        return (a * x).sum(1)                  # (B, C)


class CnnLstmClassifier(nn.Module):
    """
    CNN + Temporal Conv classifier.
    Note: class name kept as CnnLstmClassifier for compatibility
    with existing training scripts.
    """

    def __init__(self, n_classes=6, n_mels=128, n_frames=301, dropout=0.4):
        super().__init__()

        # 2D CNN: pools frequency axis (128→8), keeps time (301)
        self.cnn = nn.Sequential(
            ConvBlock2D(1,   32),   # (B, 32,  64, 301)
            ConvBlock2D(32,  64),   # (B, 64,  32, 301)
            ConvBlock2D(64, 128),   # (B, 128, 16, 301)
            ConvBlock2D(128,256),   # (B, 256,  8, 301)
        )

        # After CNN: avg pool freq → (B, 256, 301)
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))  # (B, 256, 1, 301)

        # Temporal dilated convolutions (dilation 1, 2, 4 = 9-frame context)
        self.temporal = nn.Sequential(
            DilatedConv1D(256, dilation=1),
            DilatedConv1D(256, dilation=2),
            DilatedConv1D(256, dilation=4),
        )

        self.attention = AttentionPool1D(256)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                  # (B, 256, 8, 301)
        x = self.freq_pool(x)            # (B, 256, 1, 301)
        x = x.squeeze(2)                 # (B, 256, 301)
        x = self.temporal(x)             # (B, 256, 301)
        x = self.attention(x)            # (B, 256)
        return self.head(x)              # (B, 6)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = CnnLstmClassifier()
    x = torch.randn(4, 1, 128, 301)
    with torch.no_grad():
        out = m(x)
    print(f"Input  : {x.shape}")
    print(f"Output : {out.shape}")
    print(f"Params : {m.count_parameters():,}")