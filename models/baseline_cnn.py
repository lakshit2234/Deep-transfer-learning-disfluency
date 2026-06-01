"""
models/baseline_cnn.py
======================
Baseline CNN classifier on log-Mel spectrograms.
No transfer learning — serves as the benchmark to beat
in Phase 2 (Wav2Vec2 / HuBERT / Whisper fine-tuning).

Architecture:
    4x ConvBlock (Conv2D → BN → ReLU → MaxPool)
    → Global Average Pooling
    → FC(512) → Dropout → FC(n_classes)

Input  : (B, 1, 128, 300)  log-Mel spectrogram
Output : (B, 6)            class logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict


class ConvBlock(nn.Module):
    """Conv2d → BatchNorm → ReLU → MaxPool2d"""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, pool: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool, stride=pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """
    Baseline 4-layer CNN for Mel-spectrogram classification.

    Args:
        n_classes  : number of output classes (6)
        in_channels: input channels (1 for mono Mel-spec)
        fc_hidden  : hidden size of FC layer (512)
        dropout    : dropout probability (0.5)
    """

    def __init__(
        self,
        n_classes:   int = 6,
        in_channels: int = 1,
        fc_hidden:   int = 512,
        dropout:     float = 0.5,
    ):
        super().__init__()

        # 4 ConvBlocks: 1→32→64→128→256 channels
        # Each MaxPool(2) halves H and W
        # Input (1, 128, 300) → after 4 pools → (256, 8, 18)
        self.conv_layers = nn.Sequential(
            ConvBlock(in_channels, 32,  kernel=3, pool=2),  # (32,  64, 150)
            ConvBlock(32,          64,  kernel=3, pool=2),  # (64,  32,  75)
            ConvBlock(64,          128, kernel=3, pool=2),  # (128, 16,  37)
            ConvBlock(128,         256, kernel=3, pool=2),  # (256,  8,  18)
        )

        # Global Average Pooling → (256,)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 1, 128, 300) log-Mel spectrogram
        Returns:
            logits : (B, n_classes)
        """
        x = self.conv_layers(x)   # (B, 256, 8, 18)
        x = self.gap(x)           # (B, 256, 1, 1)
        x = self.classifier(x)    # (B, n_classes)
        return x

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 256-dim embedding before classifier (for ensemble use)."""
        x = self.conv_layers(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return x   # (B, 256)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick sanity check ─────────────────────────────────────
if __name__ == "__main__":
    model = BaselineCNN(n_classes=6)
    x = torch.randn(4, 1, 128, 300)   # batch of 4

    with torch.no_grad():
        logits = model(x)
        embed  = model.get_embedding(x)

    print(f"Input shape    : {x.shape}")
    print(f"Output shape   : {logits.shape}")    # (4, 6)
    print(f"Embedding shape: {embed.shape}")     # (4, 256)
    print(f"Parameters     : {model.count_parameters():,}")