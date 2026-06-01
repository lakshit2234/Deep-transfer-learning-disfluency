"""
data/dataset_raw.py
===================
Raw waveform dataset for Wav2Vec2 / HuBERT / Whisper.
Returns normalised float32 waveform tensors (not mel specs).
The feature extractors inside each backbone handle their own
internal preprocessing — we just supply clean 16kHz audio.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import torchaudio
from pathlib import Path
from typing import Optional, Tuple, Dict
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from transformers import (
    Wav2Vec2FeatureExtractor,
    AutoFeatureExtractor,
)

from data.dataset import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, CLASS_WEIGHTS, make_splits


SR        = 16000
N_SAMPLES = 48000   # 3 seconds at 16kHz


class RawWaveformDataset(Dataset):
    """
    Returns normalised raw waveforms for transformer backbones.

    Args:
        manifest_df    : DataFrame [clip_path, class_label]
        feature_extractor : HuggingFace feature extractor for the backbone
        split          : 'train' | 'val' | 'test'
        augment        : waveform augmentation flag (train only)
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        feature_extractor,
        split: str = "train",
        augment: bool = False,
    ):
        self.df                = manifest_df.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.split             = split
        self.augment           = augment and (split == "train")

    def __len__(self) -> int:
        return len(self.df)

    def _load_wav(self, path: str) -> np.ndarray:
        """Load .wav → mono float32 numpy array of exactly 48000 samples."""
        waveform, sr = torchaudio.load(path)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed (clips already 16kHz but be safe)
        if sr != SR:
            waveform = torchaudio.functional.resample(waveform, sr, SR)

        # Pad / trim to exactly 3 seconds
        n = waveform.shape[-1]
        if n < N_SAMPLES:
            waveform = torch.nn.functional.pad(waveform, (0, N_SAMPLES - n))
        elif n > N_SAMPLES:
            waveform = waveform[..., :N_SAMPLES]

        return waveform.squeeze(0).numpy().astype(np.float32)  # (48000,)

    def _augment_waveform(self, wav: np.ndarray) -> np.ndarray:
        """Light augmentation: Gaussian noise injection (train only)."""
        if not self.augment:
            return wav
        if np.random.rand() < 0.3:
            noise = np.random.randn(*wav.shape).astype(np.float32)
            snr_db = np.random.uniform(15, 25)
            signal_power = np.mean(wav ** 2) + 1e-9
            noise_power  = signal_power / (10 ** (snr_db / 10))
            wav = wav + np.sqrt(noise_power) * noise
        return wav

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        wav   = self._load_wav(row["clip_path"])
        wav   = self._augment_waveform(wav)

        # Feature extractor: normalises to zero mean, unit variance
        # Returns dict with 'input_values' key
        inputs = self.feature_extractor(
            wav,
            sampling_rate     = SR,
            return_tensors    = "pt",
            padding           = False,
            return_attention_mask = False,
        )
        input_values = inputs["input_values"].squeeze(0)  # (48000,)
        return input_values, label

    def get_sample_weights(self) -> torch.Tensor:
        labels = self.df["class_label"].map(CLASS_TO_IDX).values
        return CLASS_WEIGHTS[labels]


def make_raw_dataloaders(
    manifest_path: str,
    cfg,
    model_key: str = "wav2vec2",
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build raw waveform DataLoaders for a given transformer backbone.

    Args:
        model_key : 'wav2vec2' | 'hubert' | 'whisper'
    """
    # Load the right feature extractor for each backbone
    model_ids = {
        "wav2vec2": cfg.transfer.wav2vec2.model_id,
        "hubert":   cfg.transfer.hubert.model_id,
        "whisper":  cfg.transfer.whisper.model_id,
    }
    model_id  = model_ids[model_key]
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

    train_df, val_df, test_df = make_splits(manifest_path, cfg, seed)

    bs_map = {
        "wav2vec2": cfg.transfer.wav2vec2.batch_size,
        "hubert":   cfg.transfer.hubert.batch_size,
        "whisper":  cfg.transfer.whisper.batch_size,
    }
    bs = bs_map[model_key]

    train_ds = RawWaveformDataset(train_df, feature_extractor, split="train", augment=True)
    val_ds   = RawWaveformDataset(val_df,   feature_extractor, split="val",   augment=False)
    test_ds  = RawWaveformDataset(test_df,  feature_extractor, split="test",  augment=False)

    sampler = WeightedRandomSampler(
        weights     = train_ds.get_sample_weights(),
        num_samples = len(train_ds),
        replacement = True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"\n[RawDataset] Backbone  : {model_key} ({model_id})")
    print(f"[RawDataset] Batch size: {bs}")
    print(f"[RawDataset] Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
    return train_loader, val_loader, test_loader