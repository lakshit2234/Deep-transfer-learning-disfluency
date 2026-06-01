"""
data/dataset.py
===============
PyTorch Dataset for SEP-28k Speech Disfluency Detection.

Loads pre-computed log-Mel .npy files from data/mels/
(run precompute_features.py first).

KEY FIX: WeightedRandomSampler is used for balanced batches.
         CrossEntropyLoss uses NO class weights — avoids
         double-weighting which caused class collapse.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import random
import numpy as np
import pandas as pd
import torch
import torchaudio.transforms as T
from pathlib import Path
from typing import Optional, Tuple, Dict
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from data.augmentation import DisfluencyAugmentor


# ── Class registry ─────────────────────────────────────────
CLASS_NAMES = [
    "NoStutter",
    "Interjection",
    "Block",
    "Prolongation",
    "WordRepetition",
    "SoundRepetition",
]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for c, i in CLASS_TO_IDX.items()}

# Inverse-frequency weights — only used by WeightedRandomSampler, NOT by loss fn
CLASS_WEIGHTS = torch.tensor([
    0.355,   # NoStutter
    1.104,   # Interjection
    1.309,   # Block
    1.716,   # Prolongation
    1.892,   # WordRepetition
    2.508,   # SoundRepetition
], dtype=torch.float32)

MELS_DIR = Path("data/mels")


class SEP28kDataset(Dataset):
    """
    PyTorch Dataset — loads pre-computed log-Mel .npy files.

    Args:
        manifest_df : DataFrame with columns [clip_path, class_label]
        cfg         : OmegaConf config
        split       : 'train' | 'val' | 'test'
        augment     : override augmentation on/off
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        cfg,
        split: str = "train",
        augment: Optional[bool] = None,
    ):
        self.df    = manifest_df.reset_index(drop=True)
        self.cfg   = cfg
        self.split = split

        do_aug = augment if augment is not None else (
            split == "train" and cfg.augmentation.enabled
        )
        self.augmentor = DisfluencyAugmentor(cfg) if do_aug else None

        # SpecAugment transforms (applied to loaded mel, train only)
        sc = cfg.augmentation.spec_augment
        if do_aug and sc.enabled:
            self.freq_mask = T.FrequencyMasking(freq_mask_param=sc.freq_mask_param)
            self.time_mask = T.TimeMasking(time_mask_param=sc.time_mask_param)
            self.n_freq    = sc.n_freq_masks
            self.n_time    = sc.n_time_masks
            self.spec_p    = sc.p
        else:
            self.freq_mask = None

        self._validate()

    def _validate(self):
        missing = sum(
            1 for p in self.df["clip_path"]
            if not (MELS_DIR / (Path(p).stem + ".npy")).exists()
        )
        if missing:
            print(f"[WARN] {missing}/{len(self.df)} pre-computed .npy files missing.")
            print(f"       Run: python precompute_features.py")

    def _apply_spec_augment(self, mel: torch.Tensor) -> torch.Tensor:
        if self.freq_mask is None or random.random() > self.spec_p:
            return mel
        for _ in range(self.n_freq):
            mel = self.freq_mask(mel)
        for _ in range(self.n_time):
            mel = self.time_mask(mel)
        return mel

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        stem  = Path(row["clip_path"]).stem
        npy   = MELS_DIR / f"{stem}.npy"

        # Load pre-computed mel
        mel = torch.from_numpy(np.load(npy))    # (1, 128, 301)

        # SpecAugment (train only)
        mel = self._apply_spec_augment(mel)

        return mel, label

    def get_sample_weights(self) -> torch.Tensor:
        """Per-sample weights for WeightedRandomSampler."""
        labels = self.df["class_label"].map(CLASS_TO_IDX).values
        return CLASS_WEIGHTS[labels]


def make_splits(
    manifest_path: str,
    cfg,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(manifest_path)
    print(f"\n[Dataset] Total clips: {len(df):,}")

    df = df[df["class_label"].isin(set(CLASS_NAMES))].reset_index(drop=True)
    print(f"[Dataset] After label filter: {len(df):,}")

    sp = cfg.dataset.split

    train_df, temp_df = train_test_split(
        df,
        test_size    = sp.val + sp.test,
        stratify     = df["class_label"].values if sp.stratify else None,
        random_state = seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size    = 0.5,
        stratify     = temp_df["class_label"].values if sp.stratify else None,
        random_state = seed,
    )
    print(f"[Dataset] Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    return train_df, val_df, test_df


def make_dataloaders(
    manifest_path: str,
    cfg,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    train_df, val_df, test_df = make_splits(manifest_path, cfg, seed)

    train_ds = SEP28kDataset(train_df, cfg, split="train")
    val_ds   = SEP28kDataset(val_df,   cfg, split="val")
    test_ds  = SEP28kDataset(test_df,  cfg, split="test")

    # WeightedRandomSampler balances classes — CrossEntropyLoss has NO weights
    sampler = WeightedRandomSampler(
        weights     = train_ds.get_sample_weights(),
        num_samples = len(train_ds),
        replacement = True,
    )

    bs = cfg.baseline.training.batch_size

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
    return train_loader, val_loader, test_loader


# ── Sanity check ───────────────────────────────────────────
if __name__ == "__main__":
    from omegaconf import OmegaConf
    cfg = OmegaConf.load("config/config.yaml")

    train_df, val_df, test_df = make_splits(cfg.paths.manifest, cfg)
    ds  = SEP28kDataset(train_df, cfg, split="train")
    mel, label = ds[0]

    print(f"\nSample mel shape : {mel.shape}")
    print(f"Label            : {label} → {IDX_TO_CLASS[label]}")
    print(f"Mel  min/max     : {mel.min():.3f} / {mel.max():.3f}")
    print(f"\nDataset ready.")