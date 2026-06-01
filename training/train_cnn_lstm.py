"""
training/train_cnn_lstm.py
===========================
Train CNN+BiLSTM on pre-computed log-Mel spectrograms.
Uses the pre-computed .npy files from precompute_features.py.

Usage:
    python training/train_cnn_lstm.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX, CLASS_WEIGHTS
from models.cnn_lstm import CnnLstmClassifier
from utils.metrics import compute_metrics

MELS_DIR = Path("data/mels")


class MelDataset(Dataset):
    def __init__(self, df, augment=False):
        self.df      = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        stem  = Path(row["clip_path"]).stem
        mel   = torch.from_numpy(np.load(MELS_DIR / f"{stem}.npy"))

        # SpecAugment (train only)
        if self.augment and np.random.rand() < 0.5:
            # Frequency masking
            f0 = np.random.randint(0, 20)
            f  = np.random.randint(0, 20)
            mel[:, f0:f0+f, :] = 0
            # Time masking
            t0 = np.random.randint(0, 30)
            t  = np.random.randint(0, 30)
            mel[:, :, t0:t0+t] = 0

        return mel, label


def train_epoch(model, loader, loss_fn, opt, sched, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, labels in tqdm(loader, desc="  train", leave=False):
        x, labels = x.to(device), labels.to(device)
        opt.zero_grad()
        logits = model(x)
        loss   = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        total_loss += loss.item()
        correct    += (logits.argmax(-1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labs, probs = [], [], []
    for x, labels in tqdm(loader, desc="  eval", leave=False):
        p = torch.softmax(model(x.to(device)).float(), -1).cpu()
        preds.append(p.argmax(-1)); labs.append(labels); probs.append(p)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(labs).numpy()
    y_prob = torch.cat(probs).numpy()
    return f1_score(y_true, y_pred, average="macro", zero_division=0), y_true, y_pred, y_prob


def main():
    cfg    = OmegaConf.load("config/config.yaml")
    device = torch.device("cuda")
    os.makedirs(cfg.paths.models_dir, exist_ok=True)

    EPOCHS   = 60
    BS       = 64
    LR       = 3e-3
    PATIENCE = 10

    print(f"\n{'='*60}")
    print(f"  CNN-TCN on Log-Mel Spectrograms (balanced batches)")
    print(f"  LR={LR}  BS={BS}  Epochs={EPOCHS}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    df = pd.read_csv(cfg.paths.manifest)
    df = df[df["class_label"].isin(CLASS_NAMES)].reset_index(drop=True)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["class_label"], random_state=42)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["class_label"], random_state=42)
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    train_ds = MelDataset(train_df, augment=True)
    val_ds   = MelDataset(val_df,   augment=False)
    test_ds  = MelDataset(test_df,  augment=False)

    # Balanced batches via WeightedRandomSampler (small model needs class exposure)
    from torch.utils.data import WeightedRandomSampler
    sample_weights = CLASS_WEIGHTS[
        train_df["class_label"].map(CLASS_TO_IDX).values]
    sampler = WeightedRandomSampler(sample_weights, len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BS, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False,
                              num_workers=0, pin_memory=True)

    model = CnnLstmClassifier(n_classes=6, dropout=0.4).to(device)
    n_params = model.count_parameters()
    print(f"Trainable params: {n_params:,}\n")

    # Standard CE — sampler already handles balance (no double-weighting)
    loss_fn   = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.05 * total_steps)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1, no_improve, best_ckpt = 0.0, 0, \
        os.path.join(cfg.paths.models_dir, "cnn_lstm_best.pt")

    for epoch in range(EPOCHS):
        tr_loss, tr_acc = train_epoch(model, train_loader, loss_fn, optimizer, scheduler, device)
        val_f1, *_ = evaluate(model, val_loader, device)
        print(f"Ep {epoch:2d}/{EPOCHS-1}  loss={tr_loss:.4f}  "
              f"acc={tr_acc:.3f}  val_f1={val_f1:.4f}", end="")
        if val_f1 > best_f1:
            best_f1 = val_f1; no_improve = 0
            torch.save(model.state_dict(), best_ckpt); print("  ✓")
        else:
            no_improve += 1
            print(f"  (no improve {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}."); break

    print(f"\nLoading best checkpoint (val F1={best_f1:.4f})...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    _, y_true, y_pred, y_prob = evaluate(model, test_loader, device)
    print(f"\n{'='*60}\n  CNN+LSTM — FINAL TEST RESULTS\n{'='*60}")
    results = compute_metrics(y_true, y_pred, y_prob, verbose=True)
    out = os.path.join(cfg.paths.output_dir, "cnn_lstm_results.txt")
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    with open(out, "w") as f:
        f.write("CNN+LSTM Results\n" + "="*40 + "\n")
        for k, v in results.items(): f.write(f"{k}: {v:.4f}\n")
    print(f"\n  Results → {out}")
    print("\n[DONE] CNN+LSTM complete.\n")


if __name__ == "__main__":
    main()