"""
training/train_hf.py
====================
fp32 HuggingFace fine-tuning — natural distribution + weighted loss.

Key change from previous run:
  - REMOVED WeightedRandomSampler (was biasing model toward minority classes)
  - ADDED weighted CrossEntropyLoss (handles imbalance correctly)
  - Natural batch distribution matches test distribution (47% NoStutter)
  - Freeze bottom 10 layers → ~12M trainable (less overfitting)

Usage:
    python training/train_hf.py --model wav2vec2
    python training/train_hf.py --model hubert
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import (
    Wav2Vec2ForSequenceClassification,
    HubertForSequenceClassification,
    AutoFeatureExtractor,
    get_linear_schedule_with_warmup,
)
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX, CLASS_WEIGHTS
from utils.metrics import compute_metrics

SR, N_SAMPLES = 16000, 48000


class WaveformDataset(Dataset):
    def __init__(self, df, extractor, augment=False):
        self.df        = df.reset_index(drop=True)
        self.extractor = extractor
        self.augment   = augment

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        wav, sr = torchaudio.load(row["clip_path"])
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        n = wav.shape[-1]
        if n < N_SAMPLES:
            wav = torch.nn.functional.pad(wav, (0, N_SAMPLES - n))
        else:
            wav = wav[..., :N_SAMPLES]
        wav_np = wav.squeeze(0).numpy().astype(np.float32)
        if self.augment and np.random.rand() < 0.3:
            snr    = np.random.uniform(15, 25)
            sig_pw = np.mean(wav_np**2) + 1e-9
            wav_np = wav_np + np.sqrt(sig_pw / 10**(snr/10)) * \
                     np.random.randn(*wav_np.shape).astype(np.float32)
        inp = self.extractor(wav_np, sampling_rate=SR,
                             return_tensors="pt", padding=False)
        return inp["input_values"].squeeze(0), label


def freeze_bottom_layers(model, model_key, n_freeze):
    if model_key == "wav2vec2":
        model.wav2vec2.feature_extractor._freeze_parameters()
        for i, layer in enumerate(model.wav2vec2.encoder.layers):
            if i < n_freeze:
                for p in layer.parameters(): p.requires_grad = False
    elif model_key == "hubert":
        model.hubert.feature_extractor._freeze_parameters()
        for i, layer in enumerate(model.hubert.encoder.layers):
            if i < n_freeze:
                for p in layer.parameters(): p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Frozen bottom {n_freeze} layers → trainable: {trainable:,} ({100*trainable/total:.1f}%)")


def train_epoch(model, loader, loss_fn, optimizer, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, labels in tqdm(loader, desc="  train", leave=False):
        x, labels = x.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(x).logits          # no labels — use our weighted loss
        loss   = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        correct    += (logits.argmax(-1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labs, probs = [], [], []
    for x, labels in tqdm(loader, desc="  eval", leave=False):
        p = torch.softmax(model(x.to(device)).logits.float(), -1).cpu()
        preds.append(p.argmax(-1)); labs.append(labels); probs.append(p)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(labs).numpy()
    y_prob = torch.cat(probs).numpy()
    return f1_score(y_true, y_pred, average="macro", zero_division=0), y_true, y_pred, y_prob


def main(model_key):
    cfg    = OmegaConf.load("config/config.yaml")
    device = torch.device("cuda")
    os.makedirs(cfg.paths.models_dir, exist_ok=True)

    MODEL_IDS = {
        "wav2vec2": cfg.transfer.wav2vec2.model_id,
        "hubert":   cfg.transfer.hubert.model_id,
    }
    model_id = MODEL_IDS[model_key]
    EPOCHS   = 30
    BS       = 16
    LR       = 2e-5
    N_FREEZE = 10    # freeze bottom 10/12 layers → ~12M trainable
    PATIENCE = 8

    print(f"\n{'='*60}")
    print(f"  HF Fine-tuning: {model_key.upper()}")
    print(f"  Distribution: NATURAL (weighted CE loss)")
    print(f"  LR={LR}  BS={BS}  Epochs={EPOCHS}  Freeze={N_FREEZE}/12")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    # ── Data ───────────────────────────────────────────────
    df = pd.read_csv(cfg.paths.manifest)
    df = df[df["class_label"].isin(CLASS_NAMES)].reset_index(drop=True)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["class_label"], random_state=42)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["class_label"], random_state=42)
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # Print class distribution in train
    dist = train_df["class_label"].value_counts()
    print("Train distribution:")
    for cls, cnt in dist.items():
        print(f"  {cls:<20}: {cnt:,}  ({100*cnt/len(train_df):.1f}%)")
    print()

    extractor = AutoFeatureExtractor.from_pretrained(model_id)
    train_ds  = WaveformDataset(train_df, extractor, augment=True)
    val_ds    = WaveformDataset(val_df,   extractor, augment=False)
    test_ds   = WaveformDataset(test_df,  extractor, augment=False)

    # Natural distribution — no sampler
    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False,
                              num_workers=0, pin_memory=True)

    # ── Model ──────────────────────────────────────────────
    label2id = {c: i for i, c in enumerate(CLASS_NAMES)}
    id2label = {i: c for c, i in label2id.items()}

    if model_key == "wav2vec2":
        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            model_id, num_labels=6, label2id=label2id, id2label=id2label,
            classifier_proj_size=256, ignore_mismatched_sizes=True)
    else:
        model = HubertForSequenceClassification.from_pretrained(
            model_id, num_labels=6, label2id=label2id, id2label=id2label,
            classifier_proj_size=256, ignore_mismatched_sizes=True)

    model.gradient_checkpointing_disable()
    freeze_bottom_layers(model, model_key, N_FREEZE)
    model = model.to(device)

    # Weighted CrossEntropyLoss — handles imbalance without sampler
    loss_fn = nn.CrossEntropyLoss(
        weight=CLASS_WEIGHTS.to(device)
    )

    # ── Optimiser ──────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=1e-2)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.06 * total_steps)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps)
    print(f"  Steps/epoch: {len(train_loader):,}  Warmup: {warmup_steps:,} steps\n")

    # ── Training ───────────────────────────────────────────
    best_f1, no_improve, best_ckpt = 0.0, 0, \
        os.path.join(cfg.paths.models_dir, f"{model_key}_hf_best.pt")

    for epoch in range(EPOCHS):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, loss_fn, optimizer, scheduler, device)
        val_f1, *_ = evaluate(model, val_loader, device)

        print(f"Ep {epoch:2d}/{EPOCHS-1}  loss={tr_loss:.4f}  "
              f"acc={tr_acc:.3f}  val_f1={val_f1:.4f}", end="")

        if val_f1 > best_f1:
            best_f1 = val_f1; no_improve = 0
            torch.save(model.state_dict(), best_ckpt)
            print("  ✓")
        else:
            no_improve += 1
            print(f"  (no improve {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    # ── Test ───────────────────────────────────────────────
    print(f"\nLoading best checkpoint (val F1={best_f1:.4f})...")
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    _, y_true, y_pred, y_prob = evaluate(model, test_loader, device)

    print(f"\n{'='*60}\n  {model_key.upper()} — FINAL TEST RESULTS\n{'='*60}")
    results = compute_metrics(y_true, y_pred, y_prob, verbose=True)

    out = os.path.join(cfg.paths.output_dir, f"{model_key}_hf_results.txt")
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    with open(out, "w") as f:
        f.write(f"{model_key.upper()} Results\n{'='*40}\n")
        for k, v in results.items(): f.write(f"{k}: {v:.4f}\n")
    print(f"\n  Results → {out}")
    print(f"\n[DONE] {model_key.upper()}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["wav2vec2","hubert"], default="wav2vec2")
    main(p.parse_args().model)