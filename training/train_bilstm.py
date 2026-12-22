"""
training/train_bilstm.py
=========================
Train the Wav2Vec2 + BiLSTM + Attention classifier.

fp32, natural distribution, weighted CE loss.
Only ~2.5M params trained on top of frozen Wav2Vec2.

Usage:
    python training/train_bilstm.py
"""

import os, sys, warnings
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
from transformers import AutoFeatureExtractor, get_linear_schedule_with_warmup
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX, CLASS_WEIGHTS
from models.bilstm_classifier import Wav2Vec2BiLSTMClassifier
from utils.metrics import compute_metrics
from utils.save_preds import save_preds

SR, N_SAMPLES = 16000, 48000

SEED = int(os.environ.get("SEED", 42))
torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)


class WaveformDataset(Dataset):
    def __init__(self, df, extractor, augment=False):
        self.df = df.reset_index(drop=True)
        self.extractor = extractor
        self.augment   = augment

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        wav, sr = torchaudio.load(row["clip_path"])
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if sr != SR: wav = torchaudio.functional.resample(wav, sr, SR)
        n = wav.shape[-1]
        if n < N_SAMPLES: wav = torch.nn.functional.pad(wav, (0, N_SAMPLES-n))
        else: wav = wav[..., :N_SAMPLES]
        wav_np = wav.squeeze(0).numpy().astype(np.float32)
        if self.augment and np.random.rand() < 0.3:
            snr = np.random.uniform(15, 25)
            sig_pw = np.mean(wav_np**2) + 1e-9
            wav_np += np.sqrt(sig_pw / 10**(snr/10)) * \
                      np.random.randn(*wav_np.shape).astype(np.float32)
        inp = self.extractor(wav_np, sampling_rate=SR,
                             return_tensors="pt", padding=False)
        return inp["input_values"].squeeze(0), label


def train_epoch(model, loader, loss_fn, opt, scheduler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, labels in tqdm(loader, desc="  train", leave=False):
        x, labels = x.to(device), labels.to(device)
        opt.zero_grad()
        logits = model(x)
        loss   = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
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
    os.makedirs(cfg.paths.output_dir, exist_ok=True)

    EPOCHS   = 40
    BS       = 32    # larger batch — backbone is frozen (fast inference)
    LR       = 5e-4  # higher LR — small model (~2.5M params), trains fast
    PATIENCE = 8

    print(f"\n{'='*60}")
    print(f"  Wav2Vec2 + BiLSTM + Attention Pooling")
    print(f"  Frozen backbone | Temporal head only | fp32")
    print(f"  LR={LR}  BS={BS}  Epochs={EPOCHS}")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    # ── Data ───────────────────────────────────────────────
    # Episode-disjoint split built once by build_manifest_v2.py (same for all models)
    from data.dataset import make_splits
    train_df, val_df, test_df = make_splits(cfg.paths.manifest, cfg, SEED)

    extractor = AutoFeatureExtractor.from_pretrained(cfg.transfer.wav2vec2.model_id)
    train_ds  = WaveformDataset(train_df, extractor, augment=True)
    val_ds    = WaveformDataset(val_df,   extractor, augment=False)
    test_ds   = WaveformDataset(test_df,  extractor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False,
                              num_workers=0, pin_memory=True)

    # ── Model ──────────────────────────────────────────────
    model = Wav2Vec2BiLSTMClassifier(
        model_id    = cfg.transfer.wav2vec2.model_id,
        n_classes   = cfg.dataset.n_classes,
        lstm_hidden = 256,
        lstm_layers = 2,
        dropout     = 0.4,
    ).to(device)

    total, trainable = model.count_parameters()
    print(f"Trainable : {trainable:,}  ({100*trainable/total:.1f}%) ← BiLSTM only")
    print(f"Frozen    : {total-trainable:,}  ({100*(total-trainable)/total:.1f}%) ← Wav2Vec2\n")

    loss_fn   = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(device))
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=1e-3)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(0.08 * total_steps)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"Steps/epoch: {len(train_loader):,} | Warmup: {warmup_steps:,}\n")

    # ── Training ───────────────────────────────────────────
    best_f1, no_improve, best_ckpt = 0.0, 0, \
        os.path.join(cfg.paths.models_dir, f"bilstm_best_s{SEED}.pt")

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
    _, yv_true, _, yv_prob = evaluate(model, val_loader, device)
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_bilstm_s{SEED}_test.npz"),
               y_true, y_prob, test_df["clip_path"].values)
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_bilstm_s{SEED}_val.npz"),
               yv_true, yv_prob, val_df["clip_path"].values)

    print(f"\n{'='*60}\n  BiLSTM — FINAL TEST RESULTS\n{'='*60}")
    results = compute_metrics(y_true, y_pred, y_prob, verbose=True)
    out = os.path.join(cfg.paths.output_dir, f"bilstm_test_results_s{SEED}.txt")
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    with open(out, "w") as f:
        f.write("Wav2Vec2+BiLSTM Results\n" + "="*40 + "\n")
        for k, v in results.items(): f.write(f"{k}: {v:.4f}\n")
    print(f"\n  Results → {out}")
    print(f"\n[DONE] BiLSTM training complete.\n")
    print("Next: run HuBERT+BiLSTM or proceed to Phase 3 ensemble.")


if __name__ == "__main__":
    main()