"""
training/train_fullfinetune.py
==============================
Full Wav2Vec2 fine-tuning — the published-paper recipe.

What published papers do (that we haven't tried yet):
  - Fine-tune ALL transformer layers (only CNN feature extractor frozen)
  - Batch size = 8 (small to fit 94M fp32 model on GPU)
  - Gradient accumulation = 4 (effective batch = 32)
  - LR = 1e-5 (very conservative to prevent forgetting)
  - fp32 (confirmed working from diagnostic)
  - Weighted CE loss + natural distribution

VRAM estimate:
  - Model (fp32):    ~376 MB
  - Gradients:       ~376 MB
  - AdamW states:    ~752 MB
  - Activations BS8: ~1.5 GB
  - Total:           ~3 GB  (fits in 8.5 GB)

Usage:
    python training/train_fullfinetune.py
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
from transformers import (
    Wav2Vec2ForSequenceClassification,
    AutoFeatureExtractor,
    get_linear_schedule_with_warmup,
)
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX, CLASS_WEIGHTS
from utils.metrics import compute_metrics
from utils.save_preds import save_preds

SR, N_SAMPLES = 16000, 48000

SEED = int(os.environ.get("SEED", 42))
torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)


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


def train_epoch(model, loader, loss_fn, optimizer, scheduler, device, accum_steps):
    model.train()
    total_loss, correct, total, step = 0.0, 0, 0, 0
    optimizer.zero_grad()

    for i, (x, labels) in enumerate(tqdm(loader, desc="  train", leave=False)):
        x, labels = x.to(device), labels.to(device)
        logits = model(x).logits
        loss   = loss_fn(logits, labels) / accum_steps
        loss.backward()

        total_loss += loss.item() * accum_steps
        correct    += (logits.argmax(-1) == labels).sum().item()
        total      += labels.size(0)

        if (i + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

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


def main():
    cfg    = OmegaConf.load("config/config.yaml")
    device = torch.device("cuda")
    os.makedirs(cfg.paths.models_dir, exist_ok=True)
    os.makedirs(cfg.paths.output_dir, exist_ok=True)

    BS           = 8     # small batch — fp32 full model
    ACCUM        = 4     # effective batch = 32
    LR           = 1e-5  # very conservative for full fine-tuning
    EPOCHS       = 50
    PATIENCE     = 10
    model_id     = cfg.transfer.wav2vec2.model_id

    print(f"\n{'='*60}")
    print(f"  FULL Wav2Vec2 Fine-tuning (published-paper recipe)")
    print(f"  BS={BS} x ACCUM={ACCUM} = effective BS={BS*ACCUM}")
    print(f"  LR={LR}  Epochs={EPOCHS}  fp32")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*60}\n")

    # ── Data ───────────────────────────────────────────────
    # Episode-disjoint split built once by build_manifest_v2.py (same for all models)
    from data.dataset import make_splits
    train_df, val_df, test_df = make_splits(cfg.paths.manifest, cfg, SEED)

    extractor = AutoFeatureExtractor.from_pretrained(model_id)
    train_ds  = WaveformDataset(train_df, extractor, augment=True)
    val_ds    = WaveformDataset(val_df,   extractor, augment=False)
    test_ds   = WaveformDataset(test_df,  extractor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False,
                              num_workers=0, pin_memory=True)

    # ── Model ──────────────────────────────────────────────
    label2id = {c: i for i, c in enumerate(CLASS_NAMES)}
    id2label = {i: c for c, i in label2id.items()}

    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_id, num_labels=6, label2id=label2id, id2label=id2label,
        classifier_proj_size=256, ignore_mismatched_sizes=True,
    )
    model.gradient_checkpointing_disable()
    # Only freeze CNN feature extractor (no transformer layers frozen)
    model.wav2vec2.feature_extractor._freeze_parameters()
    model = model.to(device)   # fp32

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params    : {total:,}")
    print(f"Trainable       : {trainable:,}  ({100*trainable/total:.1f}%)  ← all transformer layers")
    print(f"Frozen (CNN)    : {total-trainable:,}\n")

    # Weighted CE — handles natural distribution imbalance
    loss_fn = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(device))

    # Layer-wise LR decay: lower layers get smaller LR
    # Groups: [CNN proj, encoder layers 0-3, 4-7, 8-11, head]
    no_decay  = ["bias", "LayerNorm.weight"]
    optimizer = torch.optim.AdamW([
        {"params": [p for n,p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)],
         "weight_decay": 1e-2},
        {"params": [p for n,p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ], lr=LR)

    total_opt_steps = (len(train_loader) // ACCUM) * EPOCHS
    warmup_steps    = int(0.08 * total_opt_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_opt_steps)
    print(f"Opt steps/epoch : {len(train_loader)//ACCUM:,}")
    print(f"Warmup steps    : {warmup_steps:,}\n")

    # ── Training ───────────────────────────────────────────
    best_f1, no_improve, best_ckpt = 0.0, 0, \
        os.path.join(cfg.paths.models_dir, f"wav2vec2_full_best_s{SEED}.pt")

    for epoch in range(EPOCHS):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, loss_fn, optimizer, scheduler, device, ACCUM)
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
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_w2v_ft_s{SEED}_test.npz"),
               y_true, y_prob, test_df["clip_path"].values)
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_w2v_ft_s{SEED}_val.npz"),
               yv_true, yv_prob, val_df["clip_path"].values)

    print(f"\n{'='*60}\n  FULL WAV2VEC2 — FINAL TEST RESULTS\n{'='*60}")
    results = compute_metrics(y_true, y_pred, y_prob, verbose=True)
    out = os.path.join(cfg.paths.output_dir, f"wav2vec2_full_results_s{SEED}.txt")
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    with open(out, "w") as f:
        f.write("Full Wav2Vec2 Fine-tuning Results\n" + "="*40 + "\n")
        for k, v in results.items(): f.write(f"{k}: {v:.4f}\n")
    print(f"\n  Results → {out}\n")
    print("[DONE] Full fine-tuning complete.\n")


if __name__ == "__main__":
    main()