"""
ensemble/extract_probs.py
==========================
Step 1 of Phase 3 — extract softmax probabilities from each trained model
on the test set and save to ensemble/probs/.

Saves:
  ensemble/probs/wav2vec2_probs.npy     (N, 6)
  ensemble/probs/bilstm_probs.npy       (N, 6)
  ensemble/probs/cnn_probs.npy          (N, 6)
  ensemble/probs/true_labels.npy        (N,)

Run:
    python ensemble/extract_probs.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
import pandas as pd
import torchaudio
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import Wav2Vec2ForSequenceClassification, AutoFeatureExtractor
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX
from models.baseline_cnn import BaselineCNN
from models.bilstm_classifier import Wav2Vec2BiLSTMClassifier

SR, N_SAMPLES = 16000, 48000
PROBS_DIR = Path("ensemble/probs")
PROBS_DIR.mkdir(parents=True, exist_ok=True)

cfg = OmegaConf.load("config/config.yaml")

# ── Reproduce exact test split ──────────────────────────────────────────────
def get_test_df():
    df = pd.read_csv(cfg.paths.manifest)
    df = df[df["class_label"].isin(CLASS_NAMES)].reset_index(drop=True)
    _, temp_df = train_test_split(df, test_size=0.3, stratify=df["class_label"], random_state=42)
    _, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["class_label"], random_state=42)
    return test_df.reset_index(drop=True)


# ── Waveform dataset ────────────────────────────────────────────────────────
class WaveformDataset(Dataset):
    def __init__(self, df, extractor):
        self.df        = df.reset_index(drop=True)
        self.extractor = extractor

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        wav, sr = torchaudio.load(row["clip_path"])
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if sr != SR: wav = torchaudio.functional.resample(wav, sr, SR)
        n = wav.shape[-1]
        if n < N_SAMPLES: wav = torch.nn.functional.pad(wav, (0, N_SAMPLES - n))
        else: wav = wav[..., :N_SAMPLES]
        wav_np = wav.squeeze(0).numpy().astype(np.float32)
        inp = self.extractor(wav_np, sampling_rate=SR, return_tensors="pt", padding=False)
        return inp["input_values"].squeeze(0), label


# ── Mel dataset ─────────────────────────────────────────────────────────────
class MelDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        label = CLASS_TO_IDX[row["class_label"]]
        stem  = Path(row["clip_path"]).stem
        mel   = torch.from_numpy(np.load(Path("data/mels") / f"{stem}.npy"))
        return mel, label


# ── Inference helper ────────────────────────────────────────────────────────
@torch.no_grad()
def extract(model, loader, device, desc):
    model.eval()
    all_probs, all_labels = [], []
    for x, labels in tqdm(loader, desc=f"  {desc}"):
        out   = model(x.to(device))
        # Handle both plain tensors and HF SequenceClassifierOutput
        logits = out.logits if hasattr(out, "logits") else out
        probs  = torch.softmax(logits.float(), dim=-1).cpu()
        all_probs.append(probs)
        all_labels.append(labels)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def main():
    device   = torch.device("cuda")
    test_df  = get_test_df()
    print(f"\nTest set: {len(test_df):,} clips")
    print(f"Saving probs to: {PROBS_DIR}\n")

    # ── True labels (same for all models) ──────────────────────────────────
    true_labels = np.array([CLASS_TO_IDX[c] for c in test_df["class_label"]])
    np.save(PROBS_DIR / "true_labels.npy", true_labels)
    print(f"[OK] true_labels.npy saved  shape={true_labels.shape}")

    # ────────────────────────────────────────────────────────────────────────
    # MODEL 1 — Wav2Vec2 Full Fine-tuning
    # ────────────────────────────────────────────────────────────────────────
    print("\n[1/3] Loading Wav2Vec2 full fine-tuned model...")
    model_id   = cfg.transfer.wav2vec2.model_id
    extractor1 = AutoFeatureExtractor.from_pretrained(model_id)
    label2id   = {c: i for i, c in enumerate(CLASS_NAMES)}
    id2label   = {i: c for c, i in label2id.items()}

    wav2vec2_model = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_id, num_labels=6, label2id=label2id, id2label=id2label,
        classifier_proj_size=256, ignore_mismatched_sizes=True,
    )
    wav2vec2_model.gradient_checkpointing_disable()
    ckpt = torch.load("outputs/models/wav2vec2_full_best.pt", map_location="cpu")
    wav2vec2_model.load_state_dict(ckpt)
    wav2vec2_model = wav2vec2_model.to(device)

    loader1 = DataLoader(
        WaveformDataset(test_df, extractor1),
        batch_size=16, shuffle=False, num_workers=0
    )
    probs1, labels1 = extract(wav2vec2_model, loader1, device, "Wav2Vec2")
    np.save(PROBS_DIR / "wav2vec2_probs.npy", probs1)
    del wav2vec2_model; torch.cuda.empty_cache()

    f1_1 = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
        labels1, probs1.argmax(1), average="macro", zero_division=0)
    print(f"  [OK] wav2vec2_probs.npy  shape={probs1.shape}  macro_f1={f1_1:.4f}")

    # ────────────────────────────────────────────────────────────────────────
    # MODEL 2 — BiLSTM (Wav2Vec2 frozen + BiLSTM head)
    # ────────────────────────────────────────────────────────────────────────
    print("\n[2/3] Loading BiLSTM model...")
    extractor2    = AutoFeatureExtractor.from_pretrained(model_id)
    bilstm_model  = Wav2Vec2BiLSTMClassifier(
        model_id=model_id, n_classes=6, lstm_hidden=256, lstm_layers=2, dropout=0.3
    )
    ckpt2 = torch.load("outputs/models/bilstm_best.pt", map_location="cpu")
    bilstm_model.load_state_dict(ckpt2)
    bilstm_model = bilstm_model.to(device)

    loader2 = DataLoader(
        WaveformDataset(test_df, extractor2),
        batch_size=16, shuffle=False, num_workers=0
    )
    probs2, labels2 = extract(bilstm_model, loader2, device, "BiLSTM")
    np.save(PROBS_DIR / "bilstm_probs.npy", probs2)
    del bilstm_model; torch.cuda.empty_cache()

    f1_2 = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
        labels2, probs2.argmax(1), average="macro", zero_division=0)
    print(f"  [OK] bilstm_probs.npy    shape={probs2.shape}  macro_f1={f1_2:.4f}")

    # ────────────────────────────────────────────────────────────────────────
    # MODEL 3 — Baseline CNN (Lightning checkpoint)
    # ────────────────────────────────────────────────────────────────────────
    print("\n[3/3] Loading Baseline CNN...")
    import pytorch_lightning as pl
    from training.train_baseline import DisfluencyLightningModule

    cnn_module = DisfluencyLightningModule.load_from_checkpoint(
        "outputs/models/baseline_cnn-epoch=17-val/macro_f1=0.1168.ckpt",
        cfg=cfg,
        map_location="cpu",
    )
    cnn_model = cnn_module.model.to(device)

    loader3 = DataLoader(
        MelDataset(test_df),
        batch_size=256, shuffle=False, num_workers=0
    )

    @torch.no_grad()
    def extract_cnn(model, loader, device):
        model.eval()
        all_probs, all_labels = [], []
        for mel, labels in tqdm(loader, desc="  BaselineCNN"):
            probs = torch.softmax(model(mel.to(device)).float(), -1).cpu()
            all_probs.append(probs); all_labels.append(labels)
        return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()

    probs3, labels3 = extract_cnn(cnn_model, loader3, device)
    np.save(PROBS_DIR / "cnn_probs.npy", probs3)
    del cnn_model; torch.cuda.empty_cache()

    f1_3 = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
        labels3, probs3.argmax(1), average="macro", zero_division=0)
    print(f"  [OK] cnn_probs.npy       shape={probs3.shape}  macro_f1={f1_3:.4f}")

    # ── Verify all labels match ─────────────────────────────────────────────
    assert np.array_equal(labels1, labels2), "Label mismatch Wav2Vec2 vs BiLSTM!"
    assert np.array_equal(labels1, labels3), "Label mismatch Wav2Vec2 vs CNN!"
    assert np.array_equal(labels1, true_labels), "Label mismatch vs true_labels!"

    print(f"\n{'='*55}")
    print(f"  Step 1 Complete — Probabilities Extracted")
    print(f"{'='*55}")
    print(f"  Wav2Vec2 Macro F1 : {f1_1:.4f}")
    print(f"  BiLSTM   Macro F1 : {f1_2:.4f}")
    print(f"  CNN      Macro F1 : {f1_3:.4f}")
    print(f"  Files saved → {PROBS_DIR}")
    print(f"\nNext: python ensemble/build_ensemble.py")


if __name__ == "__main__":
    main()