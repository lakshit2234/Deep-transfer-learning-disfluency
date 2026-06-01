"""
ensemble/build_ensemble.py
===========================
Step 2 of Phase 3 — build and evaluate all ensemble strategies.

Strategies:
  1. Soft Voting          — simple average of probabilities
  2. Learned Weighted     — optimise α1,α2,α3 on val set, apply to test
  3. Stacking (XGBoost)   — meta-learner trained on val probs → test

All strategies trained on VAL set, evaluated on TEST set.
No data leakage.

Run:
    python ensemble/build_ensemble.py
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
import pandas as pd
import torchaudio
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from scipy.optimize import minimize
import xgboost as xgb
from transformers import Wav2Vec2ForSequenceClassification, AutoFeatureExtractor
from omegaconf import OmegaConf
from tqdm import tqdm

from data.dataset import CLASS_NAMES, CLASS_TO_IDX
from models.baseline_cnn import BaselineCNN
from models.bilstm_classifier import Wav2Vec2BiLSTMClassifier
from utils.metrics import compute_metrics

PROBS_DIR = Path("ensemble/probs")
SR, N_SAMPLES = 16000, 48000
cfg = OmegaConf.load("config/config.yaml")


# ── Reproduce exact val and test splits ────────────────────────────────────
def get_splits():
    df = pd.read_csv(cfg.paths.manifest)
    df = df[df["class_label"].isin(CLASS_NAMES)].reset_index(drop=True)
    _, temp_df = train_test_split(df, test_size=0.3, stratify=df["class_label"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["class_label"], random_state=42)
    return val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ── Datasets ───────────────────────────────────────────────────────────────
class WaveformDataset(Dataset):
    def __init__(self, df, extractor):
        self.df = df.reset_index(drop=True); self.extractor = extractor
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; label = CLASS_TO_IDX[row["class_label"]]
        wav, sr = torchaudio.load(row["clip_path"])
        if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
        if sr != SR: wav = torchaudio.functional.resample(wav, sr, SR)
        n = wav.shape[-1]
        if n < N_SAMPLES: wav = torch.nn.functional.pad(wav, (0, N_SAMPLES-n))
        else: wav = wav[..., :N_SAMPLES]
        wav_np = wav.squeeze(0).numpy().astype(np.float32)
        inp = self.extractor(wav_np, sampling_rate=SR, return_tensors="pt", padding=False)
        return inp["input_values"].squeeze(0), label

class MelDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; label = CLASS_TO_IDX[row["class_label"]]
        stem = Path(row["clip_path"]).stem
        mel  = torch.from_numpy(np.load(Path("data/mels") / f"{stem}.npy"))
        return mel, label


@torch.no_grad()
def run_inference(model, loader, device, is_hf=False):
    model.eval()
    probs, labels = [], []
    for x, y in tqdm(loader, leave=False):
        out = model(x.to(device))
        logits = out.logits if hasattr(out, "logits") else out
        probs.append(torch.softmax(logits.float(), -1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


# ── Extract val probabilities ──────────────────────────────────────────────
def extract_val_probs(val_df, device):
    model_id = cfg.transfer.wav2vec2.model_id
    extractor = AutoFeatureExtractor.from_pretrained(model_id)
    label2id  = {c: i for i, c in enumerate(CLASS_NAMES)}
    id2label  = {i: c for c, i in label2id.items()}

    val_probs = {}
    val_labels = None

    # Wav2Vec2
    print("  Extracting val probs — Wav2Vec2...")
    m = Wav2Vec2ForSequenceClassification.from_pretrained(
        model_id, num_labels=6, label2id=label2id, id2label=id2label,
        classifier_proj_size=256, ignore_mismatched_sizes=True)
    m.gradient_checkpointing_disable()
    m.load_state_dict(torch.load("outputs/models/wav2vec2_full_best.pt", map_location="cpu"))
    m = m.to(device)
    loader = DataLoader(WaveformDataset(val_df, extractor), batch_size=16, shuffle=False, num_workers=0)
    val_probs["wav2vec2"], val_labels = run_inference(m, loader, device)
    del m; torch.cuda.empty_cache()

    # BiLSTM
    print("  Extracting val probs — BiLSTM...")
    m = Wav2Vec2BiLSTMClassifier(model_id=model_id, n_classes=6, lstm_hidden=256, lstm_layers=2, dropout=0.3)
    m.load_state_dict(torch.load("outputs/models/bilstm_best.pt", map_location="cpu"))
    m = m.to(device)
    loader = DataLoader(WaveformDataset(val_df, extractor), batch_size=16, shuffle=False, num_workers=0)
    val_probs["bilstm"], _ = run_inference(m, loader, device)
    del m; torch.cuda.empty_cache()

    # Baseline CNN
    print("  Extracting val probs — Baseline CNN...")
    from training.train_baseline import DisfluencyLightningModule
    cnn_module = DisfluencyLightningModule.load_from_checkpoint(
        "outputs/models/baseline_cnn-epoch=17-val/macro_f1=0.1168.ckpt",
        cfg=cfg, map_location="cpu")
    m = cnn_module.model.to(device)
    loader = DataLoader(MelDataset(val_df), batch_size=256, shuffle=False, num_workers=0)
    val_probs["cnn"], _ = run_inference(m, loader, device)
    del m; torch.cuda.empty_cache()

    return val_probs, val_labels


# ── Ensemble strategies ────────────────────────────────────────────────────
def soft_voting(probs_list, weights=None):
    """Average (or weighted average) of softmax probabilities."""
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    ensemble = sum(w * p for w, p in zip(weights, probs_list))
    return ensemble


def optimise_weights(val_probs_list, val_labels, n_classes=6):
    """
    Find optimal weights α1,α2,α3 that maximise macro F1 on val set.
    Constrained: αi >= 0, sum(αi) = 1
    """
    def neg_f1(w):
        w = np.abs(w) / np.abs(w).sum()    # normalise to sum=1
        combined = sum(wi * p for wi, p in zip(w, val_probs_list))
        preds = combined.argmax(axis=1)
        return -f1_score(val_labels, preds, average="macro", zero_division=0)

    # Try multiple random starts
    best_w, best_f1 = None, -1
    for _ in range(20):
        w0 = np.random.dirichlet(np.ones(len(val_probs_list)))
        result = minimize(neg_f1, w0, method="Nelder-Mead",
                          options={"maxiter": 1000, "xatol": 1e-5})
        w = np.abs(result.x) / np.abs(result.x).sum()
        f1 = -result.fun
        if f1 > best_f1:
            best_f1, best_w = f1, w
    return best_w, best_f1


def stacking_xgboost(val_probs_list, val_labels, test_probs_list):
    """
    Train XGBoost on concatenated val probabilities,
    predict on concatenated test probabilities.
    """
    X_val  = np.concatenate(val_probs_list,  axis=1)   # (N_val, 18)
    X_test = np.concatenate(test_probs_list, axis=1)   # (N_test, 18)

    clf = xgb.XGBClassifier(
        n_estimators     = 200,
        max_depth        = 4,
        learning_rate    = 0.1,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        eval_metric      = "mlogloss",
        random_state     = 42,
        n_jobs           = -1,
    )
    clf.fit(X_val, val_labels)
    test_preds = clf.predict(X_test)
    test_probs = clf.predict_proba(X_test)
    return test_preds, test_probs


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda")

    print("\n" + "="*60)
    print("  Phase 3 — Ensemble Fusion")
    print("="*60)

    # ── Load test probabilities (already saved) ────────────────────────────
    print("\nLoading test probabilities from disk...")
    y_test       = np.load(PROBS_DIR / "true_labels.npy")
    p_wav2vec2   = np.load(PROBS_DIR / "wav2vec2_probs.npy")
    p_bilstm     = np.load(PROBS_DIR / "bilstm_probs.npy")
    p_cnn        = np.load(PROBS_DIR / "cnn_probs.npy")
    test_probs_list = [p_wav2vec2, p_bilstm, p_cnn]
    model_names     = ["Wav2Vec2", "BiLSTM", "CNN"]

    print(f"  Test samples  : {len(y_test):,}")
    print(f"  Probs shapes  : {p_wav2vec2.shape}, {p_bilstm.shape}, {p_cnn.shape}")

    # ── Extract val probabilities ─────────────────────────────────────────
    print("\nExtracting validation probabilities for ensemble training...")
    val_df, _ = get_splits()
    val_probs_dict, y_val = extract_val_probs(val_df, device)
    val_probs_list = [val_probs_dict["wav2vec2"],
                      val_probs_dict["bilstm"],
                      val_probs_dict["cnn"]]

    results = {}

    # ── Individual model baselines ────────────────────────────────────────
    print("\n" + "-"*55)
    print("  Individual Model Baselines")
    print("-"*55)
    for name, probs in zip(model_names, test_probs_list):
        f1 = f1_score(y_test, probs.argmax(1), average="macro", zero_division=0)
        results[f"Individual_{name}"] = f1
        print(f"  {name:<12}: Macro F1 = {f1:.4f}")

    # ── Strategy 1: Soft Voting (uniform weights) ─────────────────────────
    print("\n" + "-"*55)
    print("  Strategy 1: Soft Voting (uniform weights)")
    print("-"*55)
    sv_probs = soft_voting(test_probs_list)
    sv_preds = sv_probs.argmax(1)
    sv_f1    = f1_score(y_test, sv_preds, average="macro", zero_division=0)
    results["Ensemble_SoftVoting"] = sv_f1
    print(f"  Soft Voting Macro F1 = {sv_f1:.4f}")

    # ── Strategy 2: Learned Weighted Voting ───────────────────────────────
    print("\n" + "-"*55)
    print("  Strategy 2: Learned Weighted Voting")
    print("  (optimised on val set)")
    print("-"*55)
    opt_weights, val_f1_opt = optimise_weights(val_probs_list, y_val)
    print(f"  Optimal weights: {dict(zip(model_names, opt_weights.round(3)))}")
    print(f"  Val   Macro F1  = {val_f1_opt:.4f}")

    lw_probs = soft_voting(test_probs_list, weights=opt_weights)
    lw_preds = lw_probs.argmax(1)
    lw_f1    = f1_score(y_test, lw_preds, average="macro", zero_division=0)
    results["Ensemble_LearnedWeighted"] = lw_f1
    print(f"  Test  Macro F1  = {lw_f1:.4f}")

    # ── Strategy 3: Stacking with XGBoost ────────────────────────────────
    print("\n" + "-"*55)
    print("  Strategy 3: Stacking (XGBoost meta-learner)")
    print("  (trained on val, evaluated on test)")
    print("-"*55)
    stack_preds, stack_probs = stacking_xgboost(
        val_probs_list, y_val, test_probs_list)
    stack_f1 = f1_score(y_test, stack_preds, average="macro", zero_division=0)
    results["Ensemble_Stacking"] = stack_f1
    print(f"  Stacking Macro F1 = {stack_f1:.4f}")

    # ── Best ensemble — detailed report ──────────────────────────────────
    best_strategy = max(
        ["Ensemble_SoftVoting", "Ensemble_LearnedWeighted", "Ensemble_Stacking"],
        key=lambda k: results[k]
    )
    best_f1 = results[best_strategy]

    if best_strategy == "Ensemble_SoftVoting":
        best_preds, best_probs_arr = sv_preds, sv_probs
    elif best_strategy == "Ensemble_LearnedWeighted":
        best_preds, best_probs_arr = lw_preds, lw_probs
    else:
        best_preds, best_probs_arr = stack_preds, stack_probs

    print("\n" + "="*60)
    print(f"  BEST ENSEMBLE: {best_strategy}  (F1={best_f1:.4f})")
    print("="*60)
    compute_metrics(y_test, best_preds, best_probs_arr, verbose=True)

    # ── Full comparison table ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL COMPARISON TABLE (Phase 3)")
    print("="*60)
    baseline_cnn_f1 = results["Individual_CNN"]
    print(f"\n  {'Model':<30} {'Macro F1':>10}  {'vs CNN':>8}")
    print(f"  {'-'*52}")
    for name, f1 in results.items():
        delta = f1 - baseline_cnn_f1
        marker = " ← best" if f1 == max(results.values()) else ""
        print(f"  {name:<30} {f1:>10.4f}  {delta:>+8.4f}{marker}")

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs(cfg.paths.output_dir, exist_ok=True)
    out_path = os.path.join(cfg.paths.output_dir, "phase3_ensemble_results.txt")
    with open(out_path, "w") as f:
        f.write("Phase 3 — Ensemble Results\n" + "="*40 + "\n\n")
        for name, val in results.items():
            f.write(f"{name}: {val:.4f}\n")
        f.write(f"\nBest ensemble: {best_strategy}  F1={best_f1:.4f}\n")
        f.write(f"Best individual: Wav2Vec2  F1={results['Individual_Wav2Vec2']:.4f}\n")
        f.write(f"Improvement over best individual: {best_f1 - results['Individual_Wav2Vec2']:+.4f}\n")
        f.write(f"Improvement over CNN baseline: {best_f1 - baseline_cnn_f1:+.4f}\n")

    print(f"\n  Results saved → {out_path}")
    print("\n[DONE] Phase 3 Ensemble Complete.\n")
    print("Next: python ensemble/significance_test.py  (McNemar's test)")


if __name__ == "__main__":
    main()