"""
precompute_features_v2.py
=========================
Same mel pipeline as precompute_features.py (identical transform, per-clip
normalisation), but reads data/manifest_v2.csv and writes to data/mels_v2/
so the old (invalid) cache is never mixed with the corrected one.
Failures are printed, not swallowed.

Usage:
    python precompute_features_v2.py
Output:
    data/mels_v2/<clip_stem>.npy    shape (1, 128, 301) float32
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf

cfg = OmegaConf.load("config/config.yaml")
MANIFEST = Path("data/manifest_v2.csv")
MELS_DIR = Path("data/mels_v2")
MELS_DIR.mkdir(parents=True, exist_ok=True)

SR = cfg.dataset.sample_rate
N_SAMPLES = int(SR * cfg.dataset.clip_duration)
fc = cfg.features

mel_transform = T.MelSpectrogram(
    sample_rate=SR, n_fft=fc.n_fft, hop_length=fc.hop_length,
    win_length=fc.win_length, n_mels=fc.n_mels, f_min=fc.fmin,
    f_max=fc.fmax, power=2.0,
)
amplitude_to_db = T.AmplitudeToDB(stype="power", top_db=80)


def wav_to_melspec(path: str) -> np.ndarray:
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SR:
        waveform = torchaudio.functional.resample(waveform, sr, SR)
    n = waveform.shape[-1]
    if n < N_SAMPLES:
        waveform = torch.nn.functional.pad(waveform, (0, N_SAMPLES - n))
    elif n > N_SAMPLES:
        waveform = waveform[..., :N_SAMPLES]
    mel = amplitude_to_db(mel_transform(waveform))
    mean, std = mel.mean(), mel.std()
    mel = (mel - mean) / std if std > 1e-6 else mel - mean
    return mel.numpy().astype(np.float32)


def main():
    df = pd.read_csv(MANIFEST)
    print(f"\nPre-computing mels for {len(df):,} clips -> {MELS_DIR}\n")
    done = skipped = failed = 0
    errors = []
    for clip_path in tqdm(df["clip_path"], desc="Computing mels"):
        out = MELS_DIR / f"{Path(clip_path).stem}.npy"
        if out.exists():
            skipped += 1
            continue
        try:
            np.save(out, wav_to_melspec(clip_path))
            done += 1
        except Exception as e:
            failed += 1
            if len(errors) < 5:
                errors.append(f"{clip_path}: {e}")
    print("\n" + "=" * 50)
    print(f"  Computed : {done:,}\n  Skipped  : {skipped:,}\n  Failed   : {failed:,}")
    for e in errors:
        print("  ERR", e)
    n_files = len(list(MELS_DIR.glob("*.npy")))
    print(f"  .npy files in {MELS_DIR}: {n_files:,}  (manifest rows: {len(df):,})")


if __name__ == "__main__":
    main()
