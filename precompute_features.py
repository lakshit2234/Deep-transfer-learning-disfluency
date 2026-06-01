"""
precompute_features.py
======================
Pre-computes log-Mel spectrograms for all 26,441 clips once
and saves them as .npy files to data/mels/.

Run ONCE before training. After this, training loads .npy
files instead of WAV → mel pipeline, making each epoch
10-20x faster (especially with num_workers=0 on Windows).

Usage:
    python precompute_features.py

Output:
    data/mels/<clip_stem>.npy    shape: (1, 128, 301) float32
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

# ── Config ─────────────────────────────────────────────────
cfg      = OmegaConf.load("config/config.yaml")
MELS_DIR = Path("data/mels")
MELS_DIR.mkdir(parents=True, exist_ok=True)

SR         = cfg.dataset.sample_rate          # 16000
N_SAMPLES  = int(SR * cfg.dataset.clip_duration)  # 48000
fc         = cfg.features

mel_transform = T.MelSpectrogram(
    sample_rate = SR,
    n_fft       = fc.n_fft,
    hop_length  = fc.hop_length,
    win_length  = fc.win_length,
    n_mels      = fc.n_mels,
    f_min       = fc.fmin,
    f_max       = fc.fmax,
    power       = 2.0,
)
amplitude_to_db = T.AmplitudeToDB(stype="power", top_db=80)


def wav_to_melspec(path: str) -> np.ndarray:
    """Load WAV → normalised log-mel spectrogram (1, 128, 301) float32."""
    waveform, sr = torchaudio.load(path)

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if sr != SR:
        waveform = torchaudio.functional.resample(waveform, sr, SR)

    # Pad / trim to exactly 3 seconds
    n = waveform.shape[-1]
    if n < N_SAMPLES:
        waveform = torch.nn.functional.pad(waveform, (0, N_SAMPLES - n))
    elif n > N_SAMPLES:
        waveform = waveform[..., :N_SAMPLES]

    # Log-mel spectrogram
    mel = amplitude_to_db(mel_transform(waveform))   # (1, 128, T)

    # Per-clip normalisation
    mean = mel.mean()
    std  = mel.std()
    if std > 1e-6:
        mel = (mel - mean) / std
    else:
        mel = mel - mean  # silent clip: centre at zero, leave as-is

    return mel.numpy().astype(np.float32)   # (1, 128, 301)


def main():
    df = pd.read_csv(cfg.paths.manifest)
    print(f"\nPre-computing mel spectrograms for {len(df):,} clips...")
    print(f"Saving to: {MELS_DIR}\n")

    skipped = 0
    failed  = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing mels"):
        clip_path = row["clip_path"]
        stem      = Path(clip_path).stem           # e.g. "0_723"
        out_path  = MELS_DIR / f"{stem}.npy"

        # Skip already computed
        if out_path.exists():
            skipped += 1
            continue

        try:
            mel = wav_to_melspec(clip_path)
            np.save(out_path, mel)
        except Exception as e:
            failed += 1

    total_done = len(df) - failed
    print(f"\n{'='*50}")
    print(f"  Pre-computation complete")
    print(f"{'='*50}")
    print(f"  Computed : {total_done - skipped:,}")
    print(f"  Skipped  : {skipped:,}  (already existed)")
    print(f"  Failed   : {failed:,}")
    print(f"\n  Disk usage: ~{total_done * 301 * 128 * 4 / 1e9:.2f} GB")
    print(f"\nNext: run  python training/train_baseline.py")


if __name__ == "__main__":
    main()