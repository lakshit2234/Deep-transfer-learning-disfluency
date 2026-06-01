"""
download_sep28k.py
==================
Drop-in replacement for Apple's download_audio.py
Fixes:
  - numpy 2.x delimiter bug (', ' is invalid in new numpy)
  - SEP-28k_episodes.csv has NO header row

Column layout (no header):
  col 0 : show_name
  col 1 : episode_id
  col 2 : url
  col 3 : keycode
  col 4 : index

Usage:
    python download_sep28k.py

Saves WAVs to:  data/wavs/
"""

import os
import sys
import subprocess
import urllib.request
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
EPISODES_CSV = PROJECT_ROOT / "data" / "sep28k_repo" / "SEP-28k_episodes.csv"
WAVS_DIR     = PROJECT_ROOT / "data" / "wavs"
WAVS_DIR.mkdir(parents=True, exist_ok=True)


def download_and_convert(url: str, out_path: Path) -> bool:
    """
    Download audio from URL and convert to 16kHz mono WAV via ffmpeg.
    Returns True on success, False on failure.
    """
    tmp_path = out_path.with_suffix(".tmp_download")
    try:
        # Download raw file
        urllib.request.urlretrieve(url, tmp_path)

        # Convert to 16kHz mono WAV
        cmd = [
            "ffmpeg", "-y",
            "-i", str(tmp_path),
            "-ar", "16000",       # 16kHz sample rate
            "-ac", "1",           # mono
            "-vn",                # no video
            str(out_path)
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        tmp_path.unlink(missing_ok=True)
        return result.returncode == 0

    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        print(f"\n  [WARN] Failed: {url} → {e}")
        return False


def main():
    # ── Load episodes CSV — NO header row ─────────────────
    # Column layout: [show_name, episode_id, url, keycode, idx]
    print(f"\nLoading episodes from:\n  {EPISODES_CSV}\n")

    df = pd.read_csv(
        EPISODES_CSV,
        header=None,
        names=["show_name", "episode_id", "url", "keycode", "idx"],
        skipinitialspace=True,
    )
    # Strip whitespace from all string columns
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    print(f"Total episodes : {len(df)}")
    print(f"Sample URL     : {df['url'].iloc[0]}")
    print(f"Sample ID      : {df['episode_id'].iloc[0]}\n")

    url_col = "url"
    id_col  = "episode_id"

    # ── Download loop ──────────────────────────────────────
    success_count = 0
    skip_count    = 0
    fail_count    = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading episodes"):
        url     = str(row[url_col]).strip()
        ep_id   = str(row[id_col]).strip().replace("/", "_").replace(" ", "_")
        out_wav = WAVS_DIR / f"{ep_id}.wav"

        # Skip already downloaded
        if out_wav.exists() and out_wav.stat().st_size > 10_000:
            skip_count += 1
            continue

        ok = download_and_convert(url, out_wav)
        if ok:
            success_count += 1
        else:
            fail_count += 1

    # ── Summary ────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"  Download Summary")
    print(f"{'='*50}")
    print(f"  Downloaded  : {success_count}")
    print(f"  Skipped     : {skip_count}  (already existed)")
    print(f"  Failed      : {fail_count}")
    print(f"  WAVs saved  → {WAVS_DIR}")
    print(f"\nNext step: run  python setup_dataset.py --skip-download")


if __name__ == "__main__":
    main()