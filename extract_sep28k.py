"""
extract_sep28k.py
=================
Drop-in replacement for Apple's extract_clips.py
Fixes the numpy 2.x delimiter bug and handles path mapping correctly.

Reads SEP-28k_labels.csv + SEP-28k_episodes.csv,
maps each annotation to its downloaded WAV, and extracts
3-second clips using ffmpeg.

Usage:
    python extract_sep28k.py

Reads  from : data/wavs/          (downloaded full episodes)
Saves  to   : data/clips/         (3-second clips)
"""

import subprocess
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ── Paths ──────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent
REPO_DIR      = PROJECT_ROOT / "data" / "sep28k_repo"
LABELS_CSV    = REPO_DIR / "SEP-28k_labels.csv"
EPISODES_CSV  = REPO_DIR / "SEP-28k_episodes.csv"
WAVS_DIR      = PROJECT_ROOT / "data" / "wavs"
CLIPS_DIR     = PROJECT_ROOT / "data" / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)


def load_episodes() -> dict:
    """
    Load episodes CSV (no header) and build a lookup:
        keycode  → wav_path   (primary key Apple uses)
        episode_id → wav_path (fallback)
    """
    df = pd.read_csv(
        EPISODES_CSV,
        header=None,
        names=["show_name", "episode_id", "url", "keycode", "idx"],
        skipinitialspace=True,
    )
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    lookup = {}
    for _, row in df.iterrows():
        ep_id   = str(row["episode_id"]).replace("/", "_").replace(" ", "_")
        keycode = str(row["keycode"]).strip()
        idx     = str(row["idx"]).strip()        # ← numeric EpId used in labels CSV
        wav     = WAVS_DIR / f"{ep_id}.wav"

        # EpId in labels CSV = numeric idx column (col 4)
        lookup[idx]      = wav
        lookup[keycode]  = wav
        lookup[ep_id]    = wav

    return lookup


def load_labels() -> pd.DataFrame:
    """
    Load SEP-28k_labels.csv with pandas.
    Apple's CSV has a header row here.
    Typical columns:
        EpId, ClipId, Start, Stop,
        Prolongation, Block, SoundRepetition,
        WordRepetition, Interjection, NoStutteredWords,
        Music, NaturalPause, NoSpeech, PoorAudioQuality
    """
    df = pd.read_csv(LABELS_CSV, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    print(f"Labels CSV columns : {list(df.columns)}")
    print(f"Total annotations  : {len(df):,}")
    return df


def extract_clip(src_wav: Path, start_sec: float, out_path: Path) -> bool:
    """
    Extract a 3-second clip starting at start_sec from src_wav.
    Uses ffmpeg stream copy where possible for speed.
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss",  str(start_sec),
        "-t",   "3.0",
        "-i",   str(src_wav),
        "-ar",  "16000",
        "-ac",  "1",
        "-vn",
        str(out_path)
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000


def main():
    print("\n" + "=" * 60)
    print("  SEP-28k Clip Extraction")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────
    episode_lookup = load_episodes()
    print(f"\nEpisode WAVs available on disk: "
          f"{sum(1 for v in episode_lookup.values() if v.exists() and v.stat().st_size > 10_000) // 2}")

    labels_df = load_labels()

    # ── Detect column names flexibly ───────────────────────
    col_lower = {c.lower(): c for c in labels_df.columns}

    epid_col  = col_lower.get("epid",  col_lower.get("episode_id", labels_df.columns[0]))
    start_col = col_lower.get("start", labels_df.columns[2])
    stop_col  = col_lower.get("stop",  labels_df.columns[3])

    print(f"\nUsing columns → EpId: '{epid_col}' | Start: '{start_col}' | Stop: '{stop_col}'")

    # ── Extraction loop ────────────────────────────────────
    success = 0
    skipped = 0
    no_wav  = 0
    failed  = 0

    missing_eps = set()

    for _, row in tqdm(labels_df.iterrows(), total=len(labels_df), desc="Extracting clips"):
        ep_id     = str(row[epid_col]).strip()
        start_sec = float(row[start_col]) / 44100.0   # samples @ 44100Hz → seconds

        # Build output filename: {EpId}_{start_int}.wav
        # This matches what setup_dataset.py manifest builder expects
        out_name = f"{ep_id}_{int(start_sec)}.wav"
        out_path = CLIPS_DIR / out_name

        # Skip already extracted
        if out_path.exists() and out_path.stat().st_size > 1000:
            skipped += 1
            continue

        # Find source WAV
        src_wav = episode_lookup.get(ep_id)
        if src_wav is None or not src_wav.exists() or src_wav.stat().st_size < 10_000:
            no_wav += 1
            missing_eps.add(ep_id)
            continue

        ok = extract_clip(src_wav, start_sec, out_path)
        if ok:
            success += 1
        else:
            failed += 1

    # ── Summary ────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Extraction Summary")
    print(f"{'=' * 60}")
    print(f"  Extracted   : {success:,}")
    print(f"  Skipped     : {skipped:,}  (already existed)")
    print(f"  No WAV      : {no_wav:,}   (episode not downloaded)")
    print(f"  Failed      : {failed:,}")
    print(f"  Clips saved → {CLIPS_DIR}")
    print(f"\n  Missing episode IDs ({len(missing_eps)} unique): "
          f"{list(missing_eps)[:5]}{'...' if len(missing_eps) > 5 else ''}")
    print(f"\nNext step: run  python setup_dataset.py --skip-download --skip-extraction")


if __name__ == "__main__":
    main()