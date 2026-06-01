"""
setup_dataset.py
================
Unified SEP-28k Dataset Setup Script
  - Downloads podcast audio via Apple's official download_audio.py
  - Extracts 3-second clips via Apple's extract_clips.py
  - Verifies clip integrity
  - Prints full dataset statistics (class distribution, duration, etc.)

Usage:
    python setup_dataset.py

Expected folder structure after running:
    data/
    ├── sep28k_repo/          ← cloned Apple repo (CSVs + download scripts)
    ├── wavs/                 ← downloaded full podcast .wav files
    └── clips/                ← extracted 3-second clips (what we train on)
        ├── Prolongation/
        ├── Block/
        ├── SoundRepetition/
        ├── WordRepetition/
        ├── Interjection/
        └── NoStutter/

Run time: 2–6 hours depending on internet speed (~23 hours of audio total)
"""

import os
import sys
import subprocess
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import shutil

# ─────────────────────────────────────────────────────────────
# PATHS  (edit only if your structure differs)
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent
REPO_DIR      = PROJECT_ROOT / "data" / "sep28k_repo"
WAVS_DIR      = PROJECT_ROOT / "data" / "wavs"
CLIPS_DIR     = PROJECT_ROOT / "data" / "clips"

EPISODES_CSV  = REPO_DIR / "SEP-28k_episodes.csv"
LABELS_CSV    = REPO_DIR / "SEP-28k_labels.csv"

# Fluencybank (bonus ~4k clips) — optional but recommended
FB_EPISODES_CSV = REPO_DIR / "fluencybank_episodes.csv"
FB_LABELS_CSV   = REPO_DIR / "fluencybank_labels.csv"

# Label columns in SEP-28k_labels.csv (majority vote ≥ 2 out of 3 annotators)
LABEL_COLS = [
    "Prolongation",
    "Block",
    "SoundRep",
    "WordRep",
    "Interjection",
    "NoStutteredWords",
]

# Map to our 5+1 class names
LABEL_MAP = {
    "Prolongation":     "Prolongation",
    "Block":            "Block",
    "SoundRep":         "SoundRepetition",
    "WordRep":          "WordRepetition",
    "Interjection":     "Interjection",
    "NoStutteredWords": "NoStutter",
}

MAJORITY_THRESHOLD = 2   # ≥ 2 of 3 annotators → positive label


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def banner(msg: str):
    print("\n" + "=" * 60)
    print(f"  {msg}")
    print("=" * 60)


def check_ffmpeg():
    """Abort early if ffmpeg is missing — Apple's scripts need it."""
    banner("Checking ffmpeg")
    if shutil.which("ffmpeg") is None:
        print("[ERROR] ffmpeg not found in PATH.")
        print("Install it with:  winget install ffmpeg")
        print("Then restart your terminal and re-run this script.")
        sys.exit(1)
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    version_line = result.stdout.splitlines()[0] if result.stdout else "unknown"
    print(f"[OK] ffmpeg found: {version_line}")


def check_repo():
    """Make sure the Apple repo was cloned correctly."""
    banner("Checking SEP-28k repo")
    if not REPO_DIR.exists():
        print(f"[ERROR] Repo not found at: {REPO_DIR}")
        print("Run:  git clone https://github.com/apple/ml-stuttering-events-dataset.git data/sep28k_repo")
        sys.exit(1)
    for f in [EPISODES_CSV, LABELS_CSV]:
        if not f.exists():
            print(f"[ERROR] Missing file: {f}")
            sys.exit(1)
    print(f"[OK] Repo found at: {REPO_DIR}")
    print(f"[OK] Episodes CSV : {EPISODES_CSV}")
    print(f"[OK] Labels CSV   : {LABELS_CSV}")


def run_download(episodes_csv: Path, wavs_dir: Path):
    """Run Apple's download_audio.py."""
    banner(f"Downloading audio → {wavs_dir}")
    wavs_dir.mkdir(parents=True, exist_ok=True)
    download_script = REPO_DIR / "download_audio.py"

    if not download_script.exists():
        print(f"[ERROR] download_audio.py not found in repo: {download_script}")
        sys.exit(1)

    cmd = [
        sys.executable,
        str(download_script),
        "--episodes", str(episodes_csv),
        "--wavs",     str(wavs_dir),
    ]
    print(f"Running: {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)
    print("[OK] Audio download complete.")


def run_extraction(labels_csv: Path, wavs_dir: Path, clips_dir: Path):
    """Run Apple's extract_clips.py."""
    banner(f"Extracting 3-second clips → {clips_dir}")
    clips_dir.mkdir(parents=True, exist_ok=True)
    extract_script = REPO_DIR / "extract_clips.py"

    if not extract_script.exists():
        print(f"[ERROR] extract_clips.py not found in repo: {extract_script}")
        sys.exit(1)

    cmd = [
        sys.executable,
        str(extract_script),
        "--labels", str(labels_csv),
        "--wavs",   str(wavs_dir),
        "--clips",  str(clips_dir),
    ]
    print(f"Running: {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)
    print("[OK] Clip extraction complete.")


def assign_class(row: pd.Series) -> str:
    """
    Assign a single class label using majority vote (≥ 2/3 annotators).
    Priority order mirrors clinical importance:
      Block > Prolongation > SoundRepetition > WordRepetition > Interjection > NoStutter
    If multiple disfluency types are positive, pick highest priority.
    Clips with no majority label are discarded (noisy annotations).
    """
    priority = [
        "Block",
        "Prolongation",
        "SoundRep",
        "WordRep",
        "Interjection",
        "NoStutteredWords",
    ]
    for label in priority:
        if row.get(label, 0) >= MAJORITY_THRESHOLD:
            return LABEL_MAP[label]
    return "DISCARD"   # no majority → remove from training


def build_manifest(labels_csv: Path, clips_dir: Path, tag: str) -> pd.DataFrame:
    """
    Build a clean manifest CSV:
        clip_path | class_label | duration_s | dataset_tag
    """
    banner(f"Building manifest [{tag}]")
    df = pd.read_csv(labels_csv)
    print(f"  Raw annotations: {len(df):,} rows")

    # Assign single class label
    df["class_label"] = df.apply(assign_class, axis=1)
    df_clean = df[df["class_label"] != "DISCARD"].copy()
    print(f"  After majority-vote filtering: {len(df_clean):,} clips")

    # Build clip paths — naming matches extract_sep28k.py: {EpId}_{int(Start/44100)}.wav
    def make_path(row):
        start_sec = int(float(row['Start']) / 44100.0)
        fname = f"{row['EpId']}_{start_sec}.wav"
        return str(clips_dir / fname)

    df_clean["clip_path"] = df_clean.apply(make_path, axis=1)
    df_clean["duration_s"] = 3.0   # all SEP-28k clips are exactly 3 seconds
    df_clean["dataset_tag"] = tag

    # Keep only what we need
    manifest = df_clean[["clip_path", "class_label", "duration_s", "dataset_tag"]].reset_index(drop=True)
    return manifest


def verify_clips(manifest: pd.DataFrame) -> pd.DataFrame:
    """Remove rows where the .wav file is missing on disk."""
    banner("Verifying clip files on disk")
    exists_mask = manifest["clip_path"].apply(lambda p: Path(p).exists())
    missing = (~exists_mask).sum()
    if missing > 0:
        print(f"  [WARN] {missing:,} clips missing from disk — removing from manifest.")
    manifest = manifest[exists_mask].reset_index(drop=True)
    print(f"  [OK] {len(manifest):,} clips verified.")
    return manifest


def print_statistics(manifest: pd.DataFrame):
    """Print IEEE-grade dataset statistics."""
    banner("Dataset Statistics")

    total = len(manifest)
    print(f"\n  Total clips   : {total:,}")
    print(f"  Total duration: {total * 3 / 3600:.1f} hours\n")

    print(f"  {'Class':<20} {'Count':>8} {'%':>7}  {'Bar'}")
    print(f"  {'-'*55}")

    class_counts = manifest["class_label"].value_counts()
    max_count = class_counts.max()

    for cls, cnt in class_counts.items():
        pct = cnt / total * 100
        bar = "█" * int(30 * cnt / max_count)
        print(f"  {cls:<20} {cnt:>8,} {pct:>6.1f}%  {bar}")

    # Imbalance ratio
    minority = class_counts.min()
    majority = class_counts.max()
    print(f"\n  Imbalance ratio (majority/minority): {majority/minority:.1f}x")
    print(f"  → Will apply class-weighted loss + SMOTE in training.\n")

    # Dataset split preview
    print(f"  Recommended split:")
    print(f"    Train      : {int(total*0.70):,}  (70%)")
    print(f"    Validation : {int(total*0.15):,}  (15%)")
    print(f"    Test       : {int(total*0.15):,}  (15%)")

    # Source breakdown
    if "dataset_tag" in manifest.columns:
        print(f"\n  Source breakdown:")
        for tag, cnt in manifest["dataset_tag"].value_counts().items():
            print(f"    {tag:<20}: {cnt:,} clips")


def save_manifest(manifest: pd.DataFrame):
    """Save master manifest to data/manifest.csv."""
    out_path = PROJECT_ROOT / "data" / "manifest.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False)
    print(f"\n  [OK] Manifest saved → {out_path}")
    print(f"       {len(manifest):,} rows × {len(manifest.columns)} columns")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SEP-28k Dataset Setup Script")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip audio download (use if wavs/ already exists)"
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip clip extraction (use if clips/ already exists)"
    )
    parser.add_argument(
        "--include-fluencybank",
        action="store_true",
        help="Also download and include FluencyBank (~4k additional clips)"
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip all downloads, just rebuild manifest and print stats"
    )
    args = parser.parse_args()

    # ── Pre-flight checks ──────────────────────────────────
    check_ffmpeg()
    check_repo()

    if not args.stats_only:

        # ── SEP-28k download ───────────────────────────────
        if not args.skip_download:
            run_download(EPISODES_CSV, WAVS_DIR)
        else:
            print("\n[SKIP] Audio download skipped.")

        # ── SEP-28k extraction ─────────────────────────────
        if not args.skip_extraction:
            run_extraction(LABELS_CSV, WAVS_DIR, CLIPS_DIR)
        else:
            print("\n[SKIP] Clip extraction skipped.")

        # ── FluencyBank (optional) ─────────────────────────
        if args.include_fluencybank:
            if FB_EPISODES_CSV.exists() and FB_LABELS_CSV.exists():
                fb_wavs  = PROJECT_ROOT / "data" / "fb_wavs"
                fb_clips = PROJECT_ROOT / "data" / "fb_clips"
                if not args.skip_download:
                    run_download(FB_EPISODES_CSV, fb_wavs)
                if not args.skip_extraction:
                    run_extraction(FB_LABELS_CSV, fb_wavs, fb_clips)
            else:
                print("[WARN] FluencyBank CSVs not found — skipping.")

    # ── Build manifests ────────────────────────────────────
    manifest_sep = build_manifest(LABELS_CSV, CLIPS_DIR, tag="SEP-28k")
    manifest_sep = verify_clips(manifest_sep)

    all_manifests = [manifest_sep]

    if args.include_fluencybank and FB_LABELS_CSV.exists():
        fb_clips = PROJECT_ROOT / "data" / "fb_clips"
        manifest_fb = build_manifest(FB_LABELS_CSV, fb_clips, tag="FluencyBank")
        manifest_fb = verify_clips(manifest_fb)
        all_manifests.append(manifest_fb)

    import pandas as pd_inner
    final_manifest = pd_inner.concat(all_manifests, ignore_index=True)

    # ── Stats + Save ───────────────────────────────────────
    print_statistics(final_manifest)
    save_manifest(final_manifest)

    banner("Setup Complete")
    print("\n  Next step: run  python setup_dataset.py --stats-only")
    print("  to verify manifest anytime without re-downloading.\n")
    print("  Then say 'Start Phase 1' to begin model training code.\n")


if __name__ == "__main__":
    main()