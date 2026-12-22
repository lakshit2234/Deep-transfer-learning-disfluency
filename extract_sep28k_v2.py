"""
extract_sep28k_v2.py
====================
Fixed SEP-28k clip extraction.

Fixes two bugs in extract_sep28k.py:
  1. Start/Stop in SEP-28k_labels.csv are sample indices at 16 kHz
     (Stop - Start = 48000 for a 3 s clip). v1 divided by 44100, so clips
     were cut at 0.36x the true time -> audio did not match labels.
  2. EpId is only unique WITHIN a show (EpId 0 exists for up to 8 shows).
     v1 looked episodes up by EpId alone and named clips {EpId}_{sec}.wav,
     so clips were taken from the wrong show's episode and overwrote each
     other. v2 keys everything on (Show, EpId) and names clips
     {Show}_{EpId}_{ClipId}.wav.

Writes clips to data/clips_v2/ (old data/clips/ is left untouched) and a
raw manifest data/manifest_v2_raw.csv with the annotator counts for every
label, so the single-label rule can be applied in a separate, documented
step.

Usage:
    python extract_sep28k_v2.py            # extract all
    python extract_sep28k_v2.py --check 20 # only extract 20 clips, for a listening check
"""

import argparse
import subprocess
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_DIR     = PROJECT_ROOT / "data" / "sep28k_repo"
LABELS_CSV   = REPO_DIR / "SEP-28k_labels.csv"
EPISODES_CSV = REPO_DIR / "SEP-28k_episodes.csv"
WAVS_DIR     = PROJECT_ROOT / "data" / "wavs_v2"   # written by download_sep28k_v2.py
CLIPS_DIR    = PROJECT_ROOT / "data" / "clips_v2"
MANIFEST_OUT = PROJECT_ROOT / "data" / "manifest_v2_raw.csv"

LABEL_SR = 16000  # Start/Stop units in SEP-28k_labels.csv


def load_episodes() -> dict:
    """(show_abbrev, ep_idx) -> wav path."""
    df = pd.read_csv(
        EPISODES_CSV, header=None,
        names=["show_name", "episode_id", "url", "keycode", "idx"],
        skipinitialspace=True,
    )
    df = df.apply(lambda c: c.str.strip() if c.dtype == "object" else c)
    lookup = {}
    for _, r in df.iterrows():
        key = (str(r["keycode"]).strip(), int(r["idx"]))
        if key in lookup:
            raise ValueError(f"Duplicate episode key {key} in episodes CSV")
        # same naming as download_sep28k_v2.py: {keycode}_{idx}.wav
        lookup[key] = WAVS_DIR / f"{key[0]}_{key[1]}.wav"
    return lookup


def load_labels() -> pd.DataFrame:
    df = pd.read_csv(LABELS_CSV, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["Show"] = df["Show"].astype(str).str.strip()
    df["EpId"] = df["EpId"].astype(int)
    df["ClipId"] = df["ClipId"].astype(int)
    return df


def extract_clip(src: Path, start_s: float, dur_s: float, out: Path) -> bool:
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-i", str(src),            # -ss after -i: sample-accurate seek
           "-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}",
           "-ar", "16000", "-ac", "1", "-vn", str(out)]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    # 3 s, 16 kHz, mono, PCM16 = 96,044 bytes. Shorter = clip ran past end of episode.
    min_bytes = int(dur_s * 16000 * 2) - 200
    ok = r.returncode == 0 and out.exists() and out.stat().st_size >= min_bytes
    if not ok:
        out.unlink(missing_ok=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=0,
                    help="extract only N clips (listening check)")
    args = ap.parse_args()

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes()
    labels = load_labels()

    # Sanity: show abbreviations in labels must match episodes CSV keycodes
    label_shows = set(labels["Show"])
    ep_shows = {k[0] for k in episodes}
    if not label_shows <= ep_shows:
        raise ValueError(f"Shows in labels not in episodes CSV: "
                         f"{sorted(label_shows - ep_shows)} | episodes has {sorted(ep_shows)}")

    # Sanity: label units
    dur = labels["Stop"] - labels["Start"]
    assert (dur == 48000).mean() > 0.99, "Unexpected Start/Stop units"

    rows = labels if not args.check else labels.sample(args.check, random_state=0)
    manifest, n_ok, n_nowav, n_fail = [], 0, 0, 0
    missing = set()

    for _, r in tqdm(rows.iterrows(), total=len(rows), desc="Extracting"):
        key = (r["Show"], r["EpId"])
        src = episodes.get(key)
        if src is None or not src.exists() or src.stat().st_size < 10_000:
            n_nowav += 1; missing.add(key); continue

        start_s = r["Start"] / LABEL_SR
        dur_s   = (r["Stop"] - r["Start"]) / LABEL_SR
        out = CLIPS_DIR / f"{r['Show']}_{r['EpId']}_{r['ClipId']}.wav"

        ok = (out.exists() and out.stat().st_size >= 95_800) or \
             extract_clip(src, start_s, dur_s, out)
        if not ok:
            n_fail += 1; continue
        n_ok += 1
        rec = r.to_dict()
        rec["clip_path"] = str(out)
        rec["episode_key"] = f"{r['Show']}_{r['EpId']}"  # for episode-disjoint split
        manifest.append(rec)

    out_csv = MANIFEST_OUT if not args.check else MANIFEST_OUT.with_name("manifest_v2_check.csv")
    pd.DataFrame(manifest).to_csv(out_csv, index=False)

    print(f"\nExtracted/kept : {n_ok:,}")
    print(f"No episode WAV : {n_nowav:,}  ({len(missing)} episodes)")
    print(f"ffmpeg failed  : {n_fail:,}")
    print(f"Episodes used  : {pd.DataFrame(manifest)['episode_key'].nunique() if manifest else 0}")
    print(f"Manifest       : {out_csv}")


if __name__ == "__main__":
    main()
