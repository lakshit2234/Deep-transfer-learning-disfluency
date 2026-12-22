"""
download_sep28k_v2.py
=====================
Fixed SEP-28k episode downloader.

Bug in v1: wav files were named after column 1 of SEP-28k_episodes.csv, which
is the SAME for every episode of a show. After the first episode of a show was
saved, every other episode of that show was skipped as "already downloaded".
Result: only 5 wav files on disk, all clips cut from the wrong audio.

v2 names each file {keycode}_{idx}.wav (e.g. HeStutters_3.wav), which is
unique per episode and matches (Show, EpId) in SEP-28k_labels.csv.

Also: timeouts, retries for transient errors, no retry for dead links
(403/404/410), a per-episode log (data/download_log_v2.csv), and a disk-space
guard. Safe to stop and re-run: finished files are skipped.

Usage:
    python download_sep28k_v2.py --limit 3     # test on 3 episodes
    python download_sep28k_v2.py               # all episodes
"""

import argparse
import csv
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
EPISODES_CSV = PROJECT_ROOT / "data" / "sep28k_repo" / "SEP-28k_episodes.csv"
WAVS_DIR     = PROJECT_ROOT / "data" / "wavs_v2"
LOG_CSV      = PROJECT_ROOT / "data" / "download_log_v2.csv"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
PERMANENT_HTTP = {400, 401, 403, 404, 410}
MIN_BYTES = 10_000
NEED_FREE_GB = 35


def fetch(url: str, dest: Path, timeout: int = 60) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def to_wav16k(src: Path, dst: Path) -> str:
    """Convert to 16 kHz mono wav. Returns '' on success, else the ffmpeg error."""
    p = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ar", "16000", "-ac", "1", "-vn", str(dst)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return "" if p.returncode == 0 else (p.stderr.strip()[:200] or "ffmpeg failed")


def process(url: str, out_wav: Path, tries: int = 3):
    """Returns (status, detail). status in ok / dead_link / net_error / convert_error."""
    raw = out_wav.with_suffix(".raw")
    part = out_wav.with_suffix(".part.wav")
    last = ""
    for attempt in range(tries):
        try:
            fetch(url, raw)
            err = to_wav16k(raw, part)
            if err:
                return "convert_error", err
            if part.stat().st_size < MIN_BYTES:
                return "convert_error", "output too small"
            os.replace(part, out_wav)
            return "ok", ""
        except urllib.error.HTTPError as e:
            if e.code in PERMANENT_HTTP:
                return "dead_link", f"HTTP {e.code}"
            last = f"HTTP {e.code}"
        except Exception as e:  # timeouts, DNS, connection reset ...
            last = f"{type(e).__name__}: {e}"[:200]
        finally:
            raw.unlink(missing_ok=True)
            part.unlink(missing_ok=True)
        time.sleep(3)
    return "net_error", last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only first N episodes (test)")
    ap.add_argument("--force", action="store_true", help="ignore the disk-space guard")
    args = ap.parse_args()

    WAVS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        EPISODES_CSV, header=None,
        names=["show_name", "episode_id", "url", "keycode", "idx"],
        skipinitialspace=True, encoding="utf-8", encoding_errors="replace")
    df = df.apply(lambda c: c.str.strip() if c.dtype == "object" else c)
    df["idx"] = df["idx"].astype(int)
    assert not df.duplicated(["keycode", "idx"]).any(), "keycode+idx not unique"
    print(f"Episodes in CSV : {len(df)}   (unique urls: {df['url'].nunique()})")

    if args.limit:
        df = df.head(args.limit)
    else:
        free_gb = shutil.disk_usage(WAVS_DIR).free / 1e9
        print(f"Free disk       : {free_gb:.0f} GB (need ~{NEED_FREE_GB} GB)")
        if free_gb < NEED_FREE_GB and not args.force:
            raise SystemExit("Not enough free disk. Free space or use --force.")

    new_log = not LOG_CSV.exists()
    counts = Counter()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as lf:
        w = csv.writer(lf)
        if new_log:
            w.writerow(["keycode", "idx", "url", "status", "detail", "wav"])
        for _, r in tqdm(df.iterrows(), total=len(df), desc="Episodes"):
            out = WAVS_DIR / f"{r['keycode']}_{r['idx']}.wav"
            if out.exists() and out.stat().st_size > MIN_BYTES:
                counts["skipped"] += 1
                continue
            status, detail = process(r["url"], out)
            counts[status] += 1
            w.writerow([r["keycode"], r["idx"], r["url"], status, detail,
                        out.name if status == "ok" else ""])
            lf.flush()

    have = sum(1 for p in WAVS_DIR.glob("*.wav") if p.stat().st_size > MIN_BYTES)
    print("\n" + "=" * 50)
    for k in ("ok", "skipped", "dead_link", "net_error", "convert_error"):
        print(f"  {k:14s}: {counts[k]}")
    print(f"  wavs on disk  : {have}   -> {WAVS_DIR}")
    print(f"  log           : {LOG_CSV}")


if __name__ == "__main__":
    main()
