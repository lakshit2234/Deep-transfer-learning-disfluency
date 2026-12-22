"""
listen_check.py - pick clips whose label is unambiguous, so you can listen
and confirm that audio matches the label.

Usage:  python listen_check.py
Reads data/manifest_v2_check.csv (written by extract_sep28k_v2.py --check N)
"""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
df = pd.read_csv(PROJECT_ROOT / "data" / "manifest_v2_check.csv")
df.columns = [c.strip() for c in df.columns]

want = ["Prolongation", "Block", "SoundRep", "WordRep", "Interjection", "NoStutteredWords"]
cols = [c for c in want if c in df.columns]
print("label columns found:", cols)

votes = df[cols]
df["top_label"] = votes.idxmax(axis=1)
df["top_votes"] = votes.max(axis=1)
df["clip_file"] = df["clip_path"].apply(lambda p: Path(p).name)

out = df.sort_values("top_votes", ascending=False)[
    ["clip_file", "top_label", "top_votes"]
]
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)
print(out.to_string(index=False))
