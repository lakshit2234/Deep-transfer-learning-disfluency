"""
build_manifest_v2.py
====================
Builds the single manifest shared by ALL models, with an EPISODE-DISJOINT split.

Input : data/manifest_v2_raw.csv   (from extract_sep28k_v2.py)
Output: data/manifest_v2.csv       (clip_path, class_label, duration_s, dataset_tag,
                                    show, episode_key, split)

Label rule is IDENTICAL to the original setup_dataset.py:
    >= 2 of 3 annotators, priority
    Block > Prolongation > SoundRep > WordRep > Interjection > NoStutteredWords
    no majority label -> discarded

Split: whole episodes go to train / val / test (70 / 15 / 15 of clips), so no
episode (and therefore no speaker/session) appears in two splits. The partition
is the best of N random episode permutations: the one whose class proportions in
val and test are closest to the overall proportions. Fixed seed -> reproducible.

Usage:
    python build_manifest_v2.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RAW = PROJECT_ROOT / "data" / "manifest_v2_raw.csv"
OUT = PROJECT_ROOT / "data" / "manifest_v2.csv"

PRIORITY = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection", "NoStutteredWords"]
LABEL_MAP = {
    "Block": "Block", "Prolongation": "Prolongation",
    "SoundRep": "SoundRepetition", "WordRep": "WordRepetition",
    "Interjection": "Interjection", "NoStutteredWords": "NoStutter",
}
CLASS_NAMES = ["NoStutter", "Interjection", "Block", "Prolongation",
               "WordRepetition", "SoundRepetition"]
THRESH = 2
FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_class(row) -> str:
    for lab in PRIORITY:
        if row[lab] >= THRESH:
            return LABEL_MAP[lab]
    return "DISCARD"


def split_episodes(df: pd.DataFrame, seed: int, n_tries: int):
    eps = sorted(df["episode_key"].unique())
    cls_idx = df["class_label"].map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    ep_idx = df["episode_key"].map({e: i for i, e in enumerate(eps)}).values
    M = np.zeros((len(eps), len(CLASS_NAMES)))
    np.add.at(M, (ep_idx, cls_idx), 1)            # episode x class counts
    tot = M.sum(0)
    p_all = tot / tot.sum()
    n_clips = M.sum(1)
    T = n_clips.sum()

    rng = np.random.default_rng(seed)
    best, best_score, best_assign = None, np.inf, None
    for _ in range(n_tries):
        perm = rng.permutation(len(eps))
        cum = np.cumsum(n_clips[perm])
        assign = np.where(cum <= FRACS["train"] * T, 0,
                 np.where(cum <= (FRACS["train"] + FRACS["val"]) * T, 1, 2))
        parts = [M[perm][assign == k].sum(0) for k in range(3)]
        if min(p.sum() for p in parts) == 0:
            continue
        # clip-share error + class-proportion error in val and test
        share = [parts[k].sum() / T for k in range(3)]
        e_share = sum(abs(share[k] - f) for k, f in enumerate(FRACS.values()))
        e_cls = sum(np.abs(parts[k] / parts[k].sum() - p_all).max() for k in (1, 2))
        score = e_cls + 2 * e_share
        if score < best_score:
            best_score, best_assign = score, (perm, assign)
    perm, assign = best_assign
    names = np.array(["train", "val", "test"])
    return {eps[perm[i]]: names[assign[i]] for i in range(len(eps))}, best_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tries", type=int, default=5000)
    args = ap.parse_args()

    raw = pd.read_csv(RAW)
    raw.columns = [c.strip() for c in raw.columns]
    print(f"Raw extracted clips      : {len(raw):,}")
    print(f"Episodes with clips      : {raw['episode_key'].nunique()}")

    raw["class_label"] = raw.apply(assign_class, axis=1)
    kept = raw[raw["class_label"] != "DISCARD"].copy()
    print(f"After majority-vote rule : {len(kept):,}  (discarded {len(raw) - len(kept):,})")

    # --- supplemental labels (for the Methods paragraph, Reviewer 3) ----------
    print("\nSupplemental annotator labels among KEPT clips (>=2 of 3 votes):")
    for col in ["Unsure", "PoorAudioQuality", "DifficultToUnderstand",
                "NaturalPause", "Music", "NoSpeech"]:
        if col in kept.columns:
            n = int((kept[col] >= THRESH).sum())
            print(f"  {col:22s}: {n:6,}  ({100 * n / len(kept):.1f}%)")

    # --- split ----------------------------------------------------------------
    emap, score = split_episodes(kept, args.seed, args.tries)
    kept["split"] = kept["episode_key"].map(emap)
    kept["show"] = kept["Show"]
    kept["duration_s"] = 3.0
    kept["dataset_tag"] = "SEP-28k"

    # hard guarantee: no episode in two splits
    chk = kept.groupby("episode_key")["split"].nunique()
    assert (chk == 1).all(), "episode leaked across splits"
    print(f"\nSplit search score (lower better): {score:.4f}")

    # --- report ---------------------------------------------------------------
    tab = pd.crosstab(kept["class_label"], kept["split"]).reindex(CLASS_NAMES)
    tab = tab[["train", "val", "test"]]
    tab["total"] = tab.sum(axis=1)
    tab.loc["TOTAL"] = tab.sum()
    print("\nClips per class and split:")
    print(tab.to_string())
    print("\nEpisodes per split:",
          {k: int(v) for k, v in kept.groupby("split")["episode_key"].nunique().items()})
    print("\nClips per show and split:")
    print(pd.crosstab(kept["show"], kept["split"])[["train", "val", "test"]].to_string())
    print("\nClips per show and class:")
    print(pd.crosstab(kept["show"], kept["class_label"])[CLASS_NAMES].to_string())

    cnt = kept[kept["split"] == "train"]["class_label"].value_counts().reindex(CLASS_NAMES)
    w = len(kept[kept["split"] == "train"]) / (6 * cnt)
    print("\nTRAIN inverse-frequency weights  w_k = N / (6 N_k):")
    print({c: round(float(w[c]), 3) for c in CLASS_NAMES})

    cols = ["clip_path", "class_label", "duration_s", "dataset_tag",
            "show", "episode_key", "split"]
    kept[cols].to_csv(OUT, index=False)
    print(f"\nManifest -> {OUT}")


if __name__ == "__main__":
    main()
