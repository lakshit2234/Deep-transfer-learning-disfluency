"""
analyze_seeds.py
================
Multi-seed summary. Re-uses analyze_v2.py (must be in the same folder).

For every seed (default 42 43 44) and every model it computes the test metrics
from outputs_v2/preds_*_s{seed}_{val,test}.npz, fits the ensemble weights on
that seed's VALIDATION predictions only, and then reports:
  - per-seed table
  - mean +/- SD (sample SD, ddof=1) across seeds
  - per-class F1, mean +/- SD
  - per-seed paired differences in macro F1 (Wav2Vec2 FT - BiLSTM, - CNN,
    Ensemble - Wav2Vec2 FT) and in how many seeds the sign is positive

Note: the split is fixed, so the spread covers TRAINING randomness (init,
augmentation, sampling order) but NOT a different choice of test episodes.
The episode-cluster bootstrap in analyze_v2.py covers the latter.

Usage:  python analyze_seeds.py                 # seeds 42 43 44
        python analyze_seeds.py --seeds 42 43
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_v2 as A

OUT = Path("outputs_v2") / "analysis"
KEYS = ["macro_f1", "uar", "acc", "kappa", "auc_macro", "ap_macro", "ece"]


def one_seed(seed):
    tags = [t for t, _ in A.MODELS if (A.OUT_DIR / f"preds_{t}_s{seed}_test.npz").exists()]
    te = {t: A.load(t, seed, "test") for t in tags}
    va = {t: A.load(t, seed, "val") for t in tags}
    y_te, y_va = te[tags[0]][0], va[tags[0]][0]
    for t in tags[1:]:
        assert np.array_equal(te[t][0], y_te) and np.array_equal(te[t][2], te[tags[0]][2])
        assert np.array_equal(va[t][0], y_va) and np.array_equal(va[t][2], va[tags[0]][2])
    pte = {t: te[t][1] for t in tags}
    pva = {t: va[t][1] for t in tags}
    (gw, gf), (nw, nf) = A.fit_weights([pva[t] for t in tags], y_va)
    w = nw if nf > gf + 1e-9 else gw
    pte["ensemble"] = A.ens_prob([pte[t] for t in tags], w)
    res = {t: A.full_metrics(y_te, pte[t]) for t in pte}
    return res, w, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = dict(A.MODELS); names["ensemble"] = "Ensemble"

    per = {}
    weights = {}
    for s in args.seeds:
        per[s], weights[s], tags = one_seed(s)

    models = list(per[args.seeds[0]])
    rows = []
    for s in args.seeds:
        for m in models:
            r = per[s][m]
            rows.append({"seed": s, "model": names[m], **{k: r[k] for k in KEYS}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seeds_per_seed.csv", index=False)

    agg = []
    for m in models:
        sub = df[df["model"] == names[m]]
        row = {"model": names[m], "n_seeds": len(sub)}
        for k in KEYS:
            row[k + "_mean"] = sub[k].mean()
            row[k + "_sd"] = sub[k].std(ddof=1) if len(sub) > 1 else np.nan
        agg.append(row)
    agg = pd.DataFrame(agg)
    agg.to_csv(OUT / "seeds_mean_sd.csv", index=False)

    cls = {}
    for m in models:
        arr = np.stack([per[s][m]["f1"] for s in args.seeds])
        cls[names[m]] = [f"{arr[:, k].mean():.3f} ± {arr[:, k].std(ddof=1) if len(arr) > 1 else float('nan'):.3f}"
                         for k in range(A.K)]
    cls = pd.DataFrame(cls, index=A.CLASS_NAMES)
    cls.to_csv(OUT / "seeds_per_class_f1.csv")

    diffs = []
    for a, b in [("w2v_ft", "bilstm"), ("w2v_ft", "cnn"), ("bilstm", "cnn"), ("ensemble", "w2v_ft")]:
        d = np.array([per[s][a]["macro_f1"] - per[s][b]["macro_f1"] for s in args.seeds])
        diffs.append({"A - B": f"{names[a]} - {names[b]}",
                      **{f"s{s}": round(float(v), 4) for s, v in zip(args.seeds, d)},
                      "mean": round(float(d.mean()), 4),
                      "sd": round(float(d.std(ddof=1)), 4) if len(d) > 1 else np.nan,
                      "seeds_A>B": f"{int((d > 0).sum())}/{len(d)}"})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "seeds_paired_diffs.csv", index=False)

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    show = agg.copy()
    pretty = pd.DataFrame({"model": show["model"], "seeds": show["n_seeds"]})
    for k in KEYS:
        pretty[k] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(show[k + "_mean"], show[k + "_sd"])]
    lines = ["=" * 78, f"MULTI-SEED SUMMARY, seeds {args.seeds} (fixed split; SD = sample SD over seeds)",
             "=" * 78, "", "Per seed:", df.round(4).to_string(index=False), "",
             "Mean ± SD:", pretty.to_string(index=False), "",
             "Per-class F1, mean ± SD:", cls.to_string(), "",
             "Paired macro-F1 differences per seed:", diffs.to_string(index=False), "",
             "Ensemble weights per seed (" + " / ".join(names[t] for t in tags) + "):"]
    for s in args.seeds:
        lines.append(f"  seed {s}: {np.round(weights[s], 3).tolist()}")
    txt = "\n".join(lines)
    (OUT / "seeds_summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
