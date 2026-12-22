"""
analyze_v2.py
=============
ONE script that recomputes every number in the paper from the saved
probabilities (outputs_v2/preds_*_s{SEED}_{val,test}.npz).

Per model (test set): macro F1, UAR, accuracy, Cohen's kappa, ROC-AUC (macro OvR),
    AP (macro + per class), ECE, per-class precision/recall/F1.
Ensemble: weights fitted on the VALIDATION set only (grid over the simplex, then
    Nelder-Mead refinement), evaluated on TEST. Equal-weight average also reported.
Baselines: majority class, chance levels.
Uncertainty: 95% percentile CIs, B = 2000, CLUSTER bootstrap that resamples whole
    EPISODES (clips from one episode are not independent).
Pairwise: paired cluster bootstrap on macro F1 (difference CI, two-sided p,
    Bonferroni), McNemar on ACCURACY (b, c, chi2 with continuity correction,
    exact-binomial p), Cohen's h on accuracy, prediction agreement.

Usage:
    python analyze_v2.py                 # seed 42
    python analyze_v2.py --seed 43
Outputs -> outputs_v2/analysis/
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2 as chi2_dist
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             roc_auc_score)

CLASS_NAMES = ["NoStutter", "Interjection", "Block", "Prolongation",
               "WordRepetition", "SoundRepetition"]
K = len(CLASS_NAMES)
MODELS = [("cnn", "CNN"), ("bilstm", "BiLSTM"), ("w2v_ft", "Wav2Vec2 FT")]
OUT_DIR = Path("outputs_v2")
MANIFEST = Path("data/manifest_v2.csv")
B = 2000


# ---------------------------------------------------------------- metrics
def confusion(y, p):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def prf(y, p):
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    rs, cs = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, cs, out=np.zeros(K), where=cs > 0)
    rec = np.divide(tp, rs, out=np.zeros(K), where=rs > 0)
    f1 = np.divide(2 * tp, rs + cs, out=np.zeros(K), where=(rs + cs) > 0)
    return prec, rec, f1, rs


def macro_f1(y, p):
    return prf(y, p)[2].mean()


def uar(y, p):
    prec, rec, f1, rs = prf(y, p)
    return rec[rs > 0].mean()


def ece(y, prob, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def full_metrics(y, prob):
    p = prob.argmax(1)
    onehot = np.eye(K)[y]
    ap_cls = np.array([average_precision_score(onehot[:, k], prob[:, k]) for k in range(K)])
    prec, rec, f1, rs = prf(y, p)
    return {
        "macro_f1": f1.mean(), "uar": uar(y, p), "acc": (p == y).mean(),
        "kappa": cohen_kappa_score(y, p),
        "auc_macro": roc_auc_score(y, prob, multi_class="ovr", average="macro"),
        "ap_macro": ap_cls.mean(), "ece": ece(y, prob),
        "ap_per_class": ap_cls, "precision": prec, "recall": rec, "f1": f1,
        "support": rs,
    }


# ---------------------------------------------------------------- ensemble
def ens_prob(probs, w):
    return sum(wi * pi for wi, pi in zip(w, probs))


def fit_weights(val_probs, y_val, step=0.05, seed=42):
    """Grid over the simplex + Nelder-Mead refinement. Uses VAL only."""
    m = len(val_probs)
    n = int(round(1 / step))
    best_w, best_f = None, -1.0
    for combo in itertools.product(range(n + 1), repeat=m - 1):
        if sum(combo) > n:
            continue
        w = np.array(list(combo) + [n - sum(combo)]) / n
        f = macro_f1(y_val, ens_prob(val_probs, w).argmax(1))
        if f > best_f + 1e-12:
            best_f, best_w = f, w
    grid = (best_w.copy(), best_f)

    def neg(theta):
        w = np.exp(theta - theta.max()); w /= w.sum()
        return -macro_f1(y_val, ens_prob(val_probs, w).argmax(1))
    rng = np.random.default_rng(seed)
    nm_w, nm_f = best_w, best_f
    for _ in range(10):
        theta0 = np.log(np.clip(best_w, 1e-3, None)) + rng.normal(0, 0.3, m)
        r = minimize(neg, theta0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
        w = np.exp(r.x - r.x.max()); w /= w.sum()
        if -r.fun > nm_f + 1e-9:
            nm_f, nm_w = -r.fun, w
    return grid, (nm_w, nm_f)


# ---------------------------------------------------------------- bootstrap
def cluster_indices(episodes, B, seed):
    eps = np.unique(episodes)
    groups = [np.where(episodes == e)[0] for e in eps]
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[i] for i in pick])


def bootstrap(y, preds, episodes, seed=42):
    """preds: dict name -> predicted labels. Returns per-model F1 samples."""
    names = list(preds)
    f1s = {n: np.empty(B) for n in names}
    accs = {n: np.empty(B) for n in names}
    for b, idx in enumerate(cluster_indices(episodes, B, seed)):
        for n in names:
            f1s[n][b] = macro_f1(y[idx], preds[n][idx])
            accs[n][b] = (y[idx] == preds[n][idx]).mean()
    return f1s, accs


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def mcnemar(y, p1, p2):
    c1, c2 = p1 == y, p2 == y
    b = int((c1 & ~c2).sum())      # model 1 right, model 2 wrong
    c = int((~c1 & c2).sum())      # model 1 wrong, model 2 right
    n = b + c
    stat = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_chi = chi2_dist.sf(stat, 1) if n > 0 else 1.0
    p_exact = binomtest(b, n, 0.5).pvalue if n > 0 else 1.0
    return b, c, stat, p_chi, p_exact


def cohens_h(a1, a2):
    return 2 * np.arcsin(np.sqrt(a1)) - 2 * np.arcsin(np.sqrt(a2))


# ---------------------------------------------------------------- main
def load(tag, seed, split):
    d = np.load(OUT_DIR / f"preds_{tag}_s{seed}_{split}.npz", allow_pickle=True)
    return d["y_true"], d["y_prob"], d["clip_path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--analysis_seed", type=int, default=42)
    args = ap.parse_args()
    out = OUT_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    tags = [t for t, _ in MODELS if (OUT_DIR / f"preds_{t}_s{args.seed}_test.npz").exists()]
    names = {t: n for t, n in MODELS}
    print("models found:", tags)
    assert len(tags) >= 2, "need at least 2 models"

    # --- load + alignment checks
    te, va = {}, {}
    for t in tags:
        te[t] = load(t, args.seed, "test")
        va[t] = load(t, args.seed, "val")
    y_te, _, cp_te = te[tags[0]]
    y_va, _, cp_va = va[tags[0]]
    for t in tags[1:]:
        assert np.array_equal(te[t][0], y_te) and np.array_equal(te[t][2], cp_te), f"test order differs: {t}"
        assert np.array_equal(va[t][0], y_va) and np.array_equal(va[t][2], cp_va), f"val order differs: {t}"

    man = pd.read_csv(MANIFEST).set_index("clip_path")
    ep_te = man.loc[cp_te, "episode_key"].values
    ep_va = man.loc[cp_va, "episode_key"].values
    assert not (set(ep_te) & set(ep_va)), "val/test episodes overlap"
    print(f"test clips {len(y_te):,} from {len(set(ep_te))} episodes | "
          f"val clips {len(y_va):,} from {len(set(ep_va))} episodes")

    probs_te = {t: te[t][1] for t in tags}
    probs_va = {t: va[t][1] for t in tags}

    # --- ensemble (weights from VAL only)
    ens = {}
    if len(tags) >= 2:
        vp = [probs_va[t] for t in tags]
        (gw, gf), (nw, nf) = fit_weights(vp, y_va, seed=args.analysis_seed)
        use_w, use_f, how = (nw, nf, "grid+NM") if nf > gf + 1e-9 else (gw, gf, "grid")
        tp = [probs_te[t] for t in tags]
        probs_te["ensemble"] = ens_prob(tp, use_w)
        probs_va["ensemble"] = ens_prob(vp, use_w)
        probs_te["ensemble_equal"] = ens_prob(tp, np.ones(len(tags)) / len(tags))
        ens = {"models": [names[t] for t in tags], "weights_grid": gw.tolist(),
               "val_f1_grid": gf, "weights_nm": nw.tolist(), "val_f1_nm": nf,
               "weights_used": use_w.tolist(), "val_f1_used": use_f, "method": how,
               "test_f1_used": macro_f1(y_te, probs_te["ensemble"].argmax(1)),
               "test_f1_equal": macro_f1(y_te, probs_te["ensemble_equal"].argmax(1))}
        names["ensemble"] = "Ensemble"
        names["ensemble_equal"] = "Ensemble (equal weights)"

    all_tags = list(probs_te)
    # --- metrics
    M = {t: full_metrics(y_te, probs_te[t]) for t in all_tags}
    preds = {t: probs_te[t].argmax(1) for t in all_tags}

    # --- baselines
    maj = np.full_like(y_te, np.bincount(y_te).argmax())
    base = {"majority_class": CLASS_NAMES[int(np.bincount(y_te).argmax())],
            "majority_macro_f1": macro_f1(y_te, maj), "majority_acc": (maj == y_te).mean(),
            "chance_uar": 1 / K, "chance_kappa": 0.0, "chance_auc": 0.5,
            "ap_chance_per_class": (np.bincount(y_te, minlength=K) / len(y_te)).tolist()}

    # --- bootstrap
    main_tags = [t for t in all_tags if t != "ensemble_equal"]
    f1s, accs = bootstrap(y_te, {t: preds[t] for t in main_tags}, ep_te, args.analysis_seed)

    rows = []
    for t in all_tags:
        m = M[t]
        lo, hi = ci(f1s[t]) if t in f1s else (np.nan, np.nan)
        rows.append({"model": names[t], "macro_f1": m["macro_f1"], "f1_ci_lo": lo, "f1_ci_hi": hi,
                     "uar": m["uar"], "acc": m["acc"], "kappa": m["kappa"],
                     "auc_macro": m["auc_macro"], "ap_macro": m["ap_macro"], "ece": m["ece"]})
    main_df = pd.DataFrame(rows)
    main_df.to_csv(out / "metrics_main.csv", index=False)

    pc = []
    for t in all_tags:
        for k, c in enumerate(CLASS_NAMES):
            pc.append({"model": names[t], "class": c, "precision": M[t]["precision"][k],
                       "recall": M[t]["recall"][k], "f1": M[t]["f1"][k],
                       "ap": M[t]["ap_per_class"][k], "support": int(M[t]["support"][k])})
    pd.DataFrame(pc).to_csv(out / "per_class.csv", index=False)

    # --- pairwise
    pairs = list(itertools.combinations(main_tags, 2))
    alpha = 0.05 / max(len(pairs), 1)
    prow = []
    for a, b in pairs:
        diff = f1s[a] - f1s[b]
        lo, hi = ci(diff)
        p_boot = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        bb, cc, stat, p_chi, p_ex = mcnemar(y_te, preds[a], preds[b])
        prow.append({"A": names[a], "B": names[b],
                     "dF1": M[a]["macro_f1"] - M[b]["macro_f1"], "dF1_ci_lo": lo, "dF1_ci_hi": hi,
                     "p_boot": p_boot, "sig_bonf": bool(p_boot < alpha),
                     "mcnemar_b(A right,B wrong)": bb, "mcnemar_c(A wrong,B right)": cc,
                     "mcnemar_chi2": stat, "mcnemar_p_chi2": p_chi, "mcnemar_p_exact": p_ex,
                     "cohens_h_acc": cohens_h(M[a]["acc"], M[b]["acc"]),
                     "agreement": (preds[a] == preds[b]).mean()})
    pd.DataFrame(prow).to_csv(out / "pairs.csv", index=False)

    # --- calibration direction (mean confidence vs accuracy)
    cal = {names[t]: {"mean_conf": float(probs_te[t].max(1).mean()), "acc": float(M[t]["acc"]),
                      "ece": float(M[t]["ece"]),
                      "direction": "over-confident" if probs_te[t].max(1).mean() > M[t]["acc"] else "under-confident"}
           for t in all_tags}

    res = {"seed": args.seed, "n_test": int(len(y_te)), "n_test_episodes": int(len(set(ep_te))),
           "n_val": int(len(y_va)), "baselines": base, "ensemble": ens, "calibration": cal,
           "bonferroni_alpha": alpha, "n_pairs": len(pairs), "B": B,
           "bootstrap": "cluster (episodes), percentile 95%"}
    with open(out / "results_v2.json", "w") as f:
        json.dump(res, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    # --- readable summary
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    lines = ["=" * 78, f"RESULTS (seed {args.seed}) | test {len(y_te):,} clips / "
             f"{len(set(ep_te))} episodes | cluster bootstrap B={B}", "=" * 78,
             main_df.round(4).to_string(index=False), "",
             f"Chance: UAR {1/K:.3f}, kappa 0, AUC 0.5 | majority ({base['majority_class']}) "
             f"macro F1 {base['majority_macro_f1']:.4f}, acc {base['majority_acc']:.4f}",
             f"AP chance (class prevalence): " +
             ", ".join(f"{c} {v:.3f}" for c, v in zip(CLASS_NAMES, base["ap_chance_per_class"])), ""]
    if ens:
        lines += [f"Ensemble models {ens['models']}",
                  f"  weights grid {np.round(ens['weights_grid'], 3).tolist()} val F1 {ens['val_f1_grid']:.4f}",
                  f"  weights NM   {np.round(ens['weights_nm'], 3).tolist()} val F1 {ens['val_f1_nm']:.4f}",
                  f"  used ({ens['method']}): {np.round(ens['weights_used'], 3).tolist()} "
                  f"-> TEST F1 {ens['test_f1_used']:.4f} | equal weights TEST F1 {ens['test_f1_equal']:.4f}", ""]
    lines += ["Per-class F1 (test):",
              pd.DataFrame({names[t]: M[t]["f1"] for t in all_tags}, index=CLASS_NAMES).round(4).to_string(), "",
              "Per-class AP (test):",
              pd.DataFrame({names[t]: M[t]["ap_per_class"] for t in all_tags}, index=CLASS_NAMES).round(4).to_string(), "",
              f"Pairwise (paired cluster bootstrap on macro F1; Bonferroni alpha = {alpha:.4f} over {len(pairs)} pairs;"
              " McNemar tests ACCURACY only):",
              pd.DataFrame(prow).round(4).to_string(index=False), "",
              "Calibration (mean confidence vs accuracy):",
              pd.DataFrame(cal).T.round(4).to_string()]
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
