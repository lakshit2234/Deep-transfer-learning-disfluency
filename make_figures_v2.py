"""
make_figures_v2.py
==================
Redraws the manuscript figures from the saved v2 probabilities
(outputs_v2/preds_*_s{SEED}_{val,test}.npz). Run from the project root, next to
analyze_v2.py (its metric / ensemble / bootstrap functions are reused so the
figures and tables cannot disagree).

    python make_figures_v2.py            # seed 42 (primary run)

Outputs -> outputs_v2/figures/
    fig_s1_bootstrap_ci.png      macro F1, episode-cluster bootstrap CI, 3 seeds as dots
    fig_s2_mcnemar_matrix.png    pairwise McNemar chi2 and p
    fig_s4_pr_curves.png         macro PR curves, no-skill line at 1/6
    fig_s5_ensemble_landscape.png  VALIDATION-set weight landscape
    fig_s6_calibration.png       15-bin reliability diagrams, ECE in panel
"""
import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, precision_recall_curve

import analyze_v2 as A

warnings.filterwarnings("ignore")
K = A.K
OUT = A.OUT_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TAGS = ["cnn", "bilstm", "w2v_ft"]
LABEL = {"cnn": "CNN", "bilstm": "BiLSTM\n(frozen W2V)",
         "w2v_ft": "Wav2Vec2\ntransformer FT", "ensemble": "Weighted\nensemble"}
SHORT = {"cnn": "CNN", "bilstm": "BiLSTM", "w2v_ft": "W2V FT", "ensemble": "Ensemble"}
COL = {"cnn": "#4E79A7", "bilstm": "#76B7B2", "w2v_ft": "#E15759", "ensemble": "#F28E2B"}
ORDER = ["cnn", "bilstm", "w2v_ft", "ensemble"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.weight": "bold", "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 12, "axes.labelweight": "bold",
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "legend.fontsize": 10, "legend.title_fontsize": 10,
    "figure.titleweight": "bold",
    "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def load_seed(seed):
    te, va = {}, {}
    for t in TAGS:
        te[t] = A.load(t, seed, "test")
        va[t] = A.load(t, seed, "val")
    y_te, _, cp_te = te[TAGS[0]]
    y_va, _, cp_va = va[TAGS[0]]
    for t in TAGS[1:]:
        assert np.array_equal(te[t][2], cp_te) and np.array_equal(va[t][2], cp_va)
    pt = {t: te[t][1] for t in TAGS}
    pv = {t: va[t][1] for t in TAGS}
    (gw, gf), (nw, nf) = A.fit_weights([pv[t] for t in TAGS], y_va)
    w, f, how = (nw, nf, "grid+NM") if nf > gf + 1e-9 else (gw, gf, "grid")
    pt["ensemble"] = A.ens_prob([pt[t] for t in TAGS], w)
    pv["ensemble"] = A.ens_prob([pv[t] for t in TAGS], w)
    return y_te, cp_te, pt, y_va, pv, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()

    y, cp, P, y_va, PV, w_used = load_seed(args.seed)
    man = pd.read_csv(A.MANIFEST).set_index("clip_path")
    ep = man.loc[cp, "episode_key"].values
    preds = {t: P[t].argmax(1) for t in ORDER}
    n = len(y)
    n_ep = len(set(ep))
    print(f"seed {args.seed}: {n} test clips, {n_ep} episodes; weights {np.round(w_used, 3)}")

    # ------------------------------------------------------------ S1
    f1s, _ = A.bootstrap(y, preds, ep)
    pt_f1 = {t: A.macro_f1(y, preds[t]) for t in ORDER}
    seed_f1 = {t: [] for t in ORDER}
    for s in args.seeds:
        ys, _, Ps, _, _, _ = load_seed(s)
        for t in ORDER:
            seed_f1[t].append(A.macro_f1(ys, Ps[t].argmax(1)))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(ORDER))
    lo = [pt_f1[t] - A.ci(f1s[t])[0] for t in ORDER]
    hi = [A.ci(f1s[t])[1] - pt_f1[t] for t in ORDER]
    ax.bar(x, [pt_f1[t] for t in ORDER], color=[COL[t] for t in ORDER], width=0.55,
           edgecolor="white", zorder=3)
    ax.errorbar(x, [pt_f1[t] for t in ORDER], yerr=[lo, hi], fmt="none", color="#1a1a1a",
                capsize=6, capthick=1.6, elinewidth=1.6, zorder=4)
    for i, t in enumerate(ORDER):
        ax.scatter(np.full(len(seed_f1[t]), i) + np.linspace(-0.12, 0.12, len(seed_f1[t])),
                   seed_f1[t], s=18, color="white", edgecolor="#1a1a1a", zorder=5,
                   label="individual seeds" if i == 0 else None)
        ax.text(i, A.ci(f1s[t])[1] + 0.008, f"{pt_f1[t]:.3f}", ha="center", fontsize=9,
                fontweight="bold")
    ax.axhline(0.1021, color="gray", ls="--", lw=1.1, label="majority-class baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[t] for t in ORDER])
    ax.set_ylabel("Macro F1-score")
    ax.set_ylim(0, 0.70)
    ax.set_title(f"Macro F1-score on the test set (n = {n:,} clips, {n_ep} episodes)")
    ax.legend(loc="upper left")
    fig.text(0.01, -0.03,
             f"Bars: seed {args.seed}. Error bars: 95% episode-level bootstrap CI (B = 2000). "
             "Dots: seeds 42, 43, 44.", fontsize=8, ha="left")
    fig.savefig(OUT / "fig_s1_bootstrap_ci.png")
    plt.close(fig)
    print("ok fig_s1")

    # ------------------------------------------------------------ S2
    m = len(ORDER)
    chi = np.zeros((m, m))
    pm = np.ones((m, m))
    for i, a in enumerate(ORDER):
        for j, b in enumerate(ORDER):
            if i != j:
                _, _, st, p_chi, _ = A.mcnemar(y, preds[a], preds[b])
                chi[i, j], pm[i, j] = st, p_chi
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = [SHORT[t] for t in ORDER]
    c1 = LinearSegmentedColormap.from_list("c", ["#f7fbff", "#2171b5", "#08306b"])
    im = axes[0].imshow(chi, cmap=c1, aspect="auto")
    plt.colorbar(im, ax=axes[0], shrink=0.85)
    for i in range(m):
        for j in range(m):
            axes[0].text(j, i, f"{chi[i, j]:.1f}" if i != j else "-", ha="center", va="center",
                         color="white" if chi[i, j] > 150 else "#111", fontsize=9,
                         fontweight="bold")
    axes[0].set_title("McNemar chi-squared (per-clip correctness)")
    c2 = LinearSegmentedColormap.from_list("p", ["#00441b", "#74c476", "#fff7ec", "#fee8c8", "#d7301f"])
    mk = np.where(np.eye(m, dtype=bool), np.nan, pm)
    im2 = axes[1].imshow(mk, cmap=c2, vmin=0, vmax=0.1, aspect="auto")
    plt.colorbar(im2, ax=axes[1], shrink=0.85)
    for i in range(m):
        for j in range(m):
            if i == j:
                axes[1].text(j, i, "-", ha="center", va="center", color="#888")
                continue
            pv = pm[i, j]
            sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else "n.s."
            axes[1].text(j, i, f"{pv:.3f}\n{sig}", ha="center", va="center", fontsize=8,
                         fontweight="bold", color="white" if pv < 0.01 else "#111")
    axes[1].set_title("McNemar p-value (uncorrected)")
    for ax in axes:
        ax.set_xticks(range(m)); ax.set_xticklabels(names)
        ax.set_yticks(range(m)); ax.set_yticklabels(names)
        ax.grid(False)
    fig.suptitle(f"Pairwise McNemar tests, seed {args.seed}. "
                 "Tests accuracy, not macro F1. Bonferroni threshold p < 0.0083.", fontsize=10)
    fig.savefig(OUT / "fig_s2_mcnemar_matrix.png")
    plt.close(fig)
    print("ok fig_s2")

    # ------------------------------------------------------------ S4
    onehot = np.eye(K)[y]
    grid = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for t in ORDER:
        precs, aps = [], []
        for c in range(K):
            p_, r_, _ = precision_recall_curve(onehot[:, c], P[t][:, c])
            precs.append(np.interp(grid, r_[::-1], p_[::-1]))
            aps.append(average_precision_score(onehot[:, c], P[t][:, c]))
        ax.plot(grid, np.mean(precs, 0), color=COL[t], lw=2.2,
                label=f"{LABEL[t].replace(chr(10), ' ')} (AP = {np.mean(aps):.3f})")
    ax.axhline(1 / K, color="gray", ls="--", lw=1.2, label="no skill (macro AP = 1/6)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Macro-averaged one-vs-rest precision-recall curves (seed {args.seed})")
    ax.legend(loc="upper right")
    fig.savefig(OUT / "fig_s4_pr_curves.png")
    plt.close(fig)
    print("ok fig_s4")

    # ------------------------------------------------------------ S5 (validation set)
    step = 0.05  # same grid as Algorithm 1 in the paper
    n1 = int(round(1 / step))
    a_vals = np.linspace(0, 1, n1 + 1)
    G = np.full((n1 + 1, n1 + 1), np.nan)  # rows: CNN weight, cols: W2V weight
    pcnn, pw2v, pbil = PV["cnn"], PV["w2v_ft"], PV["bilstm"]
    for i, a1 in enumerate(a_vals):
        for j, a2 in enumerate(a_vals):
            a3 = 1 - a1 - a2
            if a3 < -1e-9:
                continue
            G[i, j] = A.macro_f1(y_va, (a1 * pcnn + a2 * pw2v + max(a3, 0) * pbil).argmax(1))
    bi, bj = np.unravel_index(np.nanargmax(G), G.shape)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cm = LinearSegmentedColormap.from_list("f", ["#fff5eb", "#fd8d3c", "#d94801", "#7f2704"])
    im = axes[0].imshow(np.ma.masked_invalid(G), cmap=cm, origin="lower", extent=[0, 1, 0, 1],
                        aspect="auto", vmin=np.nanpercentile(G, 5), vmax=np.nanmax(G))
    plt.colorbar(im, ax=axes[0], label="Macro F1 (val.)", pad=0.03)
    axes[0].plot(a_vals[bj], a_vals[bi], "w*", ms=16, mec="k", zorder=5,
                 label=f"grid optimum ({a_vals[bi]:.2f}, {a_vals[bj]:.2f}, "
                       f"{1 - a_vals[bi] - a_vals[bj]:.2f})\nF1 = {G[bi, bj]:.3f}")
    axes[0].plot(w_used[2], w_used[0], "kx", ms=10, mew=2,
                 label=f"weights used ({w_used[0]:.2f}, {w_used[2]:.2f}, {w_used[1]:.2f})")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_xlabel("weight of Wav2Vec2 FT"); axes[0].set_ylabel("weight of CNN")
    axes[0].set_title("Ensemble weight landscape, validation set\n(BiLSTM weight = 1 - the other two)")
    axes[0].grid(False)
    # slice: CNN weight varies, W2V:BiLSTM ratio fixed at optimum
    r = a_vals[bj] / max(a_vals[bj] + (1 - a_vals[bi] - a_vals[bj]), 1e-9)
    sl = []
    for a1 in a_vals:
        rem = 1 - a1
        sl.append(A.macro_f1(y_va, (a1 * pcnn + rem * r * pw2v + rem * (1 - r) * pbil).argmax(1)))
    axes[1].plot(a_vals, sl, color="#d94801", lw=2.4)
    axes[1].axvline(a_vals[bi], color="#333", ls="--", lw=1.2, label=f"grid optimum CNN weight = {a_vals[bi]:.2f}")
    axes[1].set_xlabel("weight of CNN")
    axes[1].set_ylabel("Validation macro F1")
    axes[1].set_title(f"Slice: Wav2Vec2 : BiLSTM weight ratio fixed at {r:.2f} : {1 - r:.2f}")
    axes[1].legend()
    fig.savefig(OUT / "fig_s5_ensemble_landscape.png")
    plt.close(fig)
    print("ok fig_s5")

    # ------------------------------------------------------------ S6
    bins = 15
    edges = np.linspace(0, 1, bins + 1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    for ax, t in zip(axes.flat, ORDER):
        conf, pr = P[t].max(1), P[t].argmax(1)
        acc = (pr == y).astype(float)
        cx, ay, cnt = [], [], []
        for lo_, hi_ in zip(edges[:-1], edges[1:]):
            mk_ = (conf > lo_) & (conf <= hi_)
            if mk_.any():
                cx.append(conf[mk_].mean()); ay.append(acc[mk_].mean()); cnt.append(mk_.sum())
        ax.bar(cx, ay, width=1 / bins * 0.9, color=COL[t], alpha=0.75, edgecolor="white",
               label="observed accuracy per bin")
        ax.plot([0, 1], [0, 1], "k--", lw=1.3, label="perfect calibration")
        e_ = A.ece(y, P[t], bins)
        ax.set_title(f"{LABEL[t].replace(chr(10), ' ')}   ECE = {e_:.3f}\n"
                     f"mean confidence {conf.mean():.2f}, accuracy {acc.mean():.2f}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence (max softmax probability)")
        ax.set_ylabel("Fraction correct")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_aspect("equal")
    fig.suptitle(f"Reliability diagrams, test set, seed {args.seed} "
                 f"({bins} equal-width confidence bins)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_s6_calibration.png")
    plt.close(fig)
    print("ok fig_s6")
    print(f"\nall figures -> {OUT}")


if __name__ == "__main__":
    main()
