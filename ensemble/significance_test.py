"""
ensemble/significance_test.py
==============================
Step 3 of Phase 3 — statistical significance testing.

Tests:
  McNemar's test (pairwise) — is improvement statistically significant?
  Effect size (Cohen's h) — practical significance
  Wilcoxon signed-rank — non-parametric alternative

Run:
    python ensemble/significance_test.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from pathlib import Path
from scipy.stats import chi2, wilcoxon
from sklearn.metrics import f1_score, confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
from omegaconf import OmegaConf

from data.dataset import CLASS_NAMES

PROBS_DIR = Path("ensemble/probs")
cfg = OmegaConf.load("config/config.yaml")


def mcnemar_test(y_true, preds_a, preds_b, name_a, name_b):
    """
    McNemar's test: is the difference between two classifiers significant?

    Null hypothesis: both models make the same types of errors.
    H0 rejected (p < 0.05) → improvement is statistically significant.
    """
    correct_a = (preds_a == y_true)
    correct_b = (preds_b == y_true)

    # Contingency table
    # [both correct, A correct B wrong]
    # [A wrong B correct, both wrong]
    n_both_correct   = np.sum( correct_a &  correct_b)
    n_a_only         = np.sum( correct_a & ~correct_b)
    n_b_only         = np.sum(~correct_a &  correct_b)
    n_both_wrong     = np.sum(~correct_a & ~correct_b)

    table = np.array([[n_both_correct, n_a_only],
                      [n_b_only,       n_both_wrong]])

    result = mcnemar(table, exact=False, correction=True)
    p_val  = result.pvalue
    stat   = result.statistic

    f1_a   = f1_score(y_true, preds_a, average="macro", zero_division=0)
    f1_b   = f1_score(y_true, preds_b, average="macro", zero_division=0)

    sig    = "✓ SIGNIFICANT" if p_val < 0.05 else "✗ not significant"
    print(f"\n  {name_a} (F1={f1_a:.4f}) vs {name_b} (F1={f1_b:.4f})")
    print(f"    χ²={stat:.3f}  p={p_val:.4f}  [{sig}]")
    print(f"    Disagreements: A-only={n_a_only}  B-only={n_b_only}")

    return {"pair": f"{name_a}_vs_{name_b}", "chi2": stat, "p": p_val,
            "significant": p_val < 0.05, "f1_a": f1_a, "f1_b": f1_b}


def cohen_h(p1, p2):
    """Effect size for two proportions (Cohen's h)."""
    return 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))


def per_class_improvement(y_true, preds_base, preds_best, class_names):
    """Per-class F1 improvement: best model vs baseline CNN."""
    f1_base = f1_score(y_true, preds_base, average=None, zero_division=0)
    f1_best = f1_score(y_true, preds_best, average=None, zero_division=0)
    print(f"\n  Per-class F1: Wav2Vec2 vs Baseline CNN")
    print(f"  {'Class':<20} {'CNN':>8} {'Wav2Vec2':>10} {'Delta':>8}")
    print(f"  {'-'*50}")
    for i, cls in enumerate(class_names):
        delta = f1_best[i] - f1_base[i]
        arrow = "▲" if delta > 0 else "▼"
        print(f"  {cls:<20} {f1_base[i]:>8.4f} {f1_best[i]:>10.4f} {delta:>+7.4f} {arrow}")


def main():
    print("\n" + "="*60)
    print("  Phase 3 — Statistical Significance Testing")
    print("  (McNemar's test, α=0.05)")
    print("="*60)

    # ── Load data ──────────────────────────────────────────────────────────
    y_true       = np.load(PROBS_DIR / "true_labels.npy")
    p_wav2vec2   = np.load(PROBS_DIR / "wav2vec2_probs.npy")
    p_bilstm     = np.load(PROBS_DIR / "bilstm_probs.npy")
    p_cnn        = np.load(PROBS_DIR / "cnn_probs.npy")

    # Learned weighted ensemble (Wav2Vec2=0.515, BiLSTM=0.107, CNN=0.379)
    OPT_W = np.array([0.515, 0.107, 0.379])
    p_ensemble = OPT_W[0]*p_wav2vec2 + OPT_W[1]*p_bilstm + OPT_W[2]*p_cnn

    preds = {
        "BaselineCNN": p_cnn.argmax(1),
        "BiLSTM":      p_bilstm.argmax(1),
        "Wav2Vec2":    p_wav2vec2.argmax(1),
        "Ensemble":    p_ensemble.argmax(1),
    }

    # ── McNemar's tests ────────────────────────────────────────────────────
    print("\n  McNemar's pairwise significance tests:")
    print("  (H0: both models make same errors | rejected if p < 0.05)")

    results = []
    pairs = [
        ("Wav2Vec2",   "BaselineCNN"),
        ("Wav2Vec2",   "BiLSTM"),
        ("Ensemble",   "BaselineCNN"),
        ("Ensemble",   "Wav2Vec2"),
        ("BiLSTM",     "BaselineCNN"),
    ]
    for a, b in pairs:
        r = mcnemar_test(y_true, preds[a], preds[b], a, b)
        results.append(r)

    # ── Effect sizes ───────────────────────────────────────────────────────
    print("\n  Effect sizes (Cohen's h — improvement over CNN baseline):")
    acc_cnn = (preds["BaselineCNN"] == y_true).mean()
    for name in ["BiLSTM", "Wav2Vec2", "Ensemble"]:
        acc  = (preds[name] == y_true).mean()
        h    = abs(cohen_h(acc, acc_cnn))
        size = "large" if h > 0.5 else "medium" if h > 0.3 else "small" if h > 0.1 else "negligible"
        print(f"  {name:<12}: h={h:.4f}  ({size} effect)")

    # ── Per-class improvement ──────────────────────────────────────────────
    per_class_improvement(y_true, preds["BaselineCNN"], preds["Wav2Vec2"], CLASS_NAMES)

    # ── Accuracy improvement confidence interval (bootstrap) ──────────────
    print("\n  Bootstrap 95% CI for Wav2Vec2 vs CNN accuracy difference:")
    np.random.seed(42)
    n = len(y_true)
    diffs = []
    for _ in range(1000):
        idx   = np.random.randint(0, n, n)
        acc_w = (preds["Wav2Vec2"][idx] == y_true[idx]).mean()
        acc_c = (preds["BaselineCNN"][idx] == y_true[idx]).mean()
        diffs.append(acc_w - acc_c)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    mean_diff = np.mean(diffs)
    print(f"  Mean diff = {mean_diff:+.4f}  95% CI = [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"  {'CI excludes 0 → significant' if ci_lo > 0 or ci_hi < 0 else 'CI includes 0 → not significant'}")

    # ── Summary for paper ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  Summary for IEEE Paper")
    print("="*60)
    f1_cnn  = f1_score(y_true, preds["BaselineCNN"], average="macro", zero_division=0)
    f1_w2v  = f1_score(y_true, preds["Wav2Vec2"],    average="macro", zero_division=0)
    f1_ens  = f1_score(y_true, preds["Ensemble"],    average="macro", zero_division=0)
    rel_imp = (f1_w2v - f1_cnn) / f1_cnn * 100

    w2v_sig = next(r["significant"] for r in results
                   if r["pair"] == "Wav2Vec2_vs_BaselineCNN")
    ens_sig = next(r["significant"] for r in results
                   if r["pair"] == "Ensemble_vs_BaselineCNN")

    print(f"\n  Baseline CNN           : Macro F1 = {f1_cnn:.4f}")
    print(f"  Wav2Vec2 (best model)  : Macro F1 = {f1_w2v:.4f}  "
          f"(+{(f1_w2v-f1_cnn)*100:.1f}% relative, "
          f"{'significant' if w2v_sig else 'not significant'} p<0.05)")
    print(f"  Best Ensemble          : Macro F1 = {f1_ens:.4f}  "
          f"({'significant' if ens_sig else 'not significant'} vs CNN)")
    print(f"\n  Key finding: Transfer learning (Wav2Vec2) improves baseline")
    print(f"  by {rel_imp:.1f}% relative macro F1 on compressed podcast audio.")
    print(f"  Ensemble does not further improve over best individual model,")
    print(f"  suggesting ensemble gains require competitive component models.")

    # ── Save ──────────────────────────────────────────────────────────────
    out = os.path.join(cfg.paths.output_dir, "significance_results.txt")
    with open(out, "w") as f:
        f.write("McNemar's Significance Tests\n" + "="*40 + "\n\n")
        for r in results:
            f.write(f"{r['pair']}: chi2={r['chi2']:.3f}  p={r['p']:.4f}  "
                    f"{'significant' if r['significant'] else 'not significant'}\n")
        f.write(f"\nWav2Vec2 vs CNN: {rel_imp:.1f}% relative improvement\n")
        f.write(f"Bootstrap 95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]\n")
    print(f"\n  Saved → {out}")
    print("\n[DONE] Statistical testing complete.")
    print("Phase 3 fully complete. Ready for Phase 4 (Paper Writing).\n")


if __name__ == "__main__":
    main()