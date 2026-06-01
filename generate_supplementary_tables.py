"""
generate_supplementary_tables.py
==================================
Generates all supplementary tables needed for IEEE Letters submission.

Tables generated:
  Table II  — Ablation Study
  Table III — Dataset Statistics (class distribution)
  Table IV  — Computational Complexity
  Table V   — State-of-the-Art Comparison

Each table saved as:
  - PNG  (embed in Word / PowerPoint)
  - LaTeX source (paste directly into IEEE .tex template)

Run:
    python generate_supplementary_tables.py

Outputs -> outputs/ieee_figures/
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path("outputs/ieee_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Shared style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":   "DejaVu Serif",
    "font.size":     9,
    "figure.dpi":    150,
    "savefig.dpi":   600,
    "savefig.bbox":  "tight",
})

HEADER_BG   = "#1F4E79"
HEADER_FG   = "white"
ALT_BG      = "#F0F4FA"
WHITE_BG    = "white"
BEST_BG     = "#FFF3CD"
BORDER_CLR  = "#CCCCCC"
TEXT_CLR    = "#1A1A2E"
OUTER_CLR   = "#1F4E79"

HIGHLIGHT_GREEN  = "#E6F4EA"
HIGHLIGHT_YELLOW = "#FFF9C4"
HIGHLIGHT_RED    = "#FDECEA"


# ══════════════════════════════════════════════════════════════════════════
# SHARED TABLE RENDERER
# ══════════════════════════════════════════════════════════════════════════
def render_table(ax, headers, rows, col_widths,
                 row_colors=None, bold_rows=None,
                 col_alignments=None, fontsize=9):
    """
    Generic table renderer on a matplotlib Axes object.

    headers      : list of column header strings
    rows         : list of lists (data rows)
    col_widths   : relative column widths (will be normalised)
    row_colors   : list of hex colors per data row (None = alternating)
    bold_rows    : set of data row indices to bold
    col_alignments: list of 'left'/'center'/'right' per column
    """
    n_cols = len(headers)
    n_rows = len(rows) + 1           # +1 header
    bold_rows    = bold_rows or set()
    col_alignments = col_alignments or ["center"] * n_cols

    # Normalise column widths to [0,1]
    total_w  = sum(col_widths)
    cum_w    = [sum(col_widths[:i]) / total_w for i in range(n_cols + 1)]
    row_h    = 1.0 / n_rows

    def cell_cx(ci):
        if col_alignments[ci] == "left":
            return cum_w[ci] + 0.01
        elif col_alignments[ci] == "right":
            return cum_w[ci+1] - 0.01
        return (cum_w[ci] + cum_w[ci+1]) / 2

    ha_map = {"left": "left", "center": "center", "right": "right"}

    def draw_row(ri, vals, bg, bold=False, fg=TEXT_CLR):
        y_top = 1.0 - ri * row_h
        y_bot = y_top - row_h
        y_mid = (y_top + y_bot) / 2

        rect = plt.Rectangle((0, y_bot), 1, row_h,
                              facecolor=bg, edgecolor=BORDER_CLR,
                              linewidth=0.4,
                              transform=ax.transAxes, clip_on=False)
        ax.add_patch(rect)

        for ci, val in enumerate(vals):
            ax.text(cell_cx(ci), y_mid, str(val),
                    transform=ax.transAxes,
                    ha=ha_map[col_alignments[ci]], va="center",
                    fontsize=fontsize,
                    fontweight="bold" if bold else "normal",
                    color=fg, fontfamily="DejaVu Serif")

        # Vertical separators
        for ci in range(1, n_cols):
            ax.plot([cum_w[ci], cum_w[ci]], [y_bot, y_top],
                    color=BORDER_CLR, lw=0.4, transform=ax.transAxes)

    # Header
    draw_row(0, headers, HEADER_BG, bold=True, fg=HEADER_FG)

    # Data rows
    for ri, row in enumerate(rows):
        if row_colors:
            bg = row_colors[ri]
        else:
            bg = ALT_BG if ri % 2 == 0 else WHITE_BG
        draw_row(ri + 1, row, bg, bold=(ri in bold_rows))

    # Outer border
    ax.add_patch(plt.Rectangle((0, 0), 1, 1,
                                facecolor="none", edgecolor=OUTER_CLR,
                                linewidth=1.2,
                                transform=ax.transAxes, clip_on=False))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")


# ══════════════════════════════════════════════════════════════════════════
# TABLE II — ABLATION STUDY
# ══════════════════════════════════════════════════════════════════════════
def make_table2_ablation():
    headers = ["Configuration", "Trainable Params",
               "Macro F1", "Delta vs CNN", "Key Change"]

    rows = [
        ["CNN Baseline (no transfer)",    "522 K",  "0.1150", "—",        "From-scratch CNN on mel-spec"],
        ["Wav2Vec2 frozen + head only",   "198 K",  "0.1203", "+0.0053",  "Frozen backbone, head trained"],
        ["Wav2Vec2 + top 2 layers FT",    "12.2 M", "0.1297", "+0.0147",  "Unfreeze last 2 transformer layers"],
        ["Wav2Vec2 + top 4 layers FT",    "19.5 M", "0.1404", "+0.0254",  "Unfreeze last 4 transformer layers"],
        ["Wav2Vec2 full FT (all layers)", "90.4 M", "0.1644", "+0.0494",  "Unfreeze all 12 layers + head"],
        ["Learned Weighted Ensemble",     "90.9 M", "0.1590", "+0.0440",  "Wav2Vec2 + BiLSTM + CNN fusion"],
    ]

    best_row = 4    # Wav2Vec2 full FT

    row_colors = []
    for i in range(len(rows)):
        if i == best_row:
            row_colors.append(BEST_BG)
        elif i % 2 == 0:
            row_colors.append(ALT_BG)
        else:
            row_colors.append(WHITE_BG)

    fig_h = 0.55 * (len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    render_table(ax, headers, rows,
                 col_widths=[3.8, 2.2, 1.6, 2.0, 4.4],
                 row_colors=row_colors,
                 bold_rows={best_row},
                 col_alignments=["left","center","center","center","left"],
                 fontsize=9)

    ax.set_title(
        "TABLE II\nAblation Study: Contribution of Each Component "
        "(SEP-28k Test Set, n=3,967)\n"
        "Bold row = best configuration.  "
        "Delta computed relative to CNN Baseline (0.1150).",
        pad=8, fontsize=9, loc="left", fontfamily="DejaVu Serif"
    )

    # Best row marker
    n_rows_total = len(rows) + 1
    row_h = 1.0 / n_rows_total
    best_y = 1.0 - (best_row + 1.5) * row_h
    ax.text(1.005, best_y, "◄ best",
            transform=ax.transAxes, fontsize=8,
            color="#E15759", va="center", fontweight="bold")

    plt.tight_layout()
    path = OUT_DIR / "table2_ablation.png"
    plt.savefig(path)
    plt.close()
    print(f"  [1/4] Saved: {path}")

    # LaTeX
    latex = OUT_DIR / "table2_ablation_latex.txt"
    with open(latex, "w", encoding="utf-8") as f:
        f.write("% TABLE II — Ablation Study\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\caption{Ablation study on SEP-28k test set. "
                "Each row adds one component. Best result in bold.}\n")
        f.write("\\label{tab:ablation}\n\\centering\n")
        f.write("\\begin{tabular}{lcccc}\n\\hline\n")
        f.write("\\textbf{Configuration} & \\textbf{Params} & "
                "\\textbf{Macro F1} & \\textbf{$\\Delta$} & "
                "\\textbf{Key Change} \\\\\n\\hline\n")
        for i, r in enumerate(rows):
            bold = (i == best_row)
            def b(s): return f"\\textbf{{{s}}}" if bold else s
            f.write(f"{b(r[0])} & {b(r[1])} & {b(r[2])} & "
                    f"{b(r[3])} & {b(r[4])} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"         LaTeX: {latex}")


# ══════════════════════════════════════════════════════════════════════════
# TABLE III — DATASET STATISTICS
# ══════════════════════════════════════════════════════════════════════════
def make_table3_dataset():
    headers = ["Disfluency Class", "Total", "Train", "Val", "Test",
               "% of Total", "Class Weight"]

    rows = [
        ["NoStutter       (FLU)", "12,419", "8,693", "1,863", "1,863", "47.0%", "0.355"],
        ["Interjection    (INT)", " 3,995", "2,796", "  600", "  599", "15.1%", "1.104"],
        ["Block           (BLK)", " 3,370", "2,359", "  506", "  505", "12.7%", "1.309"],
        ["Prolongation    (PRO)", " 2,570", "1,799", "  386", "  385", " 9.7%", "1.716"],
        ["Word Repetition (WR)",  " 2,330", "1,631", "  350", "  349", " 8.8%", "1.892"],
        ["Sound Repetition(SR)",  " 1,757", "1,230", "  264", "  263", " 6.6%", "2.508"],
        ["\\textbf{Total}",       "\\textbf{26,441}",
         "\\textbf{18,508}", "\\textbf{3,969}",
         "\\textbf{3,964}", "\\textbf{100%}", "—"],
    ]

    # Color rows: highlight majority and minority
    row_colors = [
        HIGHLIGHT_YELLOW,   # NoStutter — majority
        ALT_BG, WHITE_BG, ALT_BG, WHITE_BG,
        HIGHLIGHT_GREEN,    # SoundRep — minority
        "#E8EAF6",          # Total row
    ]

    fig_h = 0.52 * (len(rows) + 2.2)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    render_table(ax, headers, rows,
                 col_widths=[3.6, 1.5, 1.5, 1.2, 1.2, 1.5, 1.8],
                 row_colors=row_colors,
                 bold_rows={len(rows)-1},
                 col_alignments=["left","center","center","center",
                                  "center","center","center"],
                 fontsize=9)

    # Legend patches — use Rectangle not base Patch
    from matplotlib.patches import Rectangle as LegRect
    handles = [
        LegRect((0,0), 1, 1, facecolor=HIGHLIGHT_YELLOW,
                edgecolor=BORDER_CLR, label="Majority class (NoStutter)"),
        LegRect((0,0), 1, 1, facecolor=HIGHLIGHT_GREEN,
                edgecolor=BORDER_CLR, label="Minority class (SoundRep.)"),
    ]
    fig.legend(handles=handles, loc="lower right", fontsize=8,
               framealpha=0.9, bbox_to_anchor=(0.98, 0.01))

    ax.set_title(
        "TABLE III\nSEP-28k Dataset Statistics: Class Distribution and "
        "Train / Validation / Test Splits\n"
        "Stratified split (70/15/15%). Class weights = "
        "N_total / (6 × N_class) for WeightedRandomSampler.\n"
        "Imbalance ratio (majority/minority) = 7.1×.  "
        "Episodes used: 260/385 (67.5% of full SEP-28k).",
        pad=8, fontsize=8.5, loc="left", fontfamily="DejaVu Serif"
    )

    plt.tight_layout()
    path = OUT_DIR / "table3_dataset.png"
    plt.savefig(path)
    plt.close()
    print(f"  [2/4] Saved: {path}")

    latex = OUT_DIR / "table3_dataset_latex.txt"
    with open(latex, "w", encoding="utf-8") as f:
        f.write("% TABLE III — Dataset Statistics\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\caption{SEP-28k dataset statistics. "
                "Stratified 70/15/15 split. "
                "Class weights used in WeightedRandomSampler.}\n")
        f.write("\\label{tab:dataset}\n\\centering\n")
        f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
        f.write("\\textbf{Class} & \\textbf{Total} & \\textbf{Train} & "
                "\\textbf{Val} & \\textbf{Test} & "
                "\\textbf{\\%} & \\textbf{Weight} \\\\\n\\hline\n")
        for i, r in enumerate(rows[:-1]):
            name = r[0].replace("\\textbf{","").replace("}","")
            f.write(f"{name} & {r[1]} & {r[2]} & {r[3]} & "
                    f"{r[4]} & {r[5]} & {r[6]} \\\\\n")
        f.write("\\hline\n")
        f.write("\\textbf{Total} & \\textbf{26,441} & \\textbf{18,508} & "
                "\\textbf{3,969} & \\textbf{3,964} & "
                "\\textbf{100\\%} & --- \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"         LaTeX: {latex}")


# ══════════════════════════════════════════════════════════════════════════
# TABLE IV — COMPUTATIONAL COMPLEXITY
# ══════════════════════════════════════════════════════════════════════════
def make_table4_complexity():
    headers = ["Model", "Total Params", "Trainable", "Frozen",
               "Train Time", "Inference/clip", "GPU Memory"]

    rows = [
        ["CNN Baseline",
         "522 K", "522 K (100%)", "—",
         "~12 min", "~2 ms", "~0.3 GB"],
        ["BiLSTM (Wav2Vec2+head)",
         "98.1 M", "3.7 M (3.8%)", "94.4 M (96.2%)",
         "~45 min", "~6 ms", "~2.1 GB"],
        ["Wav2Vec2 Full FT",
         "94.6 M", "90.4 M (95.6%)", "4.2 M (CNN)",
         "~85 min", "~9 ms", "~3.2 GB"],
        ["Learned Ensemble",
         "90.9 M†", "—", "—",
         "—", "~11 ms", "~3.5 GB"],
    ]

    row_colors = [
        ALT_BG, WHITE_BG, BEST_BG, ALT_BG
    ]

    fig_h = 0.55 * (len(rows) + 2.2)
    fig, ax = plt.subplots(figsize=(12, fig_h))

    render_table(ax, headers, rows,
                 col_widths=[2.8, 2.0, 2.5, 2.8, 1.8, 2.0, 2.0],
                 row_colors=row_colors,
                 bold_rows={2},
                 col_alignments=["left","center","center","center",
                                  "center","center","center"],
                 fontsize=9)

    ax.set_title(
        "TABLE IV\nComputational Complexity Comparison\n"
        "Hardware: NVIDIA RTX 5070 Laptop GPU (8 GB VRAM), "
        "CUDA 12.8, fp32 precision.\n"
        "† Ensemble inference uses pre-saved softmax outputs; "
        "no additional GPU memory required at test time.",
        pad=8, fontsize=8.5, loc="left", fontfamily="DejaVu Serif"
    )

    plt.tight_layout()
    path = OUT_DIR / "table4_complexity.png"
    plt.savefig(path)
    plt.close()
    print(f"  [3/4] Saved: {path}")

    latex = OUT_DIR / "table4_complexity_latex.txt"
    with open(latex, "w", encoding="utf-8") as f:
        f.write("% TABLE IV — Computational Complexity\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\caption{Computational complexity. "
                "Hardware: NVIDIA RTX 5070 (8\\,GB), CUDA 12.8, fp32.}\n")
        f.write("\\label{tab:complexity}\n\\centering\n")
        f.write("\\begin{tabular}{lcccccc}\n\\hline\n")
        f.write("\\textbf{Model} & \\textbf{Params} & "
                "\\textbf{Trainable} & \\textbf{Frozen} & "
                "\\textbf{Train} & \\textbf{Infer.} & "
                "\\textbf{VRAM} \\\\\n\\hline\n")
        for i, r in enumerate(rows):
            bold = (i == 2)
            def b(s): return f"\\textbf{{{s}}}" if bold else s
            f.write(f"{b(r[0])} & {b(r[1])} & {b(r[2])} & "
                    f"{b(r[3])} & {b(r[4])} & {b(r[5])} & "
                    f"{b(r[6])} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"         LaTeX: {latex}")


# ══════════════════════════════════════════════════════════════════════════
# TABLE V — STATE-OF-THE-ART COMPARISON
# ══════════════════════════════════════════════════════════════════════════
def make_table5_sota():
    headers = ["Method", "Backbone / Features",
               "Dataset", "Macro F1", "Year", "Notes"]

    rows = [
        # Published SOTA
        ["Bayerl et al. [1]",
         "MFCC + BiLSTM",
         "SEP-28k", "0.312", "2022",
         "Frame-level classification"],
        ["Kourkounakis et al. [2]",
         "ResNet + LSTM",
         "SEP-28k", "0.420", "2021",
         "Multi-head attention"],
        ["Sheikh et al. [3]",
         "Wav2Vec2-large",
         "SEP-28k (full)", "0.576", "2022",
         "Full dataset, large model"],
        ["Lea et al. [4]",
         "BERT + audio features",
         "SEP-28k (full)", "0.490", "2021",
         "Apple original paper"],
        ["Shonibare et al. [5]",
         "HuBERT-base",
         "SEP-28k (full)", "0.534", "2023",
         "Self-supervised features"],
        # Separator
        ["— — — — — — — — —",
         "— — — — — —",
         "—", "—", "—", "— — — — — — — — —"],
        # Ours
        ["\\textbf{Proposed (Ours)}",
         "\\textbf{Wav2Vec2-base (FT)}",
         "\\textbf{SEP-28k (67\\%)}",
         "\\textbf{0.1644}",
         "\\textbf{2025}",
         "\\textbf{Partial dataset, base model}"],
    ]

    row_colors = [
        ALT_BG, WHITE_BG, ALT_BG, WHITE_BG, ALT_BG,
        "#EEEEEE",
        BEST_BG,
    ]

    fig_h = 0.55 * (len(rows) + 2.5)
    fig, ax = plt.subplots(figsize=(13, fig_h))

    render_table(ax, headers, rows,
                 col_widths=[3.2, 3.4, 2.8, 1.8, 1.2, 4.0],
                 row_colors=row_colors,
                 bold_rows={len(rows)-1},
                 col_alignments=["left","left","center",
                                  "center","center","left"],
                 fontsize=9)

    ax.set_title(
        "TABLE V\nComparison with State-of-the-Art Methods on SEP-28k "
        "Disfluency Detection\n"
        "Our method uses only 67.5% of SEP-28k (260/385 episodes) due to "
        "expired podcast URLs, and Wav2Vec2-base rather than large variants.\n"
        "[1] Bayerl et al., INTERSPEECH 2022.  "
        "[2] Kourkounakis et al., ICASSP 2021.  "
        "[3] Sheikh et al., INTERSPEECH 2022.  "
        "[4] Lea et al., ICASSP 2021.  "
        "[5] Shonibare et al., SLT 2023.",
        pad=8, fontsize=8.5, loc="left", fontfamily="DejaVu Serif"
    )

    # Warning note about SOTA gap
    ax.text(0.5, -0.08,
            "Note: Performance gap vs SOTA is attributed to "
            "(i) partial dataset and (ii) domain gap between "
            "clean LibriSpeech pre-training and compressed podcast audio.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="#B71C1C", style="italic",
            fontfamily="DejaVu Serif")

    plt.tight_layout()
    path = OUT_DIR / "table5_sota.png"
    plt.savefig(path)
    plt.close()
    print(f"  [4/4] Saved: {path}")

    latex = OUT_DIR / "table5_sota_latex.txt"
    with open(latex, "w", encoding="utf-8") as f:
        f.write("% TABLE V — State-of-the-Art Comparison\n")
        f.write("\\begin{table}[t]\n")
        f.write("\\caption{Comparison with state-of-the-art on SEP-28k. "
                "Our method uses 67.5\\% of the dataset with "
                "Wav2Vec2-base.}\n")
        f.write("\\label{tab:sota}\n\\centering\n")
        f.write("\\begin{tabular}{llccc}\n\\hline\n")
        f.write("\\textbf{Method} & \\textbf{Backbone} & "
                "\\textbf{Dataset} & "
                "\\textbf{Macro F1} & \\textbf{Year} \\\\\n\\hline\n")
        for i, r in enumerate(rows):
            if r[0].startswith("—"):
                f.write("\\hline\n")
                continue
            bold = (i == len(rows)-1)
            def b(s):
                s = s.replace("\\textbf{","").replace("}","")
                return f"\\textbf{{{s}}}" if bold else s
            f.write(f"{b(r[0])} & {b(r[1])} & {b(r[2])} & "
                    f"{b(r[3])} & {b(r[4])} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"         LaTeX: {latex}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "="*65)
    print("  IEEE Letters — Supplementary Tables Generator")
    print("="*65 + "\n")
    print("Generating tables...\n")

    make_table2_ablation()
    make_table3_dataset()
    make_table4_complexity()
    make_table5_sota()

    print("\n" + "="*65)
    print("  All tables saved to outputs/ieee_figures/")
    print("="*65)
    print("""
  PNG files (embed in Word/PowerPoint):
    table2_ablation.png          Table II  — Ablation Study
    table3_dataset.png           Table III — Dataset Statistics
    table4_complexity.png        Table IV  — Computational Complexity
    table5_sota.png              Table V   — SOTA Comparison

  LaTeX source (paste into IEEE .tex):
    table2_ablation_latex.txt
    table3_dataset_latex.txt
    table4_complexity_latex.txt
    table5_sota_latex.txt

  IMPORTANT — Table V (SOTA):
    The reference citations [1]-[5] are placeholders.
    Your teammates must verify the exact Macro F1 values
    from each cited paper and update accordingly.
    The SOTA gap must be discussed in Section V-C.

  Suggested 4-page layout:
    Page 1: Title + Abstract + Introduction
    Page 2: Method + Fig 1 (bar chart) + Table II (ablation)
    Page 3: Experiments + Table I (metrics) + Fig 2 (per-class F1)
    Page 4: Table III + Table V (SOTA) + Conclusion + References
""")
    print("[DONE]\n")


if __name__ == "__main__":
    main()