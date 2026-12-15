#!/usr/bin/env python3
"""Build ch6_tables.tex from data/ch6_results.json (every number is read from the harvested JSON;
Table 1 constants are the verified records quoted in the comments). Re-run after refreshing the JSON:
    python make_ch6_tables.py
"""
import json, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
J = json.load(open(HERE / "data" / "ch6_results.json"))
SEEDS = ["42", "3407", "2026"]
MATCH = ["3407", "2026"]          # seeds available for same-A100 ACDC baselines (seed 42 baselines were RTX 4090)

def ms(vals, scale=1.0, nd=2, sd=True):
    v = [x * scale for x in vals]
    if not v: return "--"
    if len(v) == 1 or not sd: return f"{st.mean(v):.{nd}f}"
    return f"{st.mean(v):.{nd}f} $\\pm$ {st.stdev(v):.{nd}f}"

def pick(tab, cond, seeds, key):
    d = tab.get(cond, {})
    return [d[s][key] for s in seeds if s in d]

# ---------------- Table 1 (static, verified records) ----------------
T1 = r"""\begin{table}[t]
\centering
\caption{FractalDB-60 and FractalDB-1k pre-training configurations. Both encoders are the VMamba encoder of BiUMamba (E2\_modify\_2) trained from scratch with a classification head; all optimisation settings are identical except those listed as different. N/R: not recorded (the original FractalDB-60 training history and log were not retained).}
\label{tab:fractaldb_pretrain_config}
\small
\begin{tabular}{@{}lll@{}}
\toprule
 & FractalDB-60 & FractalDB-1k \\
\midrule
Pre-training images & 60 classes $\times$ 1,000 = 60,000 & 1,000 classes $\times$ 300 = 300,000 (\texttt{B\_sub300})\textsuperscript{a} \\
Hardware & RunPod RTX 4090 & Hakusan NVIDIA A100-PCIE-40GB \\
Epochs & 90 & 90 \\
Batch size & 64 & 64 \\
Optimizer & AdamW, lr $1\times10^{-3}$, wd $1\times10^{-2}$ & AdamW, lr $1\times10^{-3}$, wd $1\times10^{-2}$ \\
LR schedule & cosine, $T_{\max}{=}90$, $\eta_{\min}{=}10^{-5}$ & cosine, $T_{\max}{=}90$, $\eta_{\min}{=}10^{-5}$ \\
Input & \multicolumn{2}{c}{random resized crop 224 (scale 0.7--1.0), horizontal flip, grayscale $\rightarrow$ 3 channels, no normalisation} \\
Loss / precision & \multicolumn{2}{c}{cross-entropy, fp32, no gradient clipping, no warm-up} \\
Seed & 42 & 42 \\
Optimizer steps & 84,420 & 421,920\textsuperscript{b} \\
Training segments & 1 & 2 (epochs 1--84, 85--90)\textsuperscript{c} \\
Training time & N/R & $\approx$75.9\,h (273{,}051\,s) \\
Final training loss & N/R & 0.0529 \\
Final training top-1 acc. & 99.98\% & 98.92\% \\
Validation split & none & none \\
\bottomrule
\end{tabular}
\\[2pt]
\parbox{0.97\linewidth}{\footnotesize
\textsuperscript{a}\,300 images per class drawn with a fixed selection seed (42) from the official 1,000 images per class; images converted to 256\,px grayscale.
\textsuperscript{b}\,$90\times\lceil 300{,}000/64\rceil$ (computed); the FractalDB-60 value is read from the final optimizer state.
\textsuperscript{c}\,The first job stopped itself after epoch 84 at its 71\,h time budget (Slurm limit 72\,h) and the run was resumed from the saved state in a second job (70.8\,h + 5.1\,h elapsed).}
\end{table}
"""

# ---------------- Table 2: ACDC ----------------
ROWS = [("Scratch", "scratch", MATCH), ("ImageNet", "imagenet", MATCH), ("FractalDB-60", "fractaldb60", MATCH),
        ("FractalDB-1k", "fractaldb1k", MATCH)]

def acdc_block(frac):
    tab = J["acdc"].get(frac, {})
    lines = []
    cells = []
    for label, cond, seeds in ROWS:
        row = [label, "3407, 2026"]
        have = [s for s in seeds if s in tab.get(cond, {})]
        if len(have) < len(seeds):
            row += ["--"] * 5
        else:
            g = lambda k, sc=1.0: ms(pick(tab, cond, seeds, k), sc)
            row += [g("val_dice", 100), g("val_hd95_mm"), g("test_dice", 100), g("test_hd95_mm"), g("test_nsd_1mm", 100)]
        cells.append(row)
    # bold best Val/Test Dice among matched rows
    for col in (2, 4):
        vals = []
        for i, r in enumerate(cells):
            try: vals.append((float(r[col].split()[0]), i))
            except ValueError: pass
        if len(vals) >= 2:
            b = max(vals)[1]; cells[b][col] = r"\textbf{" + cells[b][col] + "}"
    all3 = ["FractalDB-1k (all seeds)", "42, 3407, 2026"]
    if all(s in tab.get("fractaldb1k", {}) for s in SEEDS):
        g = lambda k, sc=1.0: ms(pick(tab, "fractaldb1k", SEEDS, k), sc)
        all3 += [g("val_dice", 100), g("val_hd95_mm"), g("test_dice", 100), g("test_hd95_mm"), g("test_nsd_1mm", 100)]
    else:
        all3 += ["[Running]"] * 5
    return cells, all3

def t2():
    body = []
    for i, (frac, name) in enumerate([("100", "ACDC 100\\% labels"), ("50", "ACDC 50\\% labels"), ("25", "ACDC 25\\% labels")]):
        cells, all3 = acdc_block(frac)
        if i: body.append(r"\midrule")
        body.append(r"\multicolumn{7}{@{}l}{\textit{" + name + (r"\textsuperscript{a}" if frac == "25" else "") + "}} \\\\")
        for r in cells: body.append(" & ".join(r) + " \\\\")
        body.append(r"\cmidrule(l){1-7}")
        body.append(" & ".join(all3) + " \\\\")
    return "\n".join(body)

T2 = r"""\begin{table}[t]
\centering
\caption{ACDC transfer results at different label fractions (Hakusan A100 only; BiUMamba E2\_modify\_2, 300 epochs, checkpoint chosen on validation Dice). Val: 10 validation patients. Test: 20 held-out test patients, evaluated once at the validation-selected checkpoint; HD95 in mm, NSD at 1\,mm tolerance. Values are mean $\pm$ sample SD over seeds. The same-A100 Scratch, ImageNet and FractalDB-60 controls exist for seeds 3407 and 2026 only ($n{=}2$), so the first four rows of each block use exactly these two seeds; the last row adds seed 42 for FractalDB-1k ($n{=}3$). Bold: best mean Dice among the four matched rows. With $n{=}2$ the SD is only indicative and no significance test was run.}
\label{tab:acdc_transfer_fractions}
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llccccc@{}}
\toprule
Initialization & Seeds & Val Dice (\%) & Val HD95 (mm) & Test Dice (\%) & Test HD95 (mm) & Test NSD (\%) \\
\midrule
""" + t2() + r"""
\bottomrule
\end{tabular}}
\\[2pt]
\parbox{0.97\linewidth}{\footnotesize
\textsuperscript{a}\,-- : no same-A100 control available. The earlier ACDC-25\% Scratch, ImageNet and FractalDB-60 runs (seeds 3407, 2026) were trained on an RTX 4090 and are deliberately not mixed into this A100 comparison.}
\end{table}
"""

# ---------------- Table 3: BUSI ----------------
def busi_row(seed):
    t = J["busi"]["val"]
    cells = []
    for cond in ("imagenet", "fractaldb1k"):
        r = t.get(cond, {}).get(seed)
        if r: cells += [f"{r['val_dice']*100:.2f}", f"{r['val_hd95_px']:.2f}", f"{r['benign_dice']*100:.2f}", f"{r['malignant_dice']*100:.2f}"]
        else: cells += [r"\multicolumn{4}{c}{[Running]}"]
    a, b = (t["imagenet"].get(seed), t["fractaldb1k"].get(seed))
    cells.append(f"{(b['val_dice']-a['val_dice'])*100:+.2f}" if a and b else "--")
    return cells

def busi_mean(seeds, with_sd):
    t = J["busi"]["val"]; cells = []
    for cond in ("imagenet", "fractaldb1k"):
        if not all(s in t.get(cond, {}) for s in seeds):
            cells += [r"\multicolumn{4}{c}{[Running]}"]; continue
        g = lambda k, sc: ms([t[cond][s][k] for s in seeds], sc, sd=with_sd)
        cells += [g("val_dice", 100), g("val_hd95_px", 1), g("benign_dice", 100), g("malignant_dice", 100)]
    if all(s in t.get(c, {}) for c in ("imagenet", "fractaldb1k") for s in seeds):
        d = st.mean([t["fractaldb1k"][s]["val_dice"] - t["imagenet"][s]["val_dice"] for s in seeds]) * 100
        cells.append(f"{d:+.2f}")
    else: cells.append("--")
    return cells

def t3():
    L = []
    for s in SEEDS:
        L.append(" & ".join([f"Seed {s}"] + busi_row(s)) + " \\\\")
    L.append(r"\midrule")
    L.append(" & ".join([r"Mean, matched seeds 42 \& 3407 ($n{=}2$)"] + busi_mean(["42", "3407"], False)) + " \\\\")
    L.append(" & ".join([r"Mean $\pm$ SD, seeds 42, 3407, 2026 ($n{=}3$)"] + busi_mean(SEEDS, True)) + " \\\\")
    return "\n".join(L)

T3 = r"""\begin{table}[t]
\centering
\caption{BUSI matched-seed transfer results on the \emph{validation} split (53 validation groups: 46 lesion-positive, 7 normal; Hakusan A100, BiUMamba E2\_modify\_2, 300 epochs, checkpoint chosen on validation lesion-positive Dice). The BUSI test split was not constructed or evaluated. Dice and HD95 (px) are means over lesion-positive validation images (30 benign, 16 malignant); $\Delta$ is FractalDB-1k minus ImageNet Dice in percentage points (pp). No FractalDB-60 or Scratch control exists on the A100 for BUSI. Rows give per-seed results; the two-seed row uses the first two seeds (42 and 3407), and the three-seed row uses all seeds (mean $\\pm$ sample SD; the $\\Delta$ of the three-seed row is the mean of the three paired differences). ImageNet seed 2026 is its best-scoring seed, on which FractalDB-1k is lower; the matched-seed advantage of FractalDB-1k therefore shrinks from the two-seed mean to the three-seed mean, and no significance test was run.}
\label{tab:busi_matched_seed}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
 & \multicolumn{4}{c}{ImageNet} & \multicolumn{4}{c}{FractalDB-1k} & \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & Dice (\%) & HD95 (px) & Benign & Malig. & Dice (\%) & HD95 (px) & Benign & Malig. & $\Delta$Dice (pp) \\
\midrule
""" + t3() + r"""
\bottomrule
\end{tabular}}
\end{table}
"""

(HERE / "ch6_tables.tex").write_text(
    "% Chapter 6 tables for the FractalDB-1k experiments. Requires \\usepackage{booktabs,graphicx}.\n"
    "% Generated by make_ch6_tables.py from data/ch6_results.json (read-only Hakusan harvest).\n\n"
    + T1 + "\n" + T2 + "\n" + T3)
print("wrote", HERE / "ch6_tables.tex")
