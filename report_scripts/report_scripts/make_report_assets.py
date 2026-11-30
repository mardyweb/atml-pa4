"""Build the report figures (PDF, drawn at their printed size) and LaTeX table bodies from the saved results.

Usage: python make_report_assets.py <results dir of the repo> <output dir>
Every number in the report tables and figures is read from a file under results/task1, task2 or task3.
"""
import gzip, json, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
T1, T2, T3 = RES / "task1", RES / "task2", RES / "task3"
W = 5.5                                                   # NeurIPS text width in inches: figures are drawn at printed size

INK, INK2, GRID, AXIS = "#191919", "#5c5c5c", "#e6e6e6", "#b8b8b8"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MK = ["o", "s", "^", "D", "v", "P"]
RING = dict(markeredgecolor="white", markeredgewidth=0.5)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.3, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.4, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 1.1, "lines.markersize": 3.5, "axes.titlepad": 3, "axes.labelpad": 1.5,
                     "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "legend.columnspacing": 1.0,
                     "pdf.fonttype": 42, "figure.dpi": 150})

import os
# FIG_SHORT=1 renders the main-body figures shorter (same width and font sizes) with abbreviated axis labels
SHORTFIG = os.environ.get("FIG_SHORT") == "1"
_HS = dict(tradeoff=0.8, allocation=0.85, attention=0.85, mqar=1.0, kv=0.85, alignment=0.88, speed=0.8)
def S(name): return _HS[name] if SHORTFIG else 1.0
def L(long, short): return short if SHORTFIG else long

def figure(h, **kw):
    return plt.subplots(figsize=(W, h), layout="constrained", **kw)

def save(fig, name):
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.04)
    fig.savefig(FIG / f"{name}.pdf")                        # no tight bbox: the PDF is exactly W inches wide
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)

def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left")

def num(x, d=2, sign=False):
    """Number in LaTeX math mode with a true minus sign."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x == 0:
        return f"${0:.{d}f}$"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return f"${s}$"

def ci(est, lo, hi, d=3, sign=True, lead=True):
    if est == 0 and lo == 0 and hi == 0:
        return "$0$ [$0$, $0$]"
    out = f"{num(est, d, sign)} [{num(lo, d)}, {num(hi, d)}]"
    return out if lead else re.sub(r"(?<![0-9])0\.", ".", out)

def tex(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b) if a != "\\" else s.replace(a, "\x00")
    return s.replace("\x00", r"\textbackslash{}").replace("\n", " ")

def short(s, n):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "..."

def write(name, body):
    (TAB / f"{name}.tex").write_text(body.strip() + "\n")

def ppl(x):
    if x < 100:
        return f"{x:.2f}"
    if x < 10000:
        return f"{x:.0f}"
    m, e = f"{x:.1e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"

# =====================================================================================================================
# Task 1: model compression
# =====================================================================================================================
q1 = pd.read_csv(T1 / "tables/quality.csv").set_index("condition")
r1 = pd.read_csv(T1 / "tables/resources.csv").set_index("condition")
b1 = pd.read_csv(T1 / "tables/bootstrap_ci.csv")
cc1 = pd.read_csv(T1 / "tables/calibration_carryover.csv")
LAB1 = dict(magnitude="P1 Magnitude", wanda="P2 Wanda", owl="P3 OWL", wanda24="Wanda 2:4", rtn="Q1 RTN", awq="Q2 AWQ",
            mixed="Q3 KL-probe")

def budget(c):
    lvl = c.split("_")[-1]
    return f"{lvl}\\%" if lvl.isdigit() else lvl.upper()

# Table: quality and storage of every condition.
def lerr(x):
    return "$<$.0001" if 0 < x < 1e-4 else f"{x:.4f}"[1:] if x < 1 else f"{x:.3f}"

def acc_cell(acc, d):
    return f"{100 * acc:.1f} ({num(d, 1, True)})"

rows, prev = [], None
fp = q1.loc["fp16"]
hs512 = q1[q1.hs_n == 512].iloc[0]
fp512 = (100 * hs512.hs_acc - hs512.hs_dacc_pp, 100 * hs512.hs_acc_norm - hs512.hs_dacc_norm_pp)   # FP16 on the 512-example subset
rows.append(f"FP16 & -- & -- & {r1.loc['fp16', 'repr_MB']:.0f} & -- & {ppl(fp.wt2_ppl)} & -- & {ppl(fp.c4_ppl)} & -- & "
            f"{100 * fp.hs_acc:.1f}/{fp512[0]:.1f} & {100 * fp.hs_acc_norm:.1f}/{fp512[1]:.1f} & 2000/512 \\\\")
order = ["magnitude_25", "magnitude_50", "magnitude_75", "wanda_25", "wanda_50", "wanda_75", "owl_50", "owl_75", "wanda24_50",
         "rtn_int8", "rtn_int4", "rtn_int3", "awq_int8", "awq_int4", "awq_int3", "mixed_int4", "mixed_int3"]
for c in order:
    fam = c.rsplit("_", 1)[0]
    q, r = q1.loc[c], r1.loc[c]
    if fam != prev:
        rows.append("\\midrule" if prev is None or fam == "rtn" else "\\addlinespace[1pt]")
    achieved = f"{100 * (1 - r.nonzero_frac):.1f}\\%" if q.family.startswith("P") or q.family == "2:4" else f"{r.effective_bits:.2f} b/w"
    stored = r.pattern_2of4_MB if c == "wanda24_50" else r.repr_MB
    rows.append(f"{LAB1[fam] if fam != prev else ''} & {budget(c)} & {achieved} & {stored:.0f} & {lerr(r.mean_layer_err)} & {ppl(q.wt2_ppl)} & "
                f"{num(q.wt2_nll - fp.wt2_nll, 3, True)} & {ppl(q.c4_ppl)} & {num(q.c4_nll - fp.c4_nll, 3, True)} & "
                f"{acc_cell(q.hs_acc, q.hs_dacc_pp)} & {acc_cell(q.hs_acc_norm, q.hs_dacc_norm_pp)} & {int(q.hs_n)} \\\\")
    prev = fam
write("t1_quality", r"""
\begin{tabular}{@{}llrrrrrrrrrr@{}}
\toprule
 & & & Stored & Layer & \multicolumn{2}{c}{WikiText-2} & \multicolumn{2}{c}{C4} & \multicolumn{3}{c}{HellaSwag, \% ($\Delta$ pp)} \\
\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-12}
Method & Budget & Achieved & (MB) & error & PPL & $\Delta$NLL & PPL & $\Delta$NLL & acc & acc\_n & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Table: adaptive minus uniform allocation at matched budgets, with calibration-versus-held-out diagnostic.
rows, budgets = [], []
for a, b, lab in (("owl_50", "wanda_50", "P3 $-$ P2, 50\\%"), ("owl_75", "wanda_75", "P3 $-$ P2, 75\\%"),
                  ("mixed_int4", "awq_int4", "Q3 $-$ Q2, INT4"), ("mixed_int3", "awq_int3", "Q3 $-$ Q2, INT3")):
    x = b1[(b1.a == a) & (b1.b == b)].iloc[0]
    d = cc1[(cc1.adaptive == a) & (cc1.uniform == b)].iloc[0]
    key = "zeroed" if a.startswith("owl") else "packed_MB"
    assert r1.loc[a, key] == r1.loc[b, key]                                   # matched budget: identical counts / bytes
    budgets.append(f"{r1.loc[a, key] / 1e6:.1f}M zeroed" if key == "zeroed" else f"{r1.loc[a, key]:.1f} MB")
    cd = lambda v: re.sub(r"(?<![0-9])0\.", ".", num(v, 3, True))
    pd_ = 2 if abs(x.wt2_ppl) < 100 else 0
    rows.append(f"{lab} & {cd(d.d_calib_nll)}\\,/\\,{cd(d.d_dev_nll)} & {ci(x.wt2_ppl, x.wt2_ppl_lo, x.wt2_ppl_hi, pd_)} & "
                f"{ci(x.c4_ppl, x.c4_ppl_lo, x.c4_ppl_hi, pd_)} & {ci(100 * x.hs_acc, 100 * x.hs_acc_lo, 100 * x.hs_acc_hi, 1)} & "
                f"{ci(100 * x.hs_acc_norm, 100 * x.hs_acc_norm_lo, 100 * x.hs_acc_norm_hi, 1)} & {int(x.hs_n)} \\\\")
write("t1_paired", r"""
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Comparison & $\Delta$NLL & \multicolumn{2}{c}{$\Delta$PPL [95\% CI]} & \multicolumn{2}{c}{HellaSwag, pp [95\% CI]} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
A $-$ B & calib. / dev & WikiText-2 & C4 & $\Delta$acc & $\Delta$acc\_n & $n_{\mathrm{HS}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{7}{@{}l}{Identical budgets for A and B: %s weights (50\%%), %s (75\%%); %s (INT4), %s (INT3).} \\
\bottomrule
\end{tabular}""" % tuple(budgets))

# Table: resource accounting at one budget per method, plus the sparse-kernel check.
kc = json.load(open(T1 / "sparse_kernel_check.json"))
se = pd.read_csv(T1 / "tables/selection_effort.csv")
assert se.method.iloc[0].startswith("P3") and se.method.iloc[1].startswith("Q3")
rows = []
for c, rep in (("fp16", "dense FP16"), ("magnitude_50", "bitmap sparse"), ("wanda_50", "bitmap sparse"), ("owl_50", "bitmap sparse"),
               ("wanda24_50", "2:4 index"), ("rtn_int4", "packed INT4"), ("awq_int4", "packed INT4"), ("mixed_int4", "packed INT4")):
    r = r1.loc[c]
    fam = c.rsplit("_", 1)[0]
    name = "FP16" if c == "fp16" else f"{LAB1[fam].split(' ', 1)[-1] if fam != 'wanda24' else 'Wanda 2:4'} {budget(c)}"
    stored = r.pattern_2of4_MB if c == "wanda24_50" else r.repr_MB
    t = "--" if c == "fp16" else f"{r.method_time_s:.0f} / {r.total_time_s:.0f}"
    cp = "--" if c == "fp16" else f"{r.compress_peak_alloc_MB:.0f}"
    rows.append(f"{name} & {rep} & {stored:.0f} ({stored / r.dense_fp16_MB:.2f}) & {r.exec_peak_alloc_MB:.0f} ({r.peak_ratio:.2f}) & "
                f"{r.prefill512_ms:.0f} / {r.prefill2048_ms:.0f} & {r.decode_ms_per_tok:.1f} ({r.decode_ratio:.2f}) & {t} & {cp} \\\\")
write("t1_resources", r"""
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & Stored & Stored MB & Peak alloc. & Prefill ms & Decode ms/ & Compress s & Compr. \\
Condition & format & (ratio) & MB (ratio) & 512 / 2048 & tok (ratio) & (method / total) & peak MB \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{8}{@{}l}{One-layer matmul: dense FP16 %.2f ms, dense FP32 %.2f ms; CSR sparse FP32 %.1f ms (50\%%), %.1f ms (75\%%).} \\
\multicolumn{8}{@{}l}{Selection cost: OWL dev-set grid %d runs, %.0f s; Q3 KL probe %d runs, %.0f s.} \\
\bottomrule
\end{tabular}""" % (kc["dense_fp16_ms"], kc["dense_fp32_ms"], kc["csr_fp32_50_ms"], kc["csr_fp32_75_ms"], se.runs.iloc[0], se.seconds.iloc[0], se.runs.iloc[1], se.seconds.iloc[1]))

# Table: one HellaSwag case from the fixed selection (first "FP16 right, some compressed wrong").
cases = json.load(open(T1 / "qualitative_cases.json"))
QCOLS = [("fp16", "FP16"), ("magnitude_50", "Mag.\\ 50\\%"), ("wanda_50", "Wanda 50\\%"), ("owl_50", "OWL 50\\%"),
         ("rtn_int3", "RTN INT3"), ("awq_int3", "AWQ = Q3 INT3")]

def case_table(case, width=52):
    best = {k: int(np.argmax(case["scores"][k])) for k, _ in QCOLS}
    assert case["scores"]["awq_int3"] == case["scores"]["mixed_int3"]
    out = [r"\multicolumn{7}{@{}p{\linewidth}@{}}{\emph{Context} (order %d): %s} \\" % (case["order"], tex(short(case["query"], 190))), r"\midrule"]
    for j, ch in enumerate(case["choices"]):
        cells = [(r"\textbf{%s}" if best[k] == j else "%s") % num(case["scores"][k][j], 1) for k, _ in QCOLS]
        out.append(f"{j}{'$^{*}$' if j == case['gold'] else ''} {tex(short(ch, width))} & " + " & ".join(cells) + r" \\")
    return out

case = next(c for c in cases if c["kind"] == "fp16_right_some_compressed_wrong")
write("t1_case", r"""
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Ending ($^{*}$ gold) & """ + " & ".join(h for _, h in QCOLS) + r""" \\
\midrule
""" + "\n".join(case_table(case)) + r"""
\bottomrule
\end{tabular*}""")
write("t1_cases_all", "\n".join(
    [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule", "Ending ($^{*}$ gold) & " + " & ".join(h for _, h in QCOLS) + r" \\"] +
    sum([[r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Selection group: %s}} \\" % c["kind"].replace("_", " ")] + case_table(c) for c in cases], []) +
    [r"\bottomrule", r"\end{tabular*}"]))

# Figure: OWL and KL-probe sensitivity, and the final sparsity and bit maps.
sc = pd.read_csv(T1 / "tables/wanda_score_distributions.csv")
sel = pd.read_csv(T1 / "tables/p3_dev_selection.csv")
p3 = json.load(open(T1 / "p3_selection.json"))
q3 = json.load(open(T1 / "q3_sensitivity_allocation.json"))
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NB = sc.block.nunique()
chosen = {s: sel[sel.sparsity == s].sort_values("dev_nll").iloc[0] for s in (0.5, 0.75)}
fig = plt.figure(figsize=(W, 1.5 * S("allocation")), layout="constrained")
gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.1, 1.1, 0.62])
ax = fig.add_subplot(gs[0])
Mh = int(chosen[0.75].M)
hm = sc.pivot(index="name", columns="block", values=f"outlier_M{Mh}").reindex(PROJ) * 100
im = ax.imshow(hm.values, aspect="auto", cmap="Blues", interpolation="nearest")
ax.set_yticks(range(len(PROJ))); ax.set_yticklabels([p.replace("_proj", "") for p in PROJ])
ax.set_xticks(range(0, NB, 9)); ax.set_xlabel("block"); ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.05); cb.ax.tick_params(labelsize=5.8, length=1.5); cb.outline.set_visible(False)
cb.set_label(L("% weights with score > M x mean", "% weights > M x mean"), fontsize=5.8)
title(ax, "a", f"OWL outlier ratio, M={Mh}")
ax = fig.add_subplot(gs[1])
for k, s in enumerate((0.5, 0.75)):
    g = chosen[s]
    rec = next(x for x in p3 if x["sparsity"] == s and x["M"] == g.M and abs(x["lam"] - g.lam) < 1e-9)
    per_block = 2 * r1.loc["wanda_50", "zeroed"] / NB                         # eligible weights per block (identical blocks)
    sp = 100 * np.array(rec["zeros"]) / per_block
    assert abs(np.array(rec["zeros"]).sum() - r1.loc[f"owl_{int(100 * s)}", "zeroed"]) <= NB
    ax.plot(range(NB), sp, MK[k] + "-", color=COL[k], ms=2.6, **RING)
    ax.axhline(100 * s, color=COL[k], ls=":", lw=0.9)
    ax.text(0.3 if s == 0.5 else 13.5, 100 * s + (5.5 if s == 0.75 else -12), f"{int(100 * s)}% budget: M={int(g.M)}, $\\lambda$={g.lam:g}",
            color=COL[k], fontsize=5.8, ha="left" if s == 0.5 else "center")
ax.set_ylim(34, 88); ax.set_xlabel("block"); ax.set_ylabel("block sparsity (%)"); ax.set_xticks(range(0, NB, 9))
title(ax, "b", "P3 sparsity map")
ax = fig.add_subplot(gs[2])
for k, bits in enumerate(("2", "3", "4", "8")):
    ax.plot(range(NB), [b[bits] for b in q3["kl"]], MK[k] + "-", color=COL[k], ms=2.4, **RING, label=f"{bits}-bit")
ax.set_yscale("log"); ax.set_xlabel("block"); ax.set_ylabel("KL to dense (nats/token)"); ax.set_xticks(range(0, NB, 9))
ax.legend(ncol=4, fontsize=5.6, loc="center", bbox_to_anchor=(0.5, 0.3), handlelength=1.0, columnspacing=0.6)
title(ax, "c", "Q3 KL probe")
ax = fig.add_subplot(gs[3])
for k, al in enumerate(q3["allocations"]):
    ax.step(range(NB), al["bits"], where="mid", color=COL[k + 1], label=al["budget"] + (" = uniform" if not al["differs_from_uniform"] else ""))
ax.set_ylim(1.5, 8.5); ax.set_yticks([2, 3, 4, 8]); ax.set_xticks(range(0, NB, 9)); ax.set_xlabel("block"); ax.set_ylabel("bits")
ax.legend(fontsize=5.8, loc="upper center", handlelength=1.0); title(ax, "d", "Q3 bit map")
save(fig, "t1_allocation")

# Figure: resource-quality trade-off, pruning against sparsity and quantization against packed bytes.
# Colour follows the role: naive uniform (Magnitude, RTN), activation-aware uniform (Wanda, AWQ), adaptive (OWL, Q3).
fig, axs = figure(1.6 * S("tradeoff"), ncols=2)
fp_ppl = q1.loc["fp16", "wt2_ppl"]
ax = axs[0]
for k, (fam, lab) in enumerate((("magnitude", "P1 Magnitude"), ("wanda", "P2 Wanda"), ("owl", "P3 OWL"), ("wanda24", "Wanda 2:4"))):
    cs = [c for c in q1.index if c.rsplit("_", 1)[0] == fam]
    xs = [100 * (1 - r1.loc[c, "nonzero_frac"]) for c in cs]
    ys = [q1.loc[c, "wt2_ppl"] for c in cs]
    if fam in ("magnitude", "wanda"):
        xs, ys = [0] + xs, [fp_ppl] + ys                                   # uniform curves start at the unchanged model
    ax.plot(xs, ys, MK[k] + ("-" if len(xs) > 1 else ""), color=COL[k], ms=4 if fam == "wanda24" else 3.5, **RING, label=lab)
ax.plot([0], [fp_ppl], "o", color=INK, ms=3.5, **RING, zorder=5)
ax.annotate("FP16", (0, fp_ppl), xytext=(3, 4), textcoords="offset points", fontsize=5.8, color=INK2)
ax.set_yscale("log"); ax.set_xticks([0, 25, 50, 75]); ax.set_xlim(-4, 79)
ax.set_xlabel("eligible-weight sparsity (%)"); ax.set_ylabel("WikiText-2 PPL (log)")
ax.legend(loc="upper left", handlelength=1.4)
title(ax, "a", "Pruning")
ax = axs[1]
cols = ["int3", "int4", "int8"]
mb = [r1.loc[f"rtn_{c}", "packed_MB"] for c in cols] + [r1.loc["fp16", "dense_fp16_MB"]]
for k, (fam, lab) in enumerate((("rtn", "Q1 RTN"), ("awq", "Q2 AWQ"))):
    assert all(r1.loc[f"{fam}_{c}", "packed_MB"] == r1.loc[f"rtn_{c}", "packed_MB"] for c in cols)
    ax.plot(mb, [q1.loc[f"{fam}_{c}", "wt2_ppl"] for c in cols] + [fp_ppl], MK[k] + "-", color=COL[k], **RING, label=lab)
q3x = [r1.loc[f"mixed_{c}", "packed_MB"] for c in ("int3", "int4")]
ax.plot(q3x, [q1.loc[f"mixed_{c}", "wt2_ppl"] for c in ("int3", "int4")], MK[2], ms=7, mfc="none", mec=COL[2], mew=0.9,
        label="Q3 KL-probe (= Q2)")
ax.plot([mb[-1]], [fp_ppl], "o", color=INK, ms=3.5, **RING, zorder=5)
ax.annotate("FP16", (mb[-1], fp_ppl), xytext=(-3, 4), textcoords="offset points", fontsize=5.8, color=INK2, ha="right")
for m, bw, yy, off, ha in ((mb[0], "INT3", q1.loc["rtn_int3", "wt2_ppl"], (5, -1), "left"),
                           (mb[1], "INT4", q1.loc["rtn_int4", "wt2_ppl"], (4, 2), "left"),
                           (mb[2], "INT8", q1.loc["awq_int8", "wt2_ppl"], (0, 4), "center")):
    ax.annotate(bw, (m, yy), xytext=off, textcoords="offset points", fontsize=5.8, color=INK2, ha=ha, va="bottom" if off[1] > 0 else "center")
ax.set_xticks([1000, 1500, 2000, 2500, 3000]); ax.set_xlim(850, 3250)
ax.set_xlabel("packed weight storage (MB, incl. metadata)"); ax.set_ylabel("WikiText-2 PPL")
ax.legend(loc="upper right", handlelength=1.4)
title(ax, "b", "Quantization")
save(fig, "t1_tradeoff")
print("task 1 done")

# =====================================================================================================================
# Task 2: attention and memory
# =====================================================================================================================
ea = pd.read_csv(T2 / "tables/partA_errors.csv")
ba = pd.read_csv(T2 / "tables/partA_benchmark.csv")
IMPL = {"dense": ("dense", COL[0], "o"), "tiled": ("tiled, online softmax", COL[1], "s"), "sdpa": ("PyTorch SDPA (default)", COL[2], "^"),
        "tiled_fp32_state": ("tiled, FP32 running state", COL[3], "D")}
Ls = sorted(ea.L.unique())

def attention_figure(dtypes, name):
    fig, axes = figure(1.6 * S("attention"), ncols=4)
    ea_ = ea.assign(grad=ea[["grad_q_rel_err", "grad_k_rel_err", "grad_v_rel_err"]].max(axis=1))
    for ax, col, ttl in ((axes[0], "out_rel_err", "output error"), (axes[1], "grad", "gradient error (max of dQ, dK, dV)")):
        for impl, (lab, c, m) in IMPL.items():
            for dt in ("fp32", "fp16"):
                d = ea_[(ea_.impl == impl) & (ea_.dtype == dt) & (ea_.status == "ok")].sort_values("L")
                d = d[d[col] > 0]                                      # dense FP32 is the reference (error exactly 0)
                if len(d):
                    ax.plot(d.L, d[col], m + ("-" if dt == "fp16" else "--"), color=c, ms=2.8, **RING, mfc=c if dt == "fp16" else "white")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(Ls[::2]); ax.set_xticklabels([str(l) for l in Ls[::2]])
        ax.set_xlabel("sequence length L"); title(ax, "ab"[axes.tolist().index(ax)], ttl.split(" (")[0])
    axes[0].set_ylabel(L("relative error vs dense FP32", "rel. error vs FP32"))
    for ax, col, ttl, yl in ((axes[2], "median_ms", "latency", L("median time (ms)", "median ms")), (axes[3], "extra_alloc_mb", "memory", L("peak extra allocation (MB)", "peak extra MB"))):
        for impl, (lab, c, m) in IMPL.items():
            for mode, ls in (("fwd", "-"), ("fwd+bwd", ":")):
                d = ba[(ba.impl == impl) & (ba.dtype.isin(dtypes)) & (ba["mode"] == mode) & (ba.status == "ok")].sort_values("L")
                if len(d):
                    ax.plot(d.L, d[col], m + ls, color=c, ms=2.8, **RING)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(Ls[::2]); ax.set_xticklabels([str(l) for l in Ls[::2]])
        ax.set_xlabel("sequence length L"); ax.set_ylabel(yl); title(ax, "cd"[col != "median_ms"], f"{ttl}, {'/'.join(d.upper() for d in dtypes)}")
    h = [Line2D([], [], color=c, marker=m, ms=3, label=lab) for k, (lab, c, m) in IMPL.items()]
    h += [Line2D([], [], color=INK2, ls="-", label="FP16 (a, b); forward (c, d)"), Line2D([], [], color=INK2, ls="--", label="FP32 (a, b)"),
          Line2D([], [], color=INK2, ls=":", label="fwd + bwd (c, d)")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=6, handlelength=1.8)
    save(fig, name)

attention_figure(["fp16"], "t2_attention")
attention_figure(["fp32"], "t2_attention_fp32")

# Table: SDPA backends at the longest length (forward and forward + backward timed separately).
bk = pd.read_csv(T2 / "tables/partA_backends.csv")
Lmax = bk.L.max()
rows = []
for be in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
    cells = []
    for dt in ("fp32", "fp16"):
        x = bk[(bk.L == Lmax) & (bk.dtype == dt) & (bk.backend == be)].iloc[0]
        if x.status != "ok":
            cells.append(r"\multicolumn{2}{c}{unsupported}")
        else:
            star = "$^{*}$" if x.matches_default else ""
            fb = f"{x.fwd_bwd_ms:.2f}" if x.fwd_bwd_status == "ok" else "fails"
            cells.append(f"{x.fwd_ms:.2f}{star} & {fb}")
    rows.append(be.replace("_ATTENTION", "").replace("EFFICIENT", "mem.-efficient").replace("FLASH", "Flash").replace("CUDNN", "cuDNN").replace("MATH", "math")
                + " & " + " & ".join(cells) + r" \\")
write("t2_backends", r"""
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{FP32 (ms)} & \multicolumn{2}{c}{FP16 (ms)} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
SDPA backend & fwd & fwd+bwd & fwd & fwd+bwd \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Table: MQAR mechanisms, analytical cost at T = 256 against measured cost.
rc = pd.read_csv(T2 / "tables/partB_resources_T256.csv").set_index("kind")
sw = pd.read_csv(T2 / "tables/partB_inference_sweep.csv")
Tmax = sw["T"].max()
rows = []
for k, lab in (("dense", "dense"), ("window", "window $W{=}64$"), ("dilated", "dilated"), ("linear", "linear"), ("gated_linear", "gated linear")):
    x = rc.loc[k]
    s = sw[(sw.kind == k) & (sw["T"] == Tmax)]
    ms, mb = (f"{s.median_ms.iloc[0]:.1f}", f"{s.peak_alloc_mb.iloc[0]:.0f}") if len(s) else ("--", "--")
    rows.append(f"{lab} & {int(x.pairs_per_layer):,} & {x.state_bytes_per_layer / 1024:.1f} & {x.mean_train_seconds:.1f} & {ms} & {mb} \\\\")
write("t2_mqar_costs", r"""
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Analytical, $T{=}256$} & \multicolumn{3}{c}{Measured} \\
\cmidrule(lr){2-3}\cmidrule(l){4-6}
Mechanism & pairs/layer & state KiB & train s & ms, $T{=}%d$ & MB, $T{=}%d$ \\
\midrule
""" % (Tmax, Tmax) + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Figure: MQAR learning curves (left) and accuracy by test regime and source distance (right).
acc = pd.read_csv(T2 / "tables/partB_accuracy_summary.csv")
runs = [json.load(open(p)) for p in sorted((T2 / "partB/runs").glob("*.json"))]
KIND = {"dense": "dense", "window": "window W=64", "linear": "linear", "dilated": "dilated", "gated_linear": "gated linear (B3)"}
KC = {4: COL[0], 8: COL[1], 16: COL[2]}
fig = plt.figure(figsize=(W, 2.48 * S("mqar")), layout="constrained")
sf_left, sf_right = fig.subfigures(1, 2, width_ratios=[0.8, 1.2], wspace=0.01)
axs = sf_left.subplots(3, 2)
for i, kind in enumerate(KIND):
    ax = axs.flat[i]
    for (K, reg), grp in pd.DataFrame([dict(K=r["K"], reg=r["regime"], r=r) for r in runs if r["kind"] == kind]).groupby(["K", "reg"]):
        steps = grp.r.iloc[0]["dev"]["step"]
        ys = np.array([g["dev"][reg] for g in grp.r])
        ax.fill_between(steps, ys.min(0), ys.max(0), color=KC[K], alpha=0.18, lw=0)
        ax.plot(steps, ys.mean(0), "-" if reg == "mixed" else "--", marker="o", ms=2.2, color=KC[K], **RING)
    ax.set_ylim(-0.03, 1.05); ax.set_xlim(0, 4700); ax.set_xticks([0, 2000, 4000]); ax.set_xticklabels(["0", "2k", "4k"]); ax.set_yticks([0, 0.5, 1])
    ax.set_title(KIND[kind], fontsize=6.5, pad=2)
    if i % 2 == 0:
        ax.set_ylabel("dev accuracy")
    if i >= 3:
        ax.set_xlabel("updates")
axs.flat[5].axis("off")
axs.flat[5].legend(handles=[Line2D([], [], color=KC[k], label=f"K={k}") for k in KC] +
                   [Line2D([], [], color=INK2, ls="-", label="trained on mixed"), Line2D([], [], color=INK2, ls="--", label="trained on near"),
                    Patch(color=INK2, alpha=0.18, label="min-max, 3 seeds")], loc="center", fontsize=5.8, ncol=1)
sf_left.suptitle("(a) learning curves on the training regime", x=0.02, ha="left", fontsize=7)
ORDER = [("dense", 4, "mixed", "trained mask"), ("dense", 8, "mixed", "trained mask"), ("dense", 16, "mixed", "trained mask"), ("dense", 16, "near", "trained mask"),
         ("dense", 4, "mixed", "W=64 mask at test only"), ("dense", 8, "mixed", "W=64 mask at test only"), ("dense", 16, "mixed", "W=64 mask at test only"),
         ("dense", 16, "near", "W=64 mask at test only"), ("window", 4, "near", "trained mask"), ("window", 8, "near", "trained mask"),
         ("window", 16, "near", "trained mask"), ("window", 16, "mixed", "trained mask"), ("linear", 4, "mixed", "trained mask"),
         ("linear", 8, "mixed", "trained mask"), ("linear", 16, "mixed", "trained mask"), ("dilated", 4, "mixed", "trained mask"),
         ("dilated", 16, "mixed", "trained mask"), ("gated_linear", 16, "mixed", "trained mask")]
CCOL = [("acc_near_mean", "near"), ("acc_far_mean", "far"), ("acc_mixed_mean", "mixed"), ("acc_[0,32)_mean", "1-31"),
        ("acc_[32,64)_mean", "32-63"), ("acc_[64,128)_mean", "64-127"), ("acc_[128,256)_mean", "128+")]
M, labels, sds = [], [], []
for kind, K, reg, mask in ORDER:
    x = acc[(acc.kind == kind) & (acc.K == K) & (acc.train_regime == reg) & (acc.eval_mask == mask)].iloc[0]
    M.append([x[c] for c, _ in CCOL]); sds.append(max(x.acc_near_std, x.acc_far_std, x.acc_mixed_std))
    nm = "dense, W64 test mask" if mask != "trained mask" else {"window": "window W64", "gated_linear": "gated linear"}.get(kind, kind)
    labels.append(f"{nm}  K{K} {reg}")
M = np.array(M)
ax = sf_right.subplots()
ax.imshow(M, cmap="Blues", vmin=0, vmax=1.25, aspect="auto", interpolation="nearest")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, "1.0" if v >= 0.995 else f"{v:.2f}"[1:] if v < 1 else f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                color="white" if v > 0.72 else INK)
    ax.text(M.shape[1] - 0.35, i, f"{sds[i]:.2f}"[1:] if sds[i] < 1 else "1.0", ha="left", va="center", fontsize=5.6, color=INK2)
ax.text(M.shape[1] - 0.35, -1.0, "seed\nSD", ha="left", va="center", fontsize=5.6, color=INK2)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=5.9)
ax.set_xticks(range(len(CCOL))); ax.set_xticklabels([c for _, c in CCOL], fontsize=5.8)
ax.xaxis.tick_top(); ax.tick_params(length=0); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
for y in (3.5, 7.5, 11.5, 14.5):
    ax.axhline(y, color="white", lw=1.6)
ax.axvline(2.5, color="white", lw=1.6)
ax.set_xlim(-0.5, M.shape[1] + 0.5)
ax.text(1, M.shape[0] - 0.1, "test set", ha="center", va="top", fontsize=6, color=INK2)
ax.text(4.5, M.shape[0] - 0.1, "source distance (tokens)", ha="center", va="top", fontsize=6, color=INK2)
ax.set_ylim(M.shape[0] + 0.7, -0.5)
ax.set_title("(b) final test accuracy (mean of 3 seeds)", loc="left", pad=11)
save(fig, "t2_mqar")

# Table: KV cache at the matched INT4 budget, with paired CIs and the accuracy breakdown.
mb = pd.read_csv(T2 / "tables/partC_matched_budget.csv").set_index("method")
bs = pd.read_csv(T2 / "tables/partC_bootstrap.csv")
bd = pd.read_csv(T2 / "tables/partC_breakdown.csv")
KVM = [("fp16", "FP16 reference"), ("sink_recent", "sink + recent"), ("question_aware", "question-aware"),
       ("int4_token", "INT4 token K, V"), ("int4_channel", "INT4 channel K"), ("hybrid", "hybrid FP16+INT2")]
rows = []
for m, lab in KVM:
    x = mb.loc[m]
    if m == "fp16":
        d = "--"
    else:
        b = bs[(bs.a == m) & (bs.b == "fp16")].iloc[0]
        d = ci(100 * b["diff"], 100 * b.lo, 100 * b.hi, 1).replace(".0$", "$").replace("$0$", "0")
    ev = "--" if math.isnan(x.evidence_kept) else f"{100 * x.evidence_kept:.1f}"
    brk = lambda f, lv: "/".join(f"{100 * bd[(bd.factor == f) & (bd.level.astype(str) == str(v))][m].iloc[0]:.0f}" for v in lv)
    rows.append(f"{lab} & {100 * x.accuracy:.1f} & {d} & {x.ref_answer_nll:.3f} & {x.kl_teacher_forced:.4f} & {ev} & "
                f"{x.packed_MB:.1f} ({100 * x.frac_of_fp16:.0f}\\%) & {brk('target_tokens', [2048, 4096])} & "
                f"{brk('position', ['start', 'middle', 'end'])} & {brk('distractors', [0, 2, 8])} \\\\")
write("t2_kv", r"""
\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Exact match (\%%)} & Ref. & KL & Evid. & Packed MB & \multicolumn{3}{c}{Exact match (\%%) by} \\
\cmidrule(lr){2-3}\cmidrule(l){8-10}
Cache & acc. & $\Delta$ vs FP16 [CI] & NLL & (t.f.) & kept \%% & (\%% FP16) & len.\ 2k/4k & start/mid/end & distr.\ 0/2/8 \\
\midrule
""".replace("%%", "%") + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Figure: KV systems costs (top) and the fixed set of aligned generations with FP16 selection masks (bottom).
sy = pd.read_csv(T2 / "tables/partC_systems.csv")
pk = pd.read_csv(T2 / "tables/partC_packed_benchmark.csv")
kq = json.load(open(T2 / "partC/qualitative_cases.json"))
SHORT = dict(fp16="FP16", sink_recent="sink+recent", question_aware="question-aware", int4_token="INT4 token", int4_channel="INT4 channel", hybrid="hybrid")
fig = plt.figure(figsize=(W, 1.68 * S("kv")), layout="constrained")
axs = fig.subplots(1, 3, width_ratios=[1.15, 1.0, 1.15])
Lc = sy.target_tokens.max()
d = sy[sy.target_tokens == Lc].set_index("method").reindex([m for m, _ in KVM])
y = np.arange(len(d))[::-1]
left = np.zeros(len(d))
for k, (col, lab) in enumerate((("prefill_s", "prefill"), ("score_s", "importance scoring"), ("compress_s", "compression"), ("decode_s", "decode"))):
    axs[0].barh(y, 1e3 * d[col], left=left, color=COL[k], height=0.7, edgecolor="white", linewidth=0.6, label=lab)
    left += 1e3 * d[col].values
for yi, n in zip(y, d.new_tokens):
    axs[0].text(left[len(d) - 1 - yi] + 8, yi, f"{n:.0f} tok", va="center", fontsize=5.6, color=INK2)
axs[0].set_yticks(y); axs[0].set_yticklabels([SHORT[m] for m in d.index]); axs[0].set_xlabel("ms per prompt"); axs[0].grid(axis="y", visible=False)
axs[0].set_xlim(0, left.max() * 1.2)
axs[0].legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, L(-0.24, -0.33)), ncol=2, handlelength=1.0, columnspacing=0.6)
title(axs[0], "a", f"time by stage, {Lc} target")
w = 0.27
for k, (col, lab) in enumerate((("ctx_bytes", "packed context (calculated)"), ("live_cache_bytes", "live cache incl. decode tail"), ("gpu_cache_bytes", "allocated on GPU"))):
    axs[1].barh(y + (1 - k) * w, d[col] / 1e6, height=w, color=COL[k], label=lab)
axs[1].set_yticks(y); axs[1].set_yticklabels([]); axs[1].set_xlabel("MB per prompt"); axs[1].grid(axis="y", visible=False)
axs[1].legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, L(-0.24, -0.33)), ncol=1, handlelength=1.0)
title(axs[1], "b", f"cache size, {Lc} target")
pk = pk.sort_values(["target_tokens", "batch"])
xs = np.arange(len(pk))
w = 0.2
for k, (col, lab) in enumerate((("pack_ms", "pack (encode)"), ("unpack_ms", "unpack (decode)"), ("decode_step_fp16_ms", "decode step, FP16 cache"),
                                ("decode_step_with_unpack_ms", "decode step + unpack"))):
    axs[2].bar(xs + (k - 1.5) * w, pk[col], width=w, color=COL[k], yerr=pk[col.replace("_ms", "_std_ms")], ecolor=INK2, error_kw=dict(lw=0.6, capsize=1), label=lab)
axs[2].set_xticks(xs); axs[2].set_xticklabels([f"{t // 1024}k ctx\nbatch {b}" for t, b in zip(pk.target_tokens, pk.batch)])
axs[2].set_ylabel("ms (median, 10 reps)"); axs[2].grid(axis="x", visible=False); axs[2].set_ylim(0, pk.decode_step_with_unpack_ms.max() * 1.55)
axs[2].legend(fontsize=5.6, ncol=2, loc="upper left", handlelength=1.0, columnspacing=0.6)
title(axs[2], "c", "packed INT4 cache")
save(fig, "t2_kv")
fig = plt.figure(figsize=(W, 1.45), layout="constrained")
axs = fig.subplots(2, 3)
for ax, c in zip(axs.flat, kq):
    n = c["context_tokens"]
    nb_ = 240
    edges = np.linspace(0, n, nb_ + 1)
    dark, grey, lightb = np.array([0.145, 0.49, 0.878]), np.array([0.93, 0.93, 0.93]), np.array([0.80, 0.88, 0.97])
    for i, m in enumerate(("sink_recent", "question_aware", "hybrid")):
        yy = 2 - i
        f = np.histogram(np.array(c["fp16_positions"][m]), bins=edges)[0] / np.diff(edges)      # share of positions kept in FP16
        base = lightb if m == "hybrid" else grey
        rgb = base[None] * (1 - f[:, None]) + dark[None] * f[:, None]
        ax.imshow(rgb[None], extent=(0, n, yy - 0.35, yy + 0.35), aspect="auto", interpolation="nearest")
        ok = c["exact"][m]
        ax.text(n * 1.03, yy, f"{c['generations'][m].strip()[:12]} {'ok' if ok else 'wrong'}", va="center", fontsize=5.6, color=INK if ok else COL[1])
    e0, e1 = c["evidence_tokens"]
    ax.axvspan(e0, e1, color=COL[1], alpha=0.85, lw=0, ymin=0.02, ymax=0.98, zorder=3)
    ax.set_xlim(0, n); ax.set_ylim(-0.5, 2.5); ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["sink+recent", "question-aware", "hybrid"] if ax in axs[:, 0] else [])
    ax.set_xticks([0, n]); ax.set_xticklabels(["0", f"{n}"], fontsize=5.6); ax.tick_params(axis="x", pad=1); ax.grid(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_visible(False)
    _, L_, pos_, nd_, _ = c["id"].split("-")
    ax.set_title(f"{L_} target, {pos_}, {nd_} distractors: gold {c['code']}", fontsize=5.6, loc="left", pad=1.5)
fig.suptitle("Share of positions kept in FP16 (dark blue); evicted (grey) or INT2 (light blue, hybrid); orange = evidence span; right: answer",
             x=0.01, ha="left", fontsize=6.3)
save(fig, "t2_masks")

# =====================================================================================================================
# Task 3: policy distillation and speculative decoding
# =====================================================================================================================
chi = pd.read_csv(T3 / "tables/sampler_toy_chi2.csv")
chk = pd.read_csv(T3 / "tables/sampler_checks.csv")
con = pd.read_csv(T3 / "tables/consistency_target_vs_speculative.csv")
bt3 = pd.read_csv(T3 / "tables/bootstrap_comparisons.csv")
CHI_LAB = {"required: gamma 2, length 3": r"$\gamma{=}2$, length 3 (required)", "negative control: residual replaced by p": r"neg.\ control: residual $\to p$",
           "one-token rounds (gamma 1)": r"$\gamma{=}1$, length 3", "final-token truncation (gamma 4 > length)": r"$\gamma{=}4 >$ length 3",
           "longer proposals (gamma 3, length 4)": r"$\gamma{=}3$, length 4", "target-only reference sampler": "target-only sampler",
           "EOS toy (stop at EOS, gamma 2)": r"EOS toy, $\gamma{=}2$"}
pfmt = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
rows = [f"{CHI_LAB[x.test]} & {x.trials:,} & {x.chi2:.1f} ({x.dof}) & {pfmt(x.p_value)} & {'yes' if x['rejected_at_0.01'] else 'no'} \\\\"
        for _, x in chi.iterrows()]
rows.append(r"\midrule" + "\n" + f"\\multicolumn{{5}}{{@{{}}l}}{{Rollback, bonus, EOS, padding checks: {int(chk.passed.sum())}/{len(chk)} passed}} \\\\")
write("t3_chi2", r"""
\begin{tabular}{@{}lrrrr@{}}
\toprule
Markov toy test & Trials & $\chi^2$ (dof) & $p$ & Rej. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
BANK = {"teacher": "target", "original_draft": "original draft", "exact_spec_original_gamma4": r"exact spec., $\gamma{=}4$"}
rows = [f"{BANK[x.bank]} & {x.mean_response_tokens:.1f} & {x.tokens_scored:,} & {ci(x.target_nll_minus_entropy_per_token, x.gap_ci_low, x.gap_ci_high, 3)} \\\\"
        for _, x in con.iterrows()]
dl = bt3[(bt3.comparison == "exact speculative bank minus teacher bank") & (bt3.quantity == "mean response tokens")].iloc[0]
rows.append(r"\midrule" + "\n" + f"\\multicolumn{{4}}{{@{{}}l}}{{Spec.\\ $-$ target, mean length: {ci(dl.estimate, dl.ci_low, dl.ci_high, 1)} tokens}} \\\\")
write("t3_consistency", r"""
\begin{tabular}{@{}lrrr@{}}
\toprule
Response bank & Mean & Tokens & Target NLL $-$ entropy \\
(120 prompts) & length & scored & per token [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Figure: distillation curves, alignment on all banks, workload/position breakdown, expected versus measured acceptance.
upd = pd.read_csv(T3 / "tables/distillation_updates.csv")
abm = pd.read_csv(T3 / "tables/alignment_by_method.csv")
abd = pd.read_csv(T3 / "tables/alignment_breakdown.csv")
evm = pd.read_csv(T3 / "tables/acceptance_expected_vs_measured.csv")
KC3 = {"original": COL[0], "off-policy": COL[1], "on-policy": COL[2]}
SEEDS = sorted({int(r.split("_")[1]) for r in upd.run.unique()})
BANKS = ["teacher", "original_draft", "exact_spec_original_gamma4"] + [f"student_{m}_{s}" for s in SEEDS for m in ("off", "on")]
BLAB = ["target", "orig.\ndraft", "exact\nspec."] + [f"{m}\n{s}" for s in SEEDS for m in ("off", "on")]
fig = plt.figure(figsize=(W, 2.62 * S("alignment")), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[1.0, 1.0], hspace=0.03)
axs = top.subplots(1, 4, width_ratios=[1.05, 1, 1, 1])
ax = axs[0]
for run in upd.run.unique():
    m, sd = run.split("_")
    u = upd[upd.run == run]
    ax.plot(u.scored_tokens / 1e3, u.kl_per_token.rolling(16, min_periods=1).mean(), "-" if int(sd) == SEEDS[0] else "--",
            color=KC3["off-policy" if m == "off" else "on-policy"], label=f"{m} {sd}", lw=0.9)
ax.set_xlabel("teacher-scored tokens (k)"); ax.set_ylabel(L("KL per token (nats)", "KL / token (nats)")); ax.set_ylim(0, L(0.42, 0.52))
ax.legend(fontsize=5.6, handlelength=1.4, ncol=2, loc="upper center", columnspacing=0.6); title(ax, "a", "training loss")
for ax, (col, lab), letter in zip(axs[1:], (("kl_forward", "forward KL(p || q)"), ("kl_reverse", "reverse KL(q || p)"), ("tv", "total variation")), "bcd"):
    d = abm[abm.range == "1-64"]
    for k, kind in enumerate(KC3):
        x = d[d.kind == kind].set_index("bank").reindex(BANKS)
        ax.errorbar(np.arange(len(BANKS)) + (k - 1) * 0.22, x[col], yerr=x[f"{col}_seed_halfrange"], fmt=MK[k], color=KC3[kind], ms=3, capsize=1,
                    elinewidth=0.7, **RING, label=kind)
    ax.set_xticks(range(len(BANKS))); ax.set_xticklabels([b.replace("\n", " ") for b in BLAB], fontsize=5.6, rotation=40, ha="right",
                                                          rotation_mode="anchor"); ax.grid(axis="x", visible=False)
    for xv in (2.5,):
        ax.axvline(xv, color=AXIS, lw=0.6)
    title(ax, letter, lab)
axs[1].set_ylabel(L("mean over positions 1-64", "mean, pos. 1-64"))

axs = bot.subplots(1, 4, width_ratios=[1, 1, 1, 1.05])
WL = {"math": "mathematics", "familiar": "familiar templates", "shifted": "held-out templates"}
bins = ["1-16", "17-32", "33-64", "65-192"]
t = abd[abd.bank == "teacher"]
for i, (w, wl) in enumerate(WL.items()):
    ax = axs[i]
    for k, kind in enumerate(KC3):
        g = t[(t.workload == w) & (t.kind == kind)].groupby("pos_bin").expected_acceptance.agg(["mean", "min", "max"]).reindex(bins).dropna()
        xs_ = [bins.index(b) + (k - 1) * 0.1 for b in g.index]
        ax.errorbar(xs_, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt=MK[k] + "-", color=KC3[kind], ms=3, capsize=1,
                    elinewidth=0.7, lw=0.9, **RING)
    n = t[(t.workload == w) & (t.draft == "original")].set_index("pos_bin").positions.reindex(bins).fillna(0).astype(int)
    ax.set_xticks(range(len(bins))); ax.set_xticklabels([f"{b}\nn={n[b]}" for b in bins], fontsize=5.4); ax.set_ylim(0.66, 1.0)
    ax.set_xlabel("response position"); title(ax, "efg"[i], WL[w])
    if i == 0:
        ax.set_ylabel(L("exp. acceptance, target bank", "exp. acceptance"))
        ax.legend(handles=[Line2D([], [], color=KC3[k_], marker=MK[j], ms=3, label=k_) for j, k_ in enumerate(KC3)], fontsize=5.6, loc="lower left")
ax = axs[3]
for r in evm.itertuples():
    ax.plot(r.expected_acceptance_target_bank, r.measured_acceptance, "o" if r.gamma == 2 else "s", color=KC3[r.kind], ms=3.2, **RING)
lo_ = min(evm.expected_acceptance_target_bank.min(), evm.measured_acceptance.min()) - 0.01
ax.plot([lo_, 0.92], [lo_, 0.92], color=AXIS, lw=0.8); ax.set_xlim(lo_, 0.92); ax.set_ylim(lo_, 0.92)
ax.set_xlabel("expected, 1 - TV"); ax.set_ylabel(L("measured, accepted / examined", "measured acceptance"))
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=3, label=r"$\gamma$=2"), Line2D([], [], marker="s", ls="", color=INK2, ms=3, label=r"$\gamma$=4")],
          fontsize=5.6, loc="upper left", handlelength=0.8)
title(ax, "h", "exp. vs measured")
save(fig, "t3_alignment")

# Table: distillation costs, seeds, and amortized break-even.
dc = pd.read_csv(T3 / "tables/distillation_costs.csv")
pc = pd.read_csv(T3 / "tables/parameter_counts.csv")
be = pd.read_csv(T3 / "tables/deployment_break_even.csv")
rows = []
for x in dc.itertuples():
    b = be[(be.draft == x.run) & (be.alternative == "speculation with the original draft")].set_index("gamma").break_even_requests
    bev = " / ".join("never" if pd.isna(b.get(g)) else f"{int(b.get(g)):,}" for g in (2, 4))
    rows.append(f"{x.method} & {x.seed} & {x.optimizer_updates} ({x.skipped_updates}) & {x.teacher_rollout_s:.0f} & {x.student_rollout_s:.0f} & {x.teacher_scoring_s:.0f} & "
                f"{x.student_update_s:.0f} & {x.merge_s:.1f} & {x.total_s:.0f} & {x.peak_gpu_mb / 1024:.1f} & {x.final_kl_per_token:.3f} & {bev} \\\\")
P = pc.set_index(pc.model.str.split().str[0]).parameters
write("t3_distill", r"""
\begin{tabular}{@{}lrrrrrrrrrrr@{}}
\toprule
 & & Updates & \multicolumn{6}{c}{Seconds} & Peak & Final & Break-even, req. \\
\cmidrule(lr){4-9}
Method & Seed & (skipped) & teach.\ roll. & stud.\ roll. & score & update & merge & total & GB & KL/tok & $\gamma$ 2 / 4 \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\multicolumn{12}{@{}l}{Parameters: target %.1fM, draft %.1fM, LoRA adapter %.2fM trainable (%.2f\%% of the draft).} \\
\bottomrule
\end{tabular}""" % (P["target"] / 1e6, P["draft"] / 1e6, P["LoRA"] / 1e6, 100 * P["LoRA"] / P["draft"]))

# Table: speculative decoding outcomes, gamma 2 and 4, against the adjacent target-only runs.
ss = pd.read_csv(T3 / "tables/speculative_summary.csv")
DN = lambda d: "original" if d == "original" else d.replace("_", " ")
rows = [f"target only & -- & -- & -- & -- & 1.00 & -- & {ss.target_only_tokens_per_s.mean():.1f} & {ss.target_only_latency_s.mean():.2f} & 1 & -- \\\\", r"\midrule"]
for x in ss.itertuples():
    rows.append(f"{DN(x.draft)} & {x.gamma} & {ci(x.accepted_per_examined, x.acc_ci_low, x.acc_ci_high, 3, False)} & {x.accepted_per_proposed:.3f} & "
                f"{x.mean_accepted_prefix_per_verification:.2f} & {x.target_passes_per_token:.3f} & {x.draft_passes_per_token:.2f} & {x.tokens_per_s:.1f} & "
                f"{x.latency_s:.2f} & {ci(x.speedup_decode, x.speedup_ci_low, x.speedup_ci_high, 3, False)} & {x.peak_gpu_mb / 1024:.2f} \\\\")
    if x.gamma == 4 and x.draft != ss.draft.iloc[-1]:
        rows.append(r"\addlinespace[0.5pt]")
write("t3_spec", r"""
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & & Accepted / examined & Acc.\ / & Accepted & \multicolumn{2}{c}{Passes per token} & & Latency & Decode speedup & Peak \\
\cmidrule(lr){6-7}
Draft & $\gamma$ & [95\% CI] & proposed & per verif. & target & draft & Tok/s & (s) & [95\% CI] & GB \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# Figure: per-round time, measured against predicted speedup, paired differences from the original draft.
rt = pd.read_csv(T3 / "tables/round_time_decomposition.csv")
sm = pd.read_csv(T3 / "tables/speedup_model.csv")
fig = plt.figure(figsize=(W, 1.66 * S("speed")), layout="constrained")
axs = fig.subplots(1, 4, width_ratios=[1.35, 1.1, 0.95, 0.95])
ax = axs[0]
y = np.arange(len(rt))[::-1]
left = np.zeros(len(rt))
for k, (col, lab) in enumerate((("draft_ms_per_round", "draft"), ("target_verify_ms_per_round", "verify"),
                                ("accept_residual_ms_per_round", "accept/residual"), ("cache_ms_per_round", "cache + host"))):
    v = rt[col] + (rt.host_overhead_ms_per_round if col == "cache_ms_per_round" else 0)
    ax.barh(y, v, left=left, color=COL[k], height=0.72, edgecolor="white", linewidth=0.5, label=lab)
    if k < 2:
        ax.text(left[0] + v.iloc[0] / 2, y[0], lab, ha="center", va="center", fontsize=5.4, color="white")
    left += v.values
small = rt.accept_residual_ms_per_round + rt.cache_ms_per_round + rt.host_overhead_ms_per_round
for i_, (yi, sv, lv) in enumerate(zip(y, small, left)):
    ax.text(lv + 3, yi, f"+{sv:.1f} ms" + (" accept, cache, host" if i_ == 0 else ""), va="center", fontsize=5.0, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([f"{DN(r.draft)}, $\\gamma$={r.gamma}" for r in rt.itertuples()], fontsize=5.6)
ax.set_xlabel("ms per round (one target pass)"); ax.grid(axis="y", visible=False)
ax.axvline(rt.target_only_step_ms.mean(), color=INK2, ls=":", lw=0.8)
ax.text(rt.target_only_step_ms.mean() + 3, -0.85, "target-only step", fontsize=5.0, color=INK2, ha="left", va="center")
ax.set_xlim(0, left.max() * 1.75); ax.set_ylim(-1.15, len(rt) - 0.4)
title(ax, "a", "time per round")
ax = axs[1]
al = np.linspace(0.6, 1, 81)
pred = lambda a, g, c, v: (1 + sum(a ** j for j in range(1, g + 1))) / (g * c + v)
for g, ls in ((2, "-"), (4, "--")):
    m = sm[sm.gamma == g].iloc[0]
    ax.plot(al, pred(al, g, m.c_isolated, m.v_isolated), ls, color=INK2, lw=0.9, label=f"model, $\\gamma$={g}")
    if not pd.isna(m.break_even_alpha):
        ax.plot(m.break_even_alpha, 1, "|", color=INK2, ms=6)
for r in sm.itertuples():
    ax.plot(r.alpha, r.measured_speedup_decode, "o" if r.gamma == 2 else "s", color=KC3[r.kind], ms=3.2, **RING)
ax.axhline(1, color=AXIS, lw=0.7); ax.set_xlim(0.6, 1.0)
ax.set_xlabel(r"acceptance $\alpha$"); ax.set_ylabel("speedup vs target-only")
ax.legend(fontsize=5.6, loc="upper left", handlelength=1.4); title(ax, "b", "measured vs model")
pairs = bt3[bt3.comparison.str.endswith("minus original") & bt3.scope.str.startswith("primary")]
lab_ = lambda c, sc: f"{c.split(' minus')[0].replace('_', ' ')}, $\\gamma$={sc.split()[-1]}"
for ax, (q, xl), letter in zip(axs[2:], (("decode throughput ratio to target-only", "$\\Delta$ speedup"), ("accepted / examined proposals", r"$\Delta\alpha$")), "cd"):
    d = pairs[pairs.quantity == q].reset_index(drop=True)
    d = d.assign(g=d.scope.str.split().str[-1].astype(int), k=d.comparison.str.split("_").str[0]).sort_values(["g", "comparison"]).reset_index(drop=True)
    yy = np.arange(len(d))[::-1]
    for yi, r in zip(yy, d.itertuples()):
        kind = "off-policy" if r.k == "off" else "on-policy"
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=KC3[kind], lw=1.0)
        ax.plot(r.estimate, yi, "o" if r.g == 2 else "s", color=KC3[kind], ms=3.2, **RING)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(yy); ax.set_yticklabels([lab_(r.comparison, r.scope) for r in d.itertuples()] if letter == "c" else [], fontsize=5.6)
    ax.set_xlabel("draft $-$ original"); ax.grid(axis="y", visible=False); title(ax, letter, xl)
save(fig, "t3_speed")

# Table: standalone answer quality, truncation in the speed benchmark, merged versus unmerged adapter.
sa = pd.read_csv(T3 / "tables/standalone_accuracy.csv")
eo = pd.read_csv(T3 / "tables/eos_truncation.csv")
mu = pd.read_csv(T3 / "tables/merged_vs_unmerged.csv")
rows = []
for mdl in ["target"] + list(ss.draft.unique()):
    cells = []
    for w in ("math", "familiar", "shifted"):
        x = sa[(sa.model == mdl) & (sa.workload == w)].iloc[0]
        cells.append(f"{100 * x.accuracy:.1f} / {100 * x.truncated:.0f}")
    rows.append(f"{DN(mdl)} & " + " & ".join(cells) + r" \\")
nresp = {w: int(sa[(sa.model == "target") & (sa.workload == w)].responses.iloc[0]) for w in ("math", "familiar", "shifted")}
write("t3_quality", r"""
\begin{tabular}{@{}lrrr@{}}
\toprule
 & Math & Familiar & Held-out \\
Model & ($n{=}%d$) & ($n{=}%d$) & ($n{=}%d$) \\
\midrule
""" % (nresp["math"], nresp["familiar"], nresp["shifted"]) + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
e = eo[eo.evaluation.str.startswith("speed")]
rows = []
for w in ("math", "familiar", "shifted"):
    g = e[e.workload == w].set_index("path").truncated_at_cap
    rows.append(f"{ {'math': 'math', 'familiar': 'familiar', 'shifted': 'held-out'}[w]} & {100 * g['target-only']:.1f} & {100 * g['speculative gamma 2']:.1f} & {100 * g['speculative gamma 4']:.1f} \\\\")
write("t3_eos", r"""
\begin{tabular}{@{}lrrr@{}}
\toprule
Cut at 64 tok.\ (\%) & target & $\gamma{=}2$ & $\gamma{=}4$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
m0 = mu.iloc[0]
rows = [f"{x.execution} & {x.draft_pass_ms:.1f} & {x.tokens_per_s:.1f} & {x.accepted_per_examined:.3f} \\\\" for x in mu.itertuples()]
write("t3_merge", r"""
\begin{tabular}{@{}lrrr@{}}
\toprule
%s, $\gamma{=}%d$ & draft ms & tok/s & $\alpha$ \\
\midrule
""" % (DN(m0.draft), m0.gamma) + "\n".join(rows) + r"""
\midrule
\multicolumn{4}{@{}l}{max $|\Delta$logit$|$ %.3f, max TV %.4f} \\
\bottomrule
\end{tabular}""" % (m0.max_abs_logit_diff, m0.max_tv))

# Matched-prompt continuations: one in the main text, the full fixed selection in the appendix.
mc = json.load(open(T3 / "matched_continuations.json"))

def cont_rows(case, n=118):
    out = [r"\multicolumn{4}{@{}p{\linewidth}@{}}{\textbf{%s} (%s, gold %s): %s} \\" % (case["prompt_id"], case["workload"], tex(case["gold"]), tex(short(case["prompt"], 150)))]
    rank = lambda p: (p != "target-only", "original" not in p, p.split("_")[-1].split(",")[0], p)
    for c in sorted(case["continuations"], key=lambda c: rank(c["path"])):
        p = "target only" if c["path"] == "target-only" else c["path"].replace("speculative, draft ", "").replace("_", " ").replace(", gamma 4", "")
        a = "--" if c["path"] == "target-only" else f"{c['accepted']}/{c['examined']}"
        txt = re.sub(r"<\|(im_end|endoftext)\|>", "[EOS]", c["text"])
        out.append(f"{p} & {a} & {c['target_passes']} & {tex(short(txt, n))} \\\\")
    return out

HDR = r"""\begin{tabular}{@{}lrrp{0.68\linewidth}@{}}
\toprule
Path ($\gamma{=}4$) & Acc./exam. & Target passes & Continuation (first characters of 64 tokens or until EOS) \\"""
write("t3_continuation", HDR + "\n\\midrule\n" + "\n".join(cont_rows(mc["cases"][0], 95)) + "\n\\bottomrule\n\\end{tabular}")
write("t3_continuations_all", HDR + "\n" + "\n".join(sum([[r"\midrule"] + cont_rows(c) for c in mc["cases"]], [])) + "\n\\bottomrule\n\\end{tabular}")
write("t3_checks", r"""
\begin{tabular}{@{}p{0.62\linewidth}p{0.27\linewidth}l@{}}
\toprule
Check & Value & Passed \\
\midrule
""" + "\n".join(f"{tex(x.check)} & {tex(x.value)} & {'yes' if x.passed else 'no'} \\\\" for x in chk.itertuples()) + r"""
\bottomrule
\end{tabular}""")
print("all assets written:", len(list(FIG.glob('*.pdf'))), "figures,", len(list(TAB.glob('*.tex'))), "tables")
