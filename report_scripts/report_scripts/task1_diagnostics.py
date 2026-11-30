"""Task 1 diagnostics quoted in the report, recomputed from the saved results.
Usage: python task1_diagnostics.py <path to results/task1>   (needs numpy, pandas, scipy, torch)
Writes task1_diagnostics_*.csv next to this script's working directory and prints the summary numbers."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import stats

R = Path(sys.argv[1])
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "down"}
pd.set_option("display.width", 200)

# Per-projection layer-output error (same input, original vs compressed weights) and per-block hidden-state error.
P, B = [], []
for name in ["magnitude_25", "magnitude_50", "magnitude_75", "wanda_25", "wanda_50", "wanda_75", "owl_50", "owl_75", "wanda24_50"]:
    method, s = name.rsplit("_", 1)
    c = json.load(open(R / "conditions" / f"{name}.json"))["compress"]
    P += [dict(method=method, s=int(s), **p) for p in c["proj"]]
    B += [dict(method=method, s=int(s), block=b["block"], hidden_err=b["cum_err"]) for b in c["blocks"]]
P, B = pd.DataFrame(P), pd.DataFrame(B)
P.to_csv("task1_diagnostics_projections.csv", index=False); B.to_csv("task1_diagnostics_blocks.csv", index=False)

print("1. Layer-output error ||W'x - Wx||^2 / ||Wx||^2 over 196 projections; hidden-state error at the last block")
s1 = P.groupby(["method", "s"]).rel_out_err.agg(["mean", "median", "max"]).join(
    B[B.block == B.block.max()].set_index(["method", "s"]).hidden_err.rename("last_block_hidden_err"))
print(s1.round(4).to_string())
print(P[P.method.isin(["magnitude", "wanda"])].pivot_table(index="name", columns=["method", "s"], values="rel_out_err").reindex(PROJ).round(4).to_string())
r = P[P.method.isin(["magnitude", "wanda"])].pivot_table(index=["s", "block", "name"], columns="method", values="rel_out_err")
print("projections where Wanda error < magnitude error:", {s: f"{100 * (r.loc[s].wanda < r.loc[s].magnitude).mean():.0f}%" for s in (25, 50, 75)})

print("\n2. Outlier ratios (% of weights with Wanda score > M x the projection's mean), mean [min, max] over blocks")
sc = pd.read_csv(R / "tables" / "wanda_score_distributions.csv")
for M in (3, 5, 10):
    t = sc.groupby("name")[f"outlier_M{M}"].agg(["mean", "min", "max"]).reindex(PROJ) * 100
    print(f"  M={M}: " + "; ".join(f"{n[:-5]} {x['mean']:.2f} [{x['min']:.2f}, {x['max']:.2f}]" for n, x in t.iterrows()))
print("  highest (M=5):", ", ".join(f"block {x.block} {x['name'][:-5]} {100 * x.outlier_M5:.2f}%" for _, x in sc.nlargest(6, "outlier_M5").iterrows()))
print("  lowest (M=5):", ", ".join(f"block {x.block} {x['name'][:-5]} {100 * x.outlier_M5:.2f}%" for _, x in sc.nsmallest(6, "outlier_M5").iterrows()))
# Block-level (pooled) outlier ratio, normalized to [0, 1], recovered exactly from the OWL sparsities (no block hit a bound).
sel = pd.read_csv(R / "tables" / "p3_dev_selection.csv")
p3 = [x for x in json.load(open(R / "p3_selection.json")) if "M" in x]
per_block = 2 * P[(P.method == "wanda") & (P.s == 50)].zeroed.sum() / P.block.nunique()
nu = {}
for S in (0.5, 0.75):
    c = sel[sel.sparsity == S].sort_values("dev_nll").iloc[0]
    sp = np.array(next(x for x in p3 if x["sparsity"] == S and x["M"] == c.M and abs(x["lam"] - c.lam) < 1e-9)["zeros"]) / per_block
    assert 0.10 < sp.min() and sp.max() < 0.85
    nu[S] = (sp.max() - sp) / (sp.max() - sp.min())
    o = np.argsort(-nu[S])
    print(f"  block outlier ratio, M={int(c.M)}: highest blocks {o[:5].tolist()}, lowest {o[-5:][::-1].tolist()}; OWL sparsity {100 * sp.min():.1f}-{100 * sp.max():.1f}%")
print(f"  rank agreement of block ratios, M=10 vs M=5: Spearman {stats.spearmanr(nu[0.5], nu[0.75]).statistic:.2f}")
m = P.merge(sc[["block", "name", "outlier_M5"]], on=["block", "name"])
for meth in ("magnitude", "wanda"):
    for s in (50, 75):
        d = m[(m.method == meth) & (m.s == s)]
        within = np.mean([stats.spearmanr(g.outlier_M5, g.rel_out_err).statistic for _, g in d.groupby("name")])
        print(f"  {meth} {s}%: Spearman(outlier ratio, layer error) all projections {stats.spearmanr(d.outlier_M5, d.rel_out_err).statistic:+.2f}, "
              f"within each projection type {within:+.2f}")
for s, S in ((50, 0.5), (75, 0.75)):
    e_w = P[(P.method == "wanda") & (P.s == s)].groupby("block").rel_out_err.mean().values
    e_o = P[(P.method == "owl") & (P.s == s)].groupby("block").rel_out_err.mean().values
    hi = nu[S] >= np.median(nu[S])
    print(f"  {s}%: Spearman(block ratio, mean Wanda layer error) {stats.spearmanr(nu[S], e_w).statistic:+.2f}; mean layer error OWL vs Wanda: "
          f"high-outlier blocks {e_o[hi].mean():.4f} vs {e_w[hi].mean():.4f}, low-outlier blocks {e_o[~hi].mean():.4f} vs {e_w[~hi].mean():.4f}")

print("\n3. HellaSwag raw accuracy: columns hs_acc and hs_dacc_pp of tables/quality.csv; paired CIs in tables/bootstrap_ci.csv")

print("\n4. Magnitude vs Wanda masks (share of Wanda-pruned weights that magnitude pruning would also prune, same per-row counts)")
w = P[P.method == "wanda"]
print((100 * w.pivot_table(index="name", columns="s", values="mag_overlap").reindex(PROJ)).round(1).to_string())
print("  size-weighted:", {s: f"{100 * (g.mag_overlap * g.zeroed).sum() / g.zeroed.sum():.1f}%" for s, g in w.groupby("s")})
c24 = json.load(open(R / "conditions" / "wanda24_50.json"))["compress"]["proj"]
print(f"  2:4 vs unstructured Wanda: mask agreement {np.mean([p['mask_agree'] for p in c24]):.3f}, kept Wanda-score mass {np.mean([p['kept_score_ratio'] for p in c24]):.3f}")
N = torch.load(R / "dense_feature_norms.pt", map_location="cpu")
S_ = pd.DataFrame([dict(block=l, group=g, max_over_median=float(v.max() / v.median()), p99_over_median=float(np.percentile(v.float().numpy(), 99) / v.median()))
                   for l, d in N.items() for g, v in d.items()])
S_.to_csv("task1_diagnostics_feature_norms.csv", index=False)
for g, t in S_.groupby("group"):
    print(f"  input norm spread {g}: max/median {t.max_over_median.mean():.1f} [{t.max_over_median.min():.1f}, {t.max_over_median.max():.1f}], p99/median {t.p99_over_median.mean():.2f}")
mm = w.assign(group=w.name.map(GROUP)).merge(S_, on=["block", "group"])
print("  Spearman(p99/median input norm, overlap):", {s: round(stats.spearmanr(g.p99_over_median, g.mag_overlap).statistic, 2) for s, g in mm.groupby("s")})
