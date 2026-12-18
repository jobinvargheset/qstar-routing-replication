"""Every number quoted in the paper, computed from results/run.
Writes results/numbers.json and prints a readable summary. Needs numpy, pandas and scipy."""
import json, pathlib, numpy as np, pandas as pd
from scipy import stats

H = pathlib.Path(__file__).resolve().parents[1]
R = H / "results" / "run"
N = {}

# QSTAR v2 (arXiv:2607.21411v2), Tables 1 and 2, as printed (5 seeds, Fashion-MNIST).
QSTAR_T1 = {"QS-Linear": (80.8, 0.8), "QS-MLP8": (80.0, 1.1), "KetGPT-160": (80.2, 1.2), "KetGPT-180": (76.7, 2.0)}
QSTAR_T2 = {  # tau: (routed MLP, routed 160, low MLP, low 160, full classical, full 160)
    0.7: (34.9, 36.12, 53.97, 60.28, 80.02, 81.78),
    0.8: (50.4, 50.88, 61.70, 67.08, 79.10, 81.42),
    0.9: (67.9, 66.34, 69.03, 72.76, 78.64, 81.44)}
N["qstar_t1"] = QSTAR_T1
N["qstar_gain_low"] = {t: round(v[3] - v[2], 2) for t, v in QSTAR_T2.items()}
N["qstar_gain_full"] = {t: round(v[5] - v[4], 2) for t, v in QSTAR_T2.items()}

# Primary tests
p = pd.read_csv(R / "primary_tests.csv")
N["primary"] = p.to_dict("records")

# Fidelity: QS heads, test accuracy on 10,000 and on the first 1,000 images
qm = pd.read_csv(R / "qs_models.csv")
N["qs_heads"] = {m: dict(mean=round(g.test_acc.mean(), 2), sd=round(g.test_acc.std(), 2), n=len(g))
                 for m, g in qm[qm.model.isin(["QS-Linear", "QS-MLP8", "KetGPT-160", "KetGPT-180", "KetGPT-22", "KetGPT-442", "KetGPT-160-shottrain"])].groupby("model")}
N["qs_heads_exact"] = {m: round(g.test_acc_exact.mean(), 2) for m, g in qm.groupby("model") if g.test_acc_exact.notna().any()}
N["qs_params"] = {m: int(g.trainable_params.iloc[0]) for m, g in qm.groupby("model")}
lin = qm[qm.model == "QS-Linear"].set_index("seed").test_acc
k160 = qm[qm.model == "KetGPT-160"].set_index("seed").test_acc
mlp = qm[qm.model == "QS-MLP8"].set_index("seed").test_acc
for name, a, b in [("160_vs_linear", k160, lin), ("160_vs_mlp", k160, mlp), ("linear_vs_mlp", lin, mlp)]:
    d = (a - b).dropna(); t = stats.ttest_rel(a[d.index], b[d.index])
    ci = stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    N[f"heads_{name}"] = dict(mean=round(d.mean(), 2), lo=round(ci[0], 2), hi=round(ci[1], 2), p=round(t.pvalue, 4), wins=int((d > 0).sum()))

# Routing tables (all 10,000 and first 1,000)
qr = pd.read_csv(R / "qs_routing.csv")
agg = qr.groupby(["subset", "fallback", "tau"])[["routed_pct", "low_acc", "full_acc"]].agg(["mean", "std"]).round(2)
N["routing"] = {f"{s}|{f}|{t}": {c: list(agg.loc[(s, f, t), c]) for c in ["routed_pct", "low_acc", "full_acc"]} for s, f, t in agg.index}
# paired differences on the first 1,000 images (QSTAR's test subset) and on all 10,000
for sub in ["first1000", "all10000"]:
    out = {}
    for tau in [0.7, 0.8, 0.9]:
        a = qr[(qr.subset == sub) & (qr.fallback == "KetGPT-160@100") & (qr.tau == tau)].set_index("seed")
        b = qr[(qr.subset == sub) & (qr.fallback == "QS-MLP8") & (qr.tau == tau)].set_index("seed")
        for q in ["low_acc", "full_acc"]:
            d = a[q] - b[q]; ci = stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
            out[f"{q}|{tau}"] = dict(mean=round(d.mean(), 2), lo=round(ci[0], 2), hi=round(ci[1], 2), p=round(stats.ttest_rel(a[q], b[q]).pvalue, 4),
                                     pos=int((d > 0).sum()), per_seed=[round(x, 2) for x in d.values])
    N[f"diff_{sub}"] = out

# Does the 95 % CI exclude QSTAR's reported gain?
N["ci_excludes_qstar"] = {}
for r in N["primary"][:6]:
    tau = float(r["test"].split("tau=")[1]); q = r["quantity"]
    g = N["qstar_gain_low"][tau] if q == "low_acc" else N["qstar_gain_full"][tau]
    N["ci_excludes_qstar"][r["id"]] = dict(qstar=g, ci_hi=round(r["ci_hi"], 2), excludes=bool(r["ci_hi"] < g))

# Pool selection
pool = qm[qm.selected_val == 1] if "selected_val" in qm else None
N["valsel_ids"] = qm[qm.selected_val == True].groupby("seed").ket_id.first().astype(int).to_dict() if qm.selected_val.notna().any() else {}
N["pool_val_rank"] = {int(c): round(g.val_acc.mean(), 2) for c, g in qm[qm.ket_id.notna()].groupby("ket_id")}

# McNemar per seed (#160 vs MLP8, whole classifier), with direction
mc = pd.read_csv(R / "secondary_tests.csv")
m1 = mc[(mc.a == "qs|KetGPT-160@100") & (mc.b == "qs|QS-MLP8")]
N["mcnemar_160_mlp"] = dict(sig_160_better=int(((m1.p < 0.05) & (m1.a_only_correct > m1.b_only_correct)).sum()),
                            sig_mlp_better=int(((m1.p < 0.05) & (m1.a_only_correct < m1.b_only_correct)).sum()), n=len(m1))
m2 = mc[(mc.a == "qs|KetGPT-160@100") & (mc.b == "qs|QS-Linear")]
N["mcnemar_160_linear"] = dict(sig_160_better=int(((m2.p < 0.05) & (m2.a_only_correct > m2.b_only_correct)).sum()),
                               sig_linear_better=int(((m2.p < 0.05) & (m2.a_only_correct < m2.b_only_correct)).sum()), n=len(m2))

# Original-notebook arm
mo = pd.read_csv(R / "models.csv")
fam = mo.copy(); fam["group"] = fam.model.str.replace(r"-\d+$", "", regex=True)
N["orig_models"] = {g: dict(mean=round(x.test_acc.mean(), 2), sd=round(x.test_acc.std(), 2), min=round(x.test_acc.min(), 2), max=round(x.test_acc.max(), 2))
                    for g, x in fam.groupby("group")}
N["secondary_arm"] = pd.read_csv(R / "secondary_arm_tests.csv").to_dict("records")
cal = pd.read_csv(R / "calibration.csv"); N["calibration"] = cal.describe().round(4).to_dict()
sh = pd.read_csv(R / "shots.csv"); N["shots"] = sh[sh.shots > 0].groupby("shots").apply(lambda g: round((g.acc - g.exact_acc).mean(), 2)).to_dict()
ab = pd.read_csv(R / "antsbees.csv"); N["antsbees"] = ab.groupby("model").acc.agg(["mean", "std"]).round(2).to_dict("index")
gc = pd.read_csv(R / "gradcam.csv")
lo, hi = gc[gc.group == "routed_low_conf"], gc[gc.group == "kept_high_conf"]
N["gradcam"] = {c: dict(low=round(lo[c].median(), 3), high=round(hi[c].median(), 3), p=float(stats.mannwhitneyu(lo[c], hi[c]).pvalue)) for c in ["cam_top10_share", "cam_entropy"]}
sp = pd.read_csv(R / "shap.csv"); N["shap_dead"] = sp[sp.setting == "own"].groupby("model").dead_unit.mean().round(3).to_dict()

json.dump(N, open(H / "results" / "numbers.json", "w"), indent=1, default=float)
for k in ["qstar_gain_low", "qstar_gain_full", "qs_heads", "heads_160_vs_linear", "heads_160_vs_mlp", "heads_linear_vs_mlp", "ci_excludes_qstar",
          "valsel_ids", "pool_val_rank", "mcnemar_160_mlp", "mcnemar_160_linear", "shots", "antsbees", "gradcam", "shap_dead"]:
    print(k, "=", N[k])
print("first1000:", {k: (v["mean"], v["lo"], v["hi"], v["p"]) for k, v in N["diff_first1000"].items()})
print("all10000:", {k: (v["mean"], v["pos"]) for k, v in N["diff_all10000"].items()})
