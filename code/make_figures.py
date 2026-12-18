"""Figures 1-9 of the paper, saved to figures/ as 600 dpi PNG and vector PDF. Run code/analysis.py first.
Colours: Okabe-Ito (colour-blind safe); every series also differs by marker or hatch. No titles inside figures (QIP rule)."""
import json, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

H = pathlib.Path(__file__).resolve().parents[1]; F = H / "figures"; F.mkdir(exist_ok=True)
R = H / "results" / "run"
N = json.load(open(H / "results" / "numbers.json"))
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "savefig.dpi": 600, "pdf.fonttype": 42})
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", grey="#7f7f7f", black="#000000")
INK = "#222222"; MUTED = "#666666"
def save(fig, n):
    for ext in ["png", "pdf"]: fig.savefig(F / f"Fig{n}.{ext}", bbox_inches="tight")
    plt.close(fig); print("Fig", n)
def lab(ax, s, x=-0.12, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# ---------- Fig 1: pipeline ----------
def box(ax, x, y, w, h, t, fc, ec=INK, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else None, linespacing=1.25)
def arr(ax, a, b, t=None, ls="-", c=INK):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=c, linestyle=ls, mutation_scale=9))
    if t: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, t, ha="center", va="bottom", fontsize=6.8, color=MUTED)
fig, ax = plt.subplots(figsize=(7.1, 3.0)); ax.set_xlim(0, 14.6); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.15, 2.4, 1.6, 1.2, "Fashion-\nMNIST image\n224×224×3", "#eeeeee", fs=7)
box(ax, 2.2, 2.4, 1.9, 1.2, "ResNet18\n(ImageNet,\nfrozen)\n→ 512-d", "#dfe9f3")
box(ax, 4.6, 2.4, 1.9, 1.2, "Compressor\nLinear(512→8)\n+ tanh  →  h", "#dfe9f3")
box(ax, 7.1, 3.9, 2.6, 1.2, "Primary head\nLinear(8→10)\nc = max softmax", "#fde9c8")
box(ax, 10.5, 3.9, 3.9, 1.2, "c ≥ τ : keep primary label\n(τ = 0.70, 0.80, 0.90)", "#f2f2f2")
box(ax, 7.1, 0.5, 3.0, 1.9, "Fallback (c < τ)\nmatched MLP\n(8→8, tanh, →10)\nor KetGPT head", "#d9f0e6")
box(ax, 10.9, 0.15, 3.5, 2.6, "KetGPT head\n1. RY(hᵢ) on qubit i (i = 0…7)\n2. stored circuit, trainable\n   u2/rx/ry/rz/u1 gates\n3. $\\langle Z_i\\rangle$, 100 shots\n4. Linear(8→10)", "#d9f0e6", fs=7)
arr(ax, (1.7, 3.0), (2.2, 3.0)); arr(ax, (4.1, 3.0), (4.6, 3.0)); arr(ax, (6.5, 3.2), (7.1, 4.3)); arr(ax, (6.5, 2.8), (7.1, 1.6))
arr(ax, (9.7, 4.5), (10.5, 4.5)); arr(ax, (8.6, 3.9), (8.6, 2.4), "c < τ"); arr(ax, (10.1, 1.45), (10.9, 1.45))
ax.text(7.1, 5.55, "Each seed: 4,250 train / 750 validation images; test on all 10,000 test images (and on the first 1,000, as QSTAR)", fontsize=7, color=MUTED)
save(fig, 1)

# ---------- Fig 2: circuits ----------
K = json.load(open(R / "ketgpt_circuits.json"))["circuits"]
fig = plt.figure(figsize=(7.1, 4.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.35, 1], hspace=0.45, wspace=0.3)
ax = fig.add_subplot(gs[0, :]); lab(ax, "a", x=-0.02)
ax.set_xlim(-0.6, 6.4); ax.set_ylim(-0.7, 7.7); ax.invert_yaxis(); ax.axis("off")
cols = {q: 1.6 for q in range(8)}
for q in range(8):
    ax.plot([-0.2, 6.0], [q, q], color=INK, lw=0.6, zorder=0); ax.text(-0.45, q, f"q{q}", va="center", ha="right", fontsize=7)
    ax.add_patch(Rectangle((0.15, q - 0.32), 0.9, 0.64, fc="#fde9c8", ec=INK, lw=0.6)); ax.text(0.6, q, f"RY(h{q})", ha="center", va="center", fontsize=6.3)
    ax.add_patch(Rectangle((5.0, q - 0.32), 0.7, 0.64, fc="#eeeeee", ec=INK, lw=0.6)); ax.text(5.35, q, r"$\langle Z\rangle$", ha="center", va="center", fontsize=6.5)
for op in K["160"]["ser"]:
    q = op["wires"][0]; x = cols[q]; tr = op["kind"] == "train"
    ax.add_patch(Rectangle((x, q - 0.32), 0.95, 0.64, fc="#d9f0e6" if tr else "white", ec=INK if tr else "#999999", lw=0.6, hatch=None if tr else "////"))
    ax.text(x + 0.475, q, "U2(φ,δ)" if tr else "H", ha="center", va="center", fontsize=6.3, bbox=None if tr else dict(fc="white", ec="none", pad=0.6)); cols[q] += 1.2
ax.text(6.05, 3.5, "no two-qubit\ngate: each $\\langle Z_i\\rangle$\ndepends on hᵢ only", fontsize=7, va="center", color=MUTED)
ax2 = fig.add_subplot(gs[1, 0]); lab(ax2, "b")
x = np.linspace(-1, 1, 400); rng = np.random.default_rng(3)
ax2.plot(x, x, color=MUTED, lw=0.8, ls=":", label="identity, y = h")
ax2.plot(x, np.sin(x), color=OI["blue"], lw=1.6, label="H only: sin h (q2, q4, q7)")
for i, d in enumerate(rng.uniform(0, 2 * np.pi, 3)):
    ax2.plot(x, -np.cos(d) * np.sin(x), color=OI["green"], lw=1.0, ls="--", label="U2 only: −cos δ · sin h" if i == 0 else None)
p0, d0 = 1.0, 2.2; ax2.plot(x, np.cos(p0) * np.cos(x) - np.sin(p0) * np.sin(d0) * np.sin(x), color=OI["red"], lw=1.2, ls="-.", label="U2 then H (q0)")
ax2.set_xlabel("bottleneck value h (tanh output)"); ax2.set_ylabel(r"$\langle Z\rangle$ (exact)"); ax2.legend(fontsize=6, loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9); ax2.set_ylim(-1.05, 1.05)
ax3 = fig.add_subplot(gs[1, 1]); lab(ax3, "c")
ids = ["160", "442", "180", "22"]; cats = ["trainable 1-qubit", "fixed 1-qubit", "2-qubit"]
vals = {c: [] for c in cats}
for i in ids:
    s = K[i]["ser"]; vals["trainable 1-qubit"].append(sum(o["kind"] == "train" for o in s))
    vals["2-qubit"].append(sum(len(o["wires"]) > 1 for o in s)); vals["fixed 1-qubit"].append(len(s) - vals["trainable 1-qubit"][-1] - vals["2-qubit"][-1])
left = np.zeros(4)
for c, col, h in zip(cats, [OI["green"], "#bbbbbb", OI["purple"]], [None, "////", None]):
    ax3.barh(range(4), vals[c], left=left, color=col, edgecolor="white", lw=0.8, hatch=h, label=c, height=0.62); left += vals[c]
for j, i in enumerate(ids): ax3.text(left[j] + 2, j, f"{K[i]['p']} params", va="center", fontsize=6.5, color=MUTED)
ax3.set_yticks(range(4), [f"#{i}" for i in ids]); ax3.set_xlabel("gates"); ax3.set_xlim(0, 160); ax3.legend(fontsize=6.3, loc="lower right")
save(fig, 2)

# ---------- Fig 3: forest plot of the 9 primary tests ----------
P = pd.DataFrame(N["primary"])
fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.6))
for ax, rows, marg, title, qs in [(axs[0], ["P1", "P2", "P3", "P7", "P8", "P9"], 2.0, "low-confidence accuracy", N["qstar_gain_low"]),
                                   (axs[1], ["P4", "P5", "P6"], 1.0, "full-system accuracy", N["qstar_gain_full"])]:
    sub = P.set_index("id").loc[rows]; y = np.arange(len(rows))[::-1]
    ax.axvspan(-marg, marg, color="#eeeeee", zorder=0); ax.axvline(0, color=MUTED, lw=0.6)
    for yy, (i, r) in zip(y, sub.iterrows()):
        tau = float(r.test.split("tau=")[1]); vs = "valsel" in r.test
        c = OI["purple"] if vs else OI["blue"]
        ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=c, lw=1.4); ax.plot(r.mean_diff, yy, "s" if vs else "o", color=c, ms=5)
        if not vs: ax.plot(qs[str(tau)] if str(tau) in qs else qs[tau], yy, marker="D", mfc="white", mec=OI["red"], ms=5.5, mew=1.2)
        ax.text(1.02, (yy + 0.5) / len(rows), f"{i}\np_Holm {r.p_holm:.2f}", transform=ax.transAxes, va="center", fontsize=6, color=MUTED, ha="left")
    ax.set_yticks(y, [f"{'valsel' if 'valsel' in t else '#160'}, τ = {t.split('tau=')[1]}" for t in sub.test]); ax.set_xlabel(f"difference in {title} (pp)")
    ax.set_xlim(-3.5, 7.0) if marg == 2 else ax.set_xlim(-1.5, 3.2); ax.set_ylim(-0.5, len(rows) - 0.5)
lab(axs[0], "a", x=-0.3); lab(axs[1], "b", x=-0.3)
from matplotlib.lines import Line2D
axs[1].legend(handles=[Line2D([], [], color=OI["blue"], marker="o", lw=1.4, label="#160, this study (95 % CI)"),
                       Line2D([], [], color=OI["purple"], marker="s", lw=1.4, label="validation-selected, this study"),
                       Line2D([], [], color=OI["red"], marker="D", mfc="white", lw=0, label="gain reported by QSTAR v2"),
                       Rectangle((0, 0), 1, 1, fc="#eeeeee", label="equivalence margin")], fontsize=6.3, loc="upper right", bbox_to_anchor=(1.02, 1.32))
save(fig, 3)

# ---------- Fig 4: per-seed paired values ----------
qr = pd.read_csv(R / "qs_routing.csv"); qr = qr[qr.subset == "all10000"]
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True)
for ax, tau, l in zip(axs, [0.7, 0.8, 0.9], "abc"):
    a = qr[(qr.fallback == "QS-MLP8") & (qr.tau == tau)].set_index("seed").low_acc
    b = qr[(qr.fallback == "KetGPT-160@100") & (qr.tau == tau)].set_index("seed").low_acc
    for s in a.index:
        up = b[s] > a[s]; ax.plot([0, 1], [a[s], b[s]], color=OI["blue"] if up else OI["orange"], lw=0.9, ls="-" if up else "--", marker="o", ms=3)
    ax.plot([-0.15], [a.mean()], marker=">", color=INK, ms=6); ax.plot([1.15], [b.mean()], marker="<", color=INK, ms=6)
    ax.set_xticks([0, 1], ["matched MLP", "KetGPT #160"]); ax.set_xlim(-0.35, 1.35); ax.set_title(f"τ = {tau:.2f}  ({int((b > a).sum())}/10 seeds higher)", fontsize=7.5); lab(ax, l)
axs[0].set_ylabel("accuracy on routed images (%)")
axs[2].legend(handles=[Line2D([], [], color=OI["blue"], lw=0.9, marker="o", ms=3, label="#160 higher"), Line2D([], [], color=OI["orange"], lw=0.9, ls="--", marker="o", ms=3, label="MLP higher"),
                       Line2D([], [], color=INK, marker=">", lw=0, label="mean")], fontsize=6.3, loc="lower right")
save(fig, 4)

# ---------- Fig 5: 3D bars, seed x tau x difference ----------
fig = plt.figure(figsize=(6.0, 4.0)); ax = fig.add_subplot(111, projection="3d")
D = N["diff_all10000"]
for j, tau in enumerate([0.7, 0.8, 0.9]):
    d = np.array(D[f"low_acc|{tau}"]["per_seed"])
    for s, v in enumerate(d):
        ax.bar3d(s, 1.5 * j, min(v, 0), 0.5, 0.4, abs(v), color=OI["blue"] if v > 0 else OI["orange"], alpha=0.85, edgecolor="white", lw=0.3, shade=True)
xx, yy = np.meshgrid([0, 10], [0, 3.6]); ax.plot_surface(xx, yy, np.zeros_like(xx) + 0.0, alpha=0.08, color="grey")
for j, tau in enumerate([0.7, 0.8, 0.9]):
    g = N["qstar_gain_low"][str(tau)]; ax.plot([0, 10], [1.5 * j + 0.2, 1.5 * j + 0.2], [g, g], color=OI["red"], lw=1.4, ls="--", zorder=10)
ax.set_xlabel("seed", labelpad=2); ax.set_ylabel("τ", labelpad=2); ax.set_zlabel("#160 − MLP, routed accuracy (pp)", labelpad=4)
ax.set_xticks(np.arange(10) + 0.25, range(10)); ax.set_yticks([0.2, 1.7, 3.2], ["0.70", "0.80", "0.90"]); ax.view_init(18, -62)
ax.text2D(0.02, 0.92, "dashed red: QSTAR v2 reported gain", transform=ax.transAxes, fontsize=7, color=OI["red"])
save(fig, 5)

# ---------- Fig 6: fidelity (head accuracy) and test-subset effect ----------
qm = pd.read_csv(R / "qs_models.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.35))
ax = axs[0]; heads = ["QS-Linear", "QS-MLP8", "KetGPT-160", "KetGPT-180", "KetGPT-22", "KetGPT-442"]; lbl = ["Linear", "MLP-8", "#160", "#180", "#22", "#442"]
for i, h in enumerate(heads):
    v = qm[qm.model == h].test_acc.values; ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=9, color=OI["blue"], alpha=0.75, lw=0)
    ax.errorbar(i + 0.28, v.mean(), v.std(ddof=1), fmt="o", color=OI["blue"], ms=4, capsize=2, lw=1)
    if h in N["qstar_t1"]: m, s = N["qstar_t1"][h]; ax.errorbar(i - 0.3, m, s, fmt="D", mfc="white", mec=OI["red"], color=OI["red"], ms=4, capsize=2, lw=1)
ax.set_xticks(range(6), lbl); ax.set_ylabel("test accuracy (%)"); lab(ax, "a")
ax.legend(handles=[Line2D([], [], color=OI["blue"], marker="o", lw=1, label="this study, 10 seeds, 10,000 images"), Line2D([], [], color=OI["red"], marker="D", mfc="white", lw=1, label="QSTAR v2 Table 1, 5 seeds")], fontsize=6.3, loc="lower left")
ax = axs[1]; taus = [0.7, 0.8, 0.9]
for sub, c, mk, off, nm in [("all10000", OI["blue"], "o", -0.012, "all 10,000 test images"), ("first1000", OI["green"], "s", 0.012, "first 1,000 (QSTAR's test set)")]:
    m = [N[f"diff_{sub}"][f"low_acc|{t}"]["mean"] for t in taus]; lo = [N[f"diff_{sub}"][f"low_acc|{t}"]["lo"] for t in taus]; hi = [N[f"diff_{sub}"][f"low_acc|{t}"]["hi"] for t in taus]
    ax.errorbar(np.array(taus) + off, m, [np.subtract(m, lo), np.subtract(hi, m)], fmt=mk, color=c, ms=4, capsize=2, lw=1, label=nm)
ax.plot(taus, [N["qstar_gain_low"][str(t)] for t in taus], "D--", mfc="white", color=OI["red"], ms=4, lw=0.9, label="QSTAR v2 reported")
ax.axhline(0, color=MUTED, lw=0.6); ax.set_xticks(taus); ax.set_xlabel("τ"); ax.set_ylabel("#160 − MLP, routed accuracy (pp)"); ax.legend(fontsize=6.3, loc="upper right"); lab(ax, "b")
save(fig, 6)

# ---------- Fig 7: original-notebook arm ----------
mo = pd.read_csv(R / "models.csv"); mo["group"] = mo.model.str.replace(r"-\d+$", "", regex=True)
order = ["Linear", "MLP-16", "MLP-matched", "AutoQ-compact", "AutoQ-main"] + [f"QTL-q{q}-L{l}" for q in (4, 6, 8) for l in (1, 2, 4)]
order = [o for o in order if o in set(mo.group)]
fig, ax = plt.subplots(figsize=(7.1, 2.9))
for i, g in enumerate(order):
    v = mo[mo.group == g].test_acc.values; col = OI["orange"] if g in ("Linear", "MLP-16", "MLP-matched") else (OI["green"] if g.startswith("AutoQ") else OI["sky"])
    ax.boxplot([v], positions=[i], widths=0.55, showfliers=False, medianprops=dict(color=INK, lw=1), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=4, color=col, alpha=0.6, lw=0)
ax.set_xticks(range(len(order)), [o.replace("QTL-", "") for o in order], rotation=40, ha="right"); ax.set_ylabel("test accuracy (%)")
ax.legend(handles=[Line2D([], [], color=OI["orange"], marker="o", lw=0, label="classical heads"), Line2D([], [], color=OI["green"], marker="o", lw=0, label="random searched circuits (AutoQ)"),
                   Line2D([], [], color=OI["sky"], marker="o", lw=0, label="standard variational heads (qubits q, layers L)")], fontsize=6.3, loc="upper right")
save(fig, 7)

# ---------- Fig 8: shots and calibration ----------
sh = pd.read_csv(R / "shots.csv"); sh = sh[sh.shots > 0]; sh["d"] = sh.acc - sh.exact_acc
cal = pd.read_csv(R / "calibration.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(wspace=0.35))
g = sh.groupby("shots").d; ax = axs[0]
ax.errorbar(g.mean().index, g.mean().values, g.std().values, fmt="o-", color=OI["blue"], ms=4, capsize=2, lw=1); ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xscale("log"); ax.set_xlabel("shots per expectation value"); ax.set_ylabel("accuracy − exact accuracy (pp)"); lab(ax, "a")
ax = axs[1]
for s, r in cal.iterrows(): ax.plot([0, 1], [r.ece_raw * 100, r.ece_cal * 100], color=OI["grey"], lw=0.7, marker="o", ms=3)
ax.plot([0, 1], [cal.ece_raw.mean() * 100, cal.ece_cal.mean() * 100], color=OI["red"], lw=1.6, marker="D", ms=4, label="mean of 10 seeds")
ax.set_xticks([0, 1], ["raw softmax", "temperature-scaled"]); ax.set_xlim(-0.3, 1.3); ax.set_ylabel("ECE of the primary head (%)"); ax.legend(fontsize=6.3); lab(ax, "b")
save(fig, 8)

# ---------- Fig 9: Grad-CAM ----------
z = np.load(R / "gradcam_examples.npz"); gc = pd.read_csv(R / "gradcam.csv")
fig = plt.figure(figsize=(7.1, 3.4)); gs = fig.add_gridspec(2, 7, width_ratios=[1] * 6 + [1.6], wspace=0.08, hspace=0.12)
for r, key, nm in [(0, "low", "routed (low confidence)"), (1, "high", "kept (high confidence)")]:
    for c in range(6):
        ax = fig.add_subplot(gs[r, c]); img = z[f"{key}_img"][c]; cam = z[f"{key}_cam"][c].astype(float)
        ax.imshow(img, cmap="gray"); ax.imshow(cam, cmap="magma", alpha=0.45); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if c == 0: ax.set_ylabel(nm, fontsize=7); lab(ax, "a" if r == 0 else "b", x=0.0, y=1.03)
ax = fig.add_subplot(gs[:, 6]); lab(ax, "c", x=-0.35)
lo = gc[gc.group == "routed_low_conf"].cam_top10_share; hi = gc[gc.group == "kept_high_conf"].cam_top10_share
ax.boxplot([lo, hi], widths=0.5, showfliers=False, medianprops=dict(color=INK)); ax.set_xticks([1, 2], ["routed", "kept"])
for i, v in enumerate([lo, hi]): ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=4, color=[OI["orange"], OI["blue"]][i], alpha=0.6, lw=0)
ax.set_ylabel("Grad-CAM mass in top 10 % pixels"); ax.yaxis.set_label_position("right"); ax.yaxis.tick_right(); ax.spines["right"].set_visible(True); ax.spines["left"].set_visible(False)
save(fig, 9)
