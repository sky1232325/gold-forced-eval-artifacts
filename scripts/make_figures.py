"""Vector figures v2: Fig1 = 1600 sub-pool scatter + binned means (n=63 hollow); Fig2 = per-seed lines + mean.
No embedded titles (captions live in LaTeX). PDF+SVG."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
REP = ROOT/"reports"
FIG = Path(r"E:\RouteB_experiment_summary\paper\figures"); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

pts = json.loads((REP/"pool"/"regret_points.json").read_text(encoding="utf-8"))
r = json.loads((REP/"pool"/"regret_report.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for flag, color, lab in [(True, "#c0392b", "sub-pools with paraphrase-MiniLM"), (False, "#2980b9", "sub-pools without MiniLM")]:
    xs = [p["spread"] for p in pts if p["has_minilm"] == flag]
    ys = [p["regret_pp"] for p in pts if p["has_minilm"] == flag]
    ax.scatter(xs, ys, s=6, alpha=0.12, color=color, linewidths=0, label=lab + " (draws)")
def curve(bins):
    return [(b["spread_bin"][0]+b["spread_bin"][1])/2 for b in bins], [b["mean_regret_pp"] for b in bins], [b["n_draws"] for b in bins]
xw, yw, nw = curve(r["bins_with_minilm"]); xo, yo, no = curve(r["bins_without_minilm"])
ax.plot(xw, yw, "o-", color="#c0392b", ms=5, label="binned mean (with MiniLM)")
ax.plot(xo, yo, "s--", color="#2980b9", ms=5, label="binned mean (without MiniLM)")
for x, y, n in zip(xw, yw, nw):
    if n < 100:
        ax.plot([x], [y], "o", mfc="none", mec="#c0392b", ms=11, mew=1.5)
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(8, -4), fontsize=8, color="#c0392b")
ax.set_xlabel("coverage spread (max - min C over sub-pool)")
ax.set_ylabel("selection regret (pp)")
ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
ax.set_xlim(0, 0.8)
fig.tight_layout()
fig.savefig(FIG/"fig1_regret.pdf"); fig.savefig(FIG/"fig1_regret.svg"); plt.close(fig)

c = json.loads((REP/"causal"/"causal_expand_report.json").read_text(encoding="utf-8"))
levels = [0.0, 0.25, 0.5, 0.75, 1.0]
colors = {"xlmr_ce": "#2980b9", "xlmr_pairwise": "#27ae60", "mbert_ce": "#8e44ad"}
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for clf, d in c["per_classifier"].items():
    col = colors[clf]
    if "per_seed_F_by_level" in d:
        for sd, lv in d["per_seed_F_by_level"].items():
            ax.plot(levels, [lv[str(L)] for L in levels], "-", color=col, alpha=0.35, lw=0.9)
    ys = [d["F_by_level"][str(L)] for L in levels]
    ax.plot(levels, ys, "o-", color=col, lw=2, ms=5, label=clf + " (mean over 3 seeds)")
ax.set_xlabel("distractor-difficulty quantile (easiest to hardest)")
ax.set_ylabel("gold-forced accuracy F (k=4)")
ax.legend(fontsize=8)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(FIG/"fig2_causal.pdf"); fig.savefig(FIG/"fig2_causal.svg"); plt.close(fig)
print("figures v2 written")