"""Vector figures v3: sized for the ACL single-column width (3.3 in) so that no
down-scaling shrinks the type. All text is >= 7 pt at final size.
Fig1 = 1600 sub-pool scatter + binned means (n=63 hollow); Fig2 = per-seed lines + mean,
with a distinct marker per architecture so the curves survive greyscale printing.
No embedded titles (captions live in LaTeX). PDF+SVG."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
REP = ROOT/"reports"
FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
COLW = 3.0428  # measured \columnwidth = 219.08614pt = 3.0428in (ACL 11pt review)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

pts = json.loads((REP/"pool"/"regret_points.json").read_text(encoding="utf-8"))
r = json.loads((REP/"pool"/"regret_report.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(COLW, 2.10))
for flag, color, lab in [(True, "#D55E00", "with MiniLM (draws)"), (False, "#0072B2", "without MiniLM (draws)")]:
    xs = [p["spread"] for p in pts if p["has_minilm"] == flag]
    ys = [p["regret_pp"] for p in pts if p["has_minilm"] == flag]
    ax.scatter(xs, ys, s=4, alpha=0.12, color=color, linewidths=0, label=lab)
def curve(bins):
    return [(b["spread_bin"][0]+b["spread_bin"][1])/2 for b in bins], [b["mean_regret_pp"] for b in bins], [b["n_draws"] for b in bins]
xw, yw, nw = curve(r["bins_with_minilm"]); xo, yo, no = curve(r["bins_without_minilm"])
ax.plot(xw, yw, "o-", color="#D55E00", ms=4, lw=1.4, label="binned mean (with)")
ax.plot(xo, yo, "s--", color="#0072B2", ms=4, lw=1.4, label="binned mean (without)")
for x, y, n in zip(xw, yw, nw):
    if n < 100:
        ax.plot([x], [y], "o", mfc="none", mec="#D55E00", ms=9, mew=1.2)
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=7, color="#D55E00", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.0))
ax.set_xlabel("coverage spread of pool (max $-$ min $C$)")
ax.set_ylabel("selection regret (pp)")
ax.legend(fontsize=7, loc="upper left", framealpha=0.95, edgecolor="#cccccc", borderpad=0.3, labelspacing=0.25)
ax.set_xlim(0, 0.8)
fig.tight_layout(pad=0.3)
fig.savefig(FIG/"fig1_regret.pdf"); fig.savefig(FIG/"fig1_regret.svg"); plt.close(fig)

c = json.loads((REP/"causal"/"causal_expand_report.json").read_text(encoding="utf-8"))
levels = [0.0, 0.25, 0.5, 0.75, 1.0]
colors = {"xlmr_ce": "#0072B2", "xlmr_pairwise": "#009E73", "mbert_ce": "#CC79A7"}
markers = {"xlmr_ce": "o", "xlmr_pairwise": "s", "mbert_ce": "^"}
fig, ax = plt.subplots(figsize=(COLW, 2.10))
for clf, d in c["per_classifier"].items():
    col = colors[clf]; mk = markers[clf]
    if "per_seed_F_by_level" in d:
        for sd, lv in d["per_seed_F_by_level"].items():
            ax.plot(levels, [lv[str(L)] for L in levels], "-", color=col, alpha=0.35, lw=0.8)
    ys = [d["F_by_level"][str(L)] for L in levels]
    ax.plot(levels, ys, marker=mk, ls="-", color=col, lw=1.8, ms=4.5, label=clf + " (mean, 3 seeds)")
ax.set_xlabel("distractor difficulty (easiest to hardest)")
ax.set_ylabel("gold-forced accuracy $F$ ($k{=}4$)")
ax.legend(fontsize=7, loc="lower left", framealpha=0.95, edgecolor="#cccccc", borderpad=0.3, labelspacing=0.25)
ax.set_ylim(0, 1)
fig.tight_layout(pad=0.3)
fig.savefig(FIG/"fig2_causal.pdf"); fig.savefig(FIG/"fig2_causal.svg"); plt.close(fig)
print("figures v3 written at column width, min text 7pt")