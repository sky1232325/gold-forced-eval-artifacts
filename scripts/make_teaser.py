"""Teaser (Figure 1) rebuilt at the ACL column width so type stays >= 7 pt.
(a) schematic of the gold-forced shortlist under weak vs strong coverage;
(b) the selection-regret / coverage-spread relationship.
Panel (a) numbers are the MASSIVE test macro values at k=4 reported in Table 1
(reports/v12 test macro) and the distractor similarities of Table 3
(reports/mechanism/decomposition_report.json); panel (b) is plotted from
reports/pool/regret_report.json. PDF+SVG."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
REP = ROOT / "reports"
FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
COLW = 3.0428  # measured \columnwidth = 219.08614pt
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})

GOLD = "#27ae60"; WEAK = "#d5dbdb"; HARD = "#5d6d7e"
rows = [  # name, coverage label, distractor label, distractor colour, C, F, E
    ("e5-base-v2", "weak coverage", "weak distractors (0.569)", WEAK, 0.187, 0.770, 0.151),
    ("bge-m3", "strong coverage", "hard negatives (0.629)", HARD, 0.853, 0.598, 0.560),
]

fig = plt.figure(figsize=(COLW, 2.65))
gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.42,
                      left=0.10, right=0.985, top=0.90, bottom=0.14)

ax = fig.add_subplot(gs[0]); ax.set_axis_off()
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("(a) Why gold forcing misranks", fontsize=8, pad=2)
for i, (name, covlab, dlab, dcol, C, F, E) in enumerate(rows):
    y = 0.70 - i * 0.46
    ax.text(0.0, y + 0.10, name, fontsize=7.5, fontweight="bold", va="center")
    ax.text(0.0, y - 0.08, covlab, fontsize=7, color="#555555", va="center")
    for j in range(4):
        col = GOLD if j == 3 else dcol
        ax.add_patch(Rectangle((0.33 + j * 0.075, y - 0.02), 0.062, 0.14,
                               facecolor=col, edgecolor="#333333", lw=0.5))
    ax.text(0.33 + 3 * 0.075 + 0.031, y + 0.19, "gold", fontsize=7,
            color=GOLD, ha="center", va="bottom")
    ax.text(0.33, y - 0.10, dlab, fontsize=7, color="#555555", va="top")
    for k, (lab, val) in enumerate([("C", C), ("F", F), ("E", E)]):
        ax.text(0.72, y + 0.13 - k * 0.115, f"{lab} = {val:.3f}", fontsize=7, va="center")
ax.text(0.0, 0.02, "$F$ prefers the weak retriever; $E$ collapses",
        fontsize=7, style="italic", va="bottom")

r = json.loads((REP / "pool" / "regret_report.json").read_text(encoding="utf-8"))
ax2 = fig.add_subplot(gs[1])
for key, col, mk, lab in [("bins_with_minilm", "#c0392b", "o-", "with low-coverage retriever"),
                          ("bins_without_minilm", "#2980b9", "s--", "comparable coverage")]:
    b = r[key]
    xs = [(q["spread_bin"][0] + q["spread_bin"][1]) / 2 for q in b]
    ys = [q["mean_regret_pp"] for q in b]
    ax2.plot(xs, ys, mk, color=col, ms=4, lw=1.4, label=lab)
ax2.set_title("(b) When it matters", fontsize=8, pad=2)
ax2.set_xlabel("coverage spread of pool", fontsize=8, labelpad=1)
ax2.set_ylabel("selection regret (pp)", fontsize=8, labelpad=1)
ax2.tick_params(labelsize=7)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
ax2.set_xlim(0, 0.7)
ax2.legend(fontsize=7, loc="upper left", framealpha=0.9, borderpad=0.3, labelspacing=0.25)
fig.savefig(FIG / "fig0_teaser.pdf"); fig.savefig(FIG / "fig0_teaser.svg"); plt.close(fig)
print("teaser v3 written at column width, min text 7pt")