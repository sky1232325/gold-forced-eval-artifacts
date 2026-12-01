"""Teaser (Figure 1) rebuilt at the ACL column width so type stays >= 7 pt.
(a) schematic of the gold-forced shortlist under weak vs strong coverage;
(b) the selection-regret / coverage-spread relationship.
Panel (a) reads reports/gen/table2.json (C/F/E at k=4) and
reports/mechanism/distractor_report.json (all-query distractor strength), the same
sources as Tables 1 and 3; panel (b) is plotted from reports/pool/regret_report.json.
PDF+SVG."""
import json
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
ROOT = Path(__file__).resolve().parents[1]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
REP = ROOT / "reports"
FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
COLW = 3.0428  # measured \columnwidth = 219.08614pt
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})

GOLD = "#009E73"; WEAK = "#E5E8E8"; HARD = "#4D5656"
WITH = "#D55E00"; WITHOUT = "#0072B2"

def f3(x):  # half-up, matching the rounding used in the paper tables
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

_t2 = json.loads((REP / "gen" / "table2.json").read_text(encoding="utf-8"))
_ds = json.loads((REP / "mechanism" / "distractor_report.json").read_text(encoding="utf-8"))["macro_distractor_strength"]
rows = []  # name, coverage label, distractor label, distractor colour, C, F, E
for _name, _covlab, _dlab, _dcol in [
        ("e5-base-v2", "weak coverage", "weak distr.", WEAK),
        ("bge-m3", "strong coverage", "hard neg.", HARD)]:
    _c = _t2[f"{_name}|K4"]
    _sim = _ds[_name]["K4"]["distractor_strength"]
    rows.append((_name, _covlab, f"{_dlab} ({f3(_sim)})", _dcol,
                 f3(_c["C"]), f3(_c["F"]), f3(_c["E"])))

fig = plt.figure(figsize=(COLW, 2.65))
gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40,
                      left=0.155, right=0.985, top=0.90, bottom=0.14)

# ---- (a) schematic: two rows, no overlapping text bands ----
ax = fig.add_subplot(gs[0]); ax.set_axis_off()
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title("(a) Why gold forcing misranks", fontsize=8, pad=2)
for i, (name, covlab, dlab, dcol, C, F, E) in enumerate(rows):
    y = 0.56 - i * 0.42          # baseline = bottom of the candidate chips
    ax.text(0.0, y + 0.16, name, fontsize=7.5, fontweight="bold", va="center")
    ax.text(0.0, y + 0.05, covlab, fontsize=7, color="#555555", va="center")
    for j in range(4):
        col = GOLD if j == 3 else dcol
        ax.add_patch(Rectangle((0.36 + j * 0.072, y), 0.060, 0.14,
                               facecolor=col, edgecolor="#333333", lw=0.5))
    ax.text(0.36 + 3 * 0.072 + 0.030, y + 0.15, "gold", fontsize=7,
            color=GOLD, ha="center", va="bottom")
    ax.text(0.36, y - 0.04, dlab, fontsize=7, color="#555555", va="top")
    for k, (lab, val) in enumerate([("C", C), ("F", F), ("E", E)]):
        ax.text(0.75, y + 0.17 - k * 0.11, f"{lab} = {val}", fontsize=7, va="center")

# ---- (b) boundary curve ----
r = json.loads((REP / "pool" / "regret_report.json").read_text(encoding="utf-8"))
ax2 = fig.add_subplot(gs[1])
for key, col, mk, lab in [("bins_with_minilm", WITH, "o-", "with low-coverage retriever"),
                          ("bins_without_minilm", WITHOUT, "s--", "comparable coverage")]:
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
ax2.legend(fontsize=7, loc="upper left", framealpha=0.95, edgecolor="#cccccc", borderpad=0.3, labelspacing=0.25)
fig.savefig(FIG / "fig0_teaser.pdf"); fig.savefig(FIG / "fig0_teaser.svg"); plt.close(fig)
print("teaser v3 written at column width, min text 7pt")