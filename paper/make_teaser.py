"""Column-width teaser (Figure 1, page 1): mechanism schematic + coverage-asymmetry boundary.
Numbers from reports/gen/table2.json, reports/mechanism/distractor_report.json,
reports/pool/regret_report.json (MASSIVE test, seeds 42-46, k=4).
Panel (a): one row per retriever (C/F/E), equal height with panel (b), all fonts >= 6.2 pt."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.0,
    "axes.linewidth": 0.6, "pdf.fonttype": 42,
})
RED, BLUE, GRAY, GOLD = "#c0392b", "#2471a3", "#7f8c8d", "#27ae60"

fig = plt.figure(figsize=(3.35, 3.15))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.52,
                      left=0.02, right=0.98, top=0.97, bottom=0.12)

# ---- (a) mechanism: one row per retriever ----
ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.text(5, 9.9, "(a) Why gold forcing misranks", ha="center", va="top",
        fontsize=7.6, weight="bold")

def row(y0, name, tag, cov, f, e, color, chip_fc, chip_ec, distr_label):
    ax.add_patch(FancyBboxPatch((0.1, y0), 9.8, 3.0, boxstyle="round,pad=0.08",
                                fc="white", ec=color, lw=0.9))
    # left: retriever name + coverage tag
    ax.text(0.45, y0 + 2.15, name, ha="left", va="center",
            fontsize=7.0, weight="bold", color=color)
    ax.text(0.45, y0 + 0.95, tag, ha="left", va="center", fontsize=6.2, color=GRAY)
    # middle: gold + 3 distractor chips
    xs = [3.35, 4.25, 5.15, 6.05]
    ax.add_patch(FancyBboxPatch((xs[0], y0 + 1.55), 0.72, 0.95,
                                boxstyle="round,pad=0.03", fc="#eafaf1", ec=GOLD, lw=0.7))
    ax.text(xs[0] + 0.36, y0 + 2.02, "gold", ha="center", va="center",
            fontsize=6.2, color=GOLD)
    for x in xs[1:]:
        ax.add_patch(FancyBboxPatch((x, y0 + 1.55), 0.72, 0.95,
                                    boxstyle="round,pad=0.03", fc=chip_fc, ec=chip_ec, lw=0.6))
    ax.text(5.06, y0 + 0.75, distr_label, ha="center", va="center",
            fontsize=6.2, style="italic", color=GRAY)
    # right: C / F / E
    ax.text(7.35, y0 + 2.45, f"C = {cov}", ha="left", va="center", fontsize=6.5)
    ax.text(7.35, y0 + 1.55, f"F = {f}", ha="left", va="center",
            fontsize=6.8, weight="bold", color=color)
    ax.text(7.35, y0 + 0.65, f"E = {e}", ha="left", va="center", fontsize=6.5)

row(5.55, "e5-base-v2", "weak coverage", "0.187", "0.770", "0.151",
    RED, "#f4f6f7", GRAY, "weak distractors (0.569)")
row(1.75, "bge-m3", "strong coverage", "0.853", "0.598", "0.560",
    BLUE, "#d6dbdf", "#566573", "hard negatives (0.629)")
ax.text(5, 0.75, "F prefers the weak retriever; E collapses",
        ha="center", va="center", fontsize=6.6, weight="bold")

# ---- (b) boundary curve ----
ax = fig.add_subplot(gs[1, 0])
spread = [0.05, 0.15, 0.25, 0.40, 0.60]
regret = [1.45, 3.32, 14.57, 17.30, 29.05]
ax.plot(spread, regret, "o-", color=RED, lw=1.1, ms=3)
ax.axhspan(0, 2, color=BLUE, alpha=0.12)
ax.text(0.30, 1.0, "comparable coverage: 1-2 pp", fontsize=6.2, color=BLUE, va="center")
ax.annotate("low-coverage retriever\nenters the pool", xy=(0.25, 14.57), xytext=(0.28, 23),
            fontsize=6.2, arrowprops=dict(arrowstyle="-", lw=0.6))
ax.set_xlabel("coverage spread of pool", fontsize=6.8)
ax.set_ylabel("selection regret (pp)", fontsize=6.8)
ax.set_title("(b) When it matters", fontsize=7.6, weight="bold", pad=4)
ax.set_xlim(0, 0.72); ax.set_ylim(0, 33)
ax.tick_params(labelsize=6.2)
ax.spines[["top", "right"]].set_visible(False)

fig.savefig("figures/fig0_teaser.pdf", bbox_inches="tight")
fig.savefig("figures/fig0_teaser.png", dpi=220, bbox_inches="tight")
print("saved column-width teaser (equal-height panels)")