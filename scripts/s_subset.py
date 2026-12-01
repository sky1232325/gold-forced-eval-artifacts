"""S: subset-level inference for the realistic-pool regret analysis. Unit = distinct retriever subset (not draw).
MASSIVE: all 35 subsets (sizes 3,4) of the 6-multilingual pool; MTOP: all 5 subsets of the 4-retriever pool.
Per subset: mean regret over loc x seed (val-select/test-eval), mean coverage spread; subset-level bootstrap CI. Offline."""
import json, os, sys, itertools
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.metrics import compute_cell
V12 = os.path.join(BASE, "outputs_v12")
SEEDS = [42, 43, 44, 45, 46]; K = 4
M_LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]
M_POOL = ["multilingual-e5-small", "multilingual-e5-base", "multilingual-e5-large", "bge-m3", "LaBSE", "paraphrase-multilingual-MiniLM-L12-v2"]
T_LOCS = ["hi", "th", "de", "es", "fr"]
T_POOL = ["bge-base-en-v1.5", "e5-base-v2", "multilingual-e5-base", "bge-m3"]

def load_cells(tk, score_dirs, locs, pool):
    cell = {}; cov = {}
    for seed in SEEDS:
        for loc in locs:
            pv = None
            for d in score_dirs:
                p = os.path.join(d, f"scores_xlmr_ce_seed{seed}_{loc}_validation.npz")
                if os.path.exists(p): pv = p; break
            pt = None
            for d in score_dirs:
                p = os.path.join(d, f"scores_xlmr_ce_seed{seed}_{loc}_test.npz")
                if os.path.exists(p): pt = p; break
            if not pv or not pt: continue
            zv = np.load(pv, allow_pickle=True); zt = np.load(pt, allow_pickle=True)
            for r in pool:
                kv = f"{r}|{loc}|validation"; kt = f"{r}|{loc}|test"
                if kv not in tk or kt not in tk: continue
                cv = compute_cell(zv["scores"], zv["gold"], [list(x) for x in tk[kv]], K, "x", seed, loc, r, "G", "en")
                ct = compute_cell(zt["scores"], zt["gold"], [list(x) for x in tk[kt]], K, "x", seed, loc, r, "G", "en")
                cell[(seed, loc, r)] = (cv, ct); cov[(loc, r)] = ct.C
    return cell, cov

def subset_analysis(tk, score_dirs, locs, pool, sizes):
    cell, cov = load_cells(tk, score_dirs, locs, pool)
    subsets = [s for n in sizes for s in itertools.combinations(pool, n)]
    rows = []
    for sub in subsets:
        regs = []; spreads = []
        for loc in locs:
            spreads.append(max(cov[(loc, r)] for r in sub) - min(cov[(loc, r)] for r in sub))
            for seed in SEEDS:
                if not all((seed, loc, r) in cell for r in sub): continue
                ve = {r: cell[(seed, loc, r)][0].E2E for r in sub}; vf = {r: cell[(seed, loc, r)][0].F for r in sub}
                we = max(ve, key=ve.get); wf = max(vf, key=vf.get)
                regs.append((cell[(seed, loc, we)][1].E2E - cell[(seed, loc, wf)][1].E2E) * 100)
        if regs:
            rows.append({"subset": list(sub), "n": len(sub), "mean_regret_pp": float(np.mean(regs)),
                         "mean_spread": float(np.mean(spreads)), "n_cells": len(regs)})
    return rows

def summarize(rows, tag):
    reg = np.array([r["mean_regret_pp"] for r in rows]); spr = np.array([r["mean_spread"] for r in rows])
    rng = np.random.default_rng(20261201); n = len(reg)
    bs = np.array([reg[rng.integers(0, n, n)].mean() for _ in range(4000)])
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0)]
    bsum = []
    for lo, hi in bins:
        sel = reg[(spr >= lo) & (spr < hi)]
        if len(sel): bsum.append({"bin": [lo, hi], "n_subsets": int(len(sel)), "mean_regret_pp": round(float(sel.mean()), 2)})
    return {"n_subsets": n, "subset_regret_mean_pp": round(float(reg.mean()), 2),
            "subset_regret_ci95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
            "subset_regret_max_pp": round(float(reg.max()), 2), "bins_by_subset_spread": bsum, "subsets": rows}

def main():
    tm = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)
    tt = np.load(os.path.join(V12, "topk_cache_mtop.npz"), allow_pickle=True)
    mrows = subset_analysis(tm, [V12, os.path.join(BASE, "outputs_gen")], M_LOCS, M_POOL, (3, 4))
    trows = subset_analysis(tt, [r"E:\mtop_outputs"], T_LOCS, T_POOL, (3, 4))
    out = {"MASSIVE": summarize(mrows, "M"), "MTOP": summarize(trows, "T")}
    dst = r"E:\RouteB_experiment_summary\reports\s_subset.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    for tag in ["MASSIVE", "MTOP"]:
        o = out[tag]; print(tag, "n_subsets", o["n_subsets"], "mean", o["subset_regret_mean_pp"], "CI", o["subset_regret_ci95"], "max", o["subset_regret_max_pp"])
        print("  bins", o["bins_by_subset_spread"])
    print("WROTE", dst)

if __name__ == "__main__":
    main()