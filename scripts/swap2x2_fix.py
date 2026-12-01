"""FIX Table 22/23 aggregation mismatch (patch work order #1).

Root cause: mechanism_full.py accumulates 2x2 cells across seeds 42-46, but source_id
is identical across seeds. The paired contrast did dict(zip(ids, cells)), collapsing
duplicate keys to the LAST seed (46), while cell_means average all 5 seeds. Hence
Table 22 (5-seed marginal mean) != Table 23 (seed-46 paired diff).

Fix: key cells by (source_id, seed); align weak/strong on the intersection of those keys;
the paired point is the mean-of-differences over (seed, query), which equals the
difference-of-cell-means exactly. Cluster bootstrap resamples unique source_ids (seeds
averaged within cluster). Both tables now share one estimand (5-seed average).
"""
import json, os, sys
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.stats import paired_cluster_ci_diff

V12 = os.path.join(BASE, "outputs_v12")
SEEDS = [42, 43, 44, 45, 46]; K = 4
LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]
WEAK, STRONG = "e5-base-v2", "bge-m3"

def acc_set(sc, row, cands, g):
    vals = sc[row, cands]
    return int(cands[int(np.argmax(vals))] == g)

def main():
    cm = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)
    out = {}
    for loc in LOCS:
        # cell -> dict keyed (sid, seed) -> correctness
        cells = {k: {} for k in ["cov_weak", "cov_strong", "unc_weak", "unc_strong", "unc_weak_natural"]}
        for s in SEEDS:
            z = np.load(os.path.join(V12, f"scores_xlmr_ce_seed{s}_{loc}_test.npz"), allow_pickle=True)
            sc, gold, sids = z["scores"], z["gold"], z["source_ids"]
            tw, ts = cm[f"{WEAK}|{loc}|test"], cm[f"{STRONG}|{loc}|test"]
            for i in range(len(gold)):
                g = int(gold[i]); key = (str(sids[i]), s)
                nw, ns = list(tw[i, :K]), list(ts[i, :K])
                dw = [c for c in nw if c != g][:K-1]
                ds_ = [c for c in ns if c != g][:K-1]
                if g in nw and g in ns and len(dw) == K-1 and len(ds_) == K-1:
                    cells["cov_weak"][key] = acc_set(sc, i, dw+[g], g)
                    cells["cov_strong"][key] = acc_set(sc, i, ds_+[g], g)
                if g not in nw and len(dw) == K-1:
                    cells["unc_weak"][key] = acc_set(sc, i, dw+[g], g)
                    cells["unc_weak_natural"][key] = acc_set(sc, i, nw, g)
                    if len(ds_) == K-1:
                        cells["unc_strong"][key] = acc_set(sc, i, ds_+[g], g)
        means = {k: round(float(np.mean(list(v.values())))*100, 2) for k, v in cells.items() if v}
        ncells = {k: len(v) for k, v in cells.items()}
        cis = {}
        verify = {}
        for a, b in (("cov_weak", "cov_strong"), ("unc_weak", "unc_strong"), ("unc_weak", "unc_weak_natural")):
            common = sorted(set(cells[a]) & set(cells[b]))   # (sid, seed) keys, seeds preserved
            ids = [k[0] for k in common]
            va = np.array([cells[a][k] for k in common], float)
            vb = np.array([cells[b][k] for k in common], float)
            ci = paired_cluster_ci_diff(ids, va, ids, vb, draws=10000, seed=20261128)
            cis[f"{a}_minus_{b}"] = ci
            marginal_diff = means[a] - means[b]
            verify[f"{a}_minus_{b}"] = {"paired_point_pp": round(ci["point"]*100, 2),
                                        "cell_mean_diff_pp": round(marginal_diff, 2),
                                        "match": abs(ci["point"]*100 - marginal_diff) < 0.02,
                                        "n_common_keys": len(common), "n_clusters": ci.get("n_clusters")}
        out[loc] = {"cell_means_pct": means, "n_cells": ncells, "paired_ci": cis, "verify": verify}
        print(f"=== {loc} ===")
        for kk, vv in verify.items():
            print(f"  {kk}: paired={vv['paired_point_pp']} cell_diff={vv['cell_mean_diff_pp']} match={vv['match']} nclust={vv['n_clusters']}")
    dst = r"E:\RouteB_experiment_summary\reports\swap2x2_fixed.json"
    json.dump({"design": "2x2 swap, seeds 42-46 averaged; paired point = mean-of-differences over (seed,query) = difference-of-cell-means; cluster bootstrap over unique source_ids",
               "primary_K": K, "per_locale": out}, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("WROTE", dst)

if __name__ == "__main__":
    main()