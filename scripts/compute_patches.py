"""Patch #6 compute: (a) E=C*F_cov test-set identity check; (b) selector comparison table
(F / C*F / recall@k / E / C*F_cov regret) on MASSIVE + MTOP. Offline from cached scores/topk."""
import json, os, sys, glob
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.metrics import compute_cell

SEEDS = [42, 43, 44, 45, 46]
POOL = ["bge-base-en-v1.5", "e5-base-v2", "multilingual-e5-base", "bge-m3"]
DS = {
    "MASSIVE": {"locales": ["am-ET", "jv-ID", "my-MM", "sw-KE"],
                "topk": os.path.join(BASE, "outputs_v12", "topk_cache_massive.npz"),
                "score_dirs": [os.path.join(BASE, "outputs_v12"), os.path.join(BASE, "outputs_gen")]},
    "MTOP": {"locales": ["hi", "th", "de", "es", "fr"],
             "topk": os.path.join(BASE, "outputs_v12", "topk_cache_mtop.npz"),
             "score_dirs": [r"E:\mtop_outputs"]},
}

def score_path(dirs, seed, loc):
    for d in dirs:
        p = os.path.join(d, f"scores_xlmr_ce_seed{seed}_{loc}_test.npz")
        if os.path.exists(p): return p
    return None

def cell_for(sc, gold, tk, k):
    return compute_cell(sc, gold, [list(r) for r in tk], k, "xlmr_ce", 0, "x", "r", "G", "x")

def main():
    identity = {}
    selector = {}
    for ds, cfg in DS.items():
        tk = np.load(cfg["topk"], allow_pickle=True)
        ks = [2, 4, 8] if ds == "MASSIVE" else [4]
        # identity check over all test cells
        max_res = 0.0; ncells = 0
        for k in ks:
            for seed in SEEDS:
                for loc in cfg["locales"]:
                    p = score_path(cfg["score_dirs"], seed, loc)
                    if not p: continue
                    z = np.load(p, allow_pickle=True); sc, gold = z["scores"], z["gold"]
                    for r in POOL:
                        key = f"{r}|{loc}|test"
                        if key not in tk: continue
                        c = cell_for(sc, gold, tk[key], k)
                        res = abs(c.E2E - c.C * c.A)
                        max_res = max(max_res, res); ncells += 1
        identity[ds] = {"n_test_cells": ncells, "max_residual_E_minus_C_Fcov": max_res}
        # selector table per k
        selector[ds] = {}
        for k in ks:
            per_seed_regret = {sel: [] for sel in ["F", "C*F", "recall@k", "E", "C*F_cov"]}
            for seed in SEEDS:
                # macro per retriever
                macro = {r: {"C": [], "F": [], "E": [], "CF": [], "CFcov": []} for r in POOL}
                ok = True
                for loc in cfg["locales"]:
                    p = score_path(cfg["score_dirs"], seed, loc)
                    if not p: ok = False; break
                    z = np.load(p, allow_pickle=True); sc, gold = z["scores"], z["gold"]
                    for r in POOL:
                        c = cell_for(sc, gold, tk[f"{r}|{loc}|test"], k)
                        macro[r]["C"].append(c.C); macro[r]["F"].append(c.F)
                        macro[r]["E"].append(c.E2E); macro[r]["CF"].append(c.C * c.F)
                        macro[r]["CFcov"].append(c.C * c.A)
                if not ok: continue
                M = {r: {kk: float(np.mean(vv)) for kk, vv in d.items()} for r, d in macro.items()}
                bestE = max(M[r]["E"] for r in POOL)
                for sel, key in [("F", "F"), ("C*F", "CF"), ("recall@k", "C"), ("E", "E"), ("C*F_cov", "CFcov")]:
                    win = max(POOL, key=lambda r: M[r][key])
                    per_seed_regret[sel].append((bestE - M[win]["E"]) * 100)
            selector[ds][f"k{k}"] = {sel: round(float(np.mean(v)), 2) for sel, v in per_seed_regret.items()}
    out = {"identity_test_set": identity, "selector_regret_pp": selector}
    dst = r"E:\RouteB_experiment_summary\reports\patch_compute.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("=== identity (test set) ==="); print(json.dumps(identity, indent=1))
    print("=== selector regret (pp, mean over seeds) ==="); print(json.dumps(selector, indent=1))
    print("WROTE", dst)

if __name__ == "__main__":
    main()