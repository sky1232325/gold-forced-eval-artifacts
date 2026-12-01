"""R2: extend the 2x2 natural-candidate swap to >=3 independent weak/strong pairs (MASSIVE anchor, k=4, 5 seeds).
For each pair: covered = gold in both; uncovered = gold missing from weak. Distractor source = weak vs strong non-gold.
Reports uncovered & covered weak-minus-strong contrasts (positive = weak distractors easier). Offline."""
import json, os, sys
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.metrics import _restricted_pred
V12 = os.path.join(BASE, "outputs_v12")
SEEDS = [42, 43, 44, 45, 46]; K = 4
LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]
PAIRS = [("e5-base-v2", "bge-m3"), ("bge-base-en-v1.5", "multilingual-e5-base"),
         ("paraphrase-multilingual-MiniLM-L12-v2", "multilingual-e5-large"), ("e5-base-v2", "LaBSE")]
tk = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)

def ng(c, g): return [x for x in c if x != g][:K-1]

def main():
    out = {}
    for weak, strong in PAIRS:
        per_loc = {}
        for loc in LOCS:
            acc = {"cov_s": [], "cov_w": [], "unc_s": [], "unc_w": []}
            for seed in SEEDS:
                z = np.load(os.path.join(V12, f"scores_xlmr_ce_seed{seed}_{loc}_test.npz"), allow_pickle=True)
                sc, gold = z["scores"], z["gold"]
                cw = [list(c[:K]) for c in tk[f"{weak}|{loc}|test"]]
                cs = [list(c[:K]) for c in tk[f"{strong}|{loc}|test"]]
                covb = np.array([(g in a) and (g in b) for g, a, b in zip(gold, cw, cs)])
                unc = np.array([g not in a for g, a in zip(gold, cw)])
                for name, mask, src in [("cov_s", covb, cs), ("cov_w", covb, cw), ("unc_s", unc, cs), ("unc_w", unc, cw)]:
                    idx = np.where(mask)[0]
                    if len(idx) == 0: continue
                    fs = [ng(src[i], gold[i]) + [int(gold[i])] for i in idx]
                    acc[name].append(float((_restricted_pred(sc[idx], fs) == gold[idx]).mean()))
            per_loc[loc] = {k: round(float(np.mean(v)) * 100, 2) for k, v in acc.items()}
        macro = {k: round(float(np.mean([per_loc[l][k] for l in LOCS])), 2) for k in ["cov_s", "cov_w", "unc_s", "unc_w"]}
        out[f"{weak}__vs__{strong}"] = {"per_locale": per_loc, "macro": macro,
            "unc_weak_minus_strong": round(macro["unc_w"] - macro["unc_s"], 2),
            "cov_weak_minus_strong": round(macro["cov_w"] - macro["cov_s"], 2)}
    dst = r"E:\RouteB_experiment_summary\reports\r2_pairs.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    for k, v in out.items():
        print(k, "unc_diff", v["unc_weak_minus_strong"], "cov_diff", v["cov_weak_minus_strong"])
    print("WROTE", dst)

if __name__ == "__main__":
    main()