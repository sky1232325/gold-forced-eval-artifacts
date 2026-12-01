"""R3: alternative gold-injection rules on the MASSIVE anchor (4 low-resource locales, k=4, 5 seeds).
Rules: baseline (top K-1 non-gold + gold), replace-lowest-score, random-position, external-sampled negatives.
Checks whether the F-vs-E inversion is specific to the baseline construction. Offline from caches."""
import json, os, sys
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.metrics import _restricted_pred
V12 = os.path.join(BASE, "outputs_v12")
SEEDS = [42, 43, 44, 45, 46]; K = 4
LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]
RETRS = ["e5-base-v2", "bge-m3", "bge-base-en-v1.5", "multilingual-e5-base"]
tk = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)

def forced_sets(rule, sc, gold, cand, rng):
    out = []
    n_intent = sc.shape[1]
    for i, g in enumerate(gold):
        c = list(cand[i][:K])
        if rule == "baseline":
            ng = [x for x in c if x != g][:K-1]; f = ng + [int(g)]
        elif rule == "replace_lowest":
            if g in c: f = c
            else:
                sub = sc[i, c]; j = int(np.argmin(sub)); f = c[:]; f[j] = int(g)
        elif rule == "random_pos":
            ng = [x for x in c if x != g][:K-1]; f = ng + [int(g)]; rng.shuffle(f)
        elif rule == "external_neg":
            outside = [x for x in range(n_intent) if x not in c and x != g]
            neg = list(rng.choice(outside, size=K-1, replace=False)); f = neg + [int(g)]
        out.append(f)
    return out

def main():
    rng = np.random.default_rng(20261201)
    res = {r: {rt: {"F": [], "E": []} for rt in RETRS} for r in ["baseline", "replace_lowest", "random_pos", "external_neg"]}
    for seed in SEEDS:
        for loc in LOCS:
            z = np.load(os.path.join(V12, f"scores_xlmr_ce_seed{seed}_{loc}_test.npz"), allow_pickle=True)
            sc, gold = z["scores"], z["gold"]
            for rt in RETRS:
                cand = tk[f"{rt}|{loc}|test"]
                candK = [list(c[:K]) for c in cand]
                nat = _restricted_pred(sc, candK); cov = np.array([g in c for g, c in zip(gold, candK)])
                E = float(((nat == gold) & cov).mean())
                for rule in res:
                    fs = forced_sets(rule, sc, gold, cand, rng)
                    F = float((_restricted_pred(sc, fs) == gold).mean())
                    res[rule][rt]["F"].append(F); res[rule][rt]["E"].append(E)
    out = {}
    for rule, d in res.items():
        M = {rt: {"F": float(np.mean(v["F"])), "E": float(np.mean(v["E"]))} for rt, v in d.items()}
        fw = max(M, key=lambda r: M[r]["F"]); ew = max(M, key=lambda r: M[r]["E"])
        out[rule] = {"per_retriever": {rt: {k: round(x, 4) for k, x in M[rt].items()} for rt in M},
                     "F_winner": fw, "E_winner": ew, "inversion": fw != ew,
                     "regret_pp": round((M[ew]["E"] - M[fw]["E"]) * 100, 2)}
    dst = r"E:\RouteB_experiment_summary\reports\r3_injection.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    for rule, o in out.items():
        print(rule, "Fwin", o["F_winner"], "Ewin", o["E_winner"], "inv", o["inversion"], "regret", o["regret_pp"])
    print("WROTE", dst)

if __name__ == "__main__":
    main()