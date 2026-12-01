"""B final: common-distractor therapy on the 4-retriever main pool, seeds 42-46.
Matches the paper main table (e5 F.770 / bge-m3 F.598 / advantage 40.80pp)."""
import json, os, glob
from collections import Counter
import numpy as np

BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
LOCALES = ["am-ET", "jv-ID", "my-MM", "sw-KE"]
POOL = ["bge-base-en-v1.5", "e5-base-v2", "multilingual-e5-base", "bge-m3"]
K = 4
SEEDS = [42, 43, 44, 45, 46]

def rpred(scores, cands):
    return np.array([c[int(np.argmax(scores[i, c]))] for i, c in enumerate(cands)])

def natF(scores, gold, tk):
    fc = [[x for x in c[:K] if x != g][:K-1] + [int(g)] for g, c in zip(gold, tk)]
    return float((rpred(scores, fc) == gold).mean())

def cov(gold, tk):
    return float(np.mean([g in c[:K] for g, c in zip(gold, tk)]))

def e2e(scores, gold, tk):
    cand = [c[:K] for c in tk]; cv = np.array([g in c for g, c in zip(gold, cand)])
    return float(((rpred(scores, cand) == gold) & cv).mean())

def shared(tk_by, gold):
    out = []
    for i in range(len(gold)):
        cnt = Counter()
        for r, tk in tk_by.items():
            for x in tk[i][:K]:
                if x != gold[i]: cnt[int(x)] += 1
        d = [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:K-1]]
        out.append(d)
    return out

def comF(scores, gold, sh):
    fc = [d + [int(g)] for d, g in zip(sh, gold)]
    return float((rpred(scores, fc) == gold).mean())

def spath(seed, loc):
    h = glob.glob(os.path.join(BASE, "outputs*", f"scores_xlmr_ce_seed{seed}_{loc}_test.npz"))
    return h[0] if h else None

def main():
    tk = np.load(os.path.join(BASE, "outputs_v12", "topk_cache_massive.npz"), allow_pickle=True)
    per_seed = {}
    for seed in SEEDS:
        natF_m = {r: [] for r in POOL}; cov_m = {r: [] for r in POOL}; E_m = {r: [] for r in POOL}; com = []
        ok = True
        for loc in LOCALES:
            p = spath(seed, loc)
            if not p: ok = False; break
            s = np.load(p, allow_pickle=True); sc = s["scores"]; g = s["gold"]
            tkby = {r: tk[f"{r}|{loc}|test"] for r in POOL}
            sh = shared(tkby, g); com.append(comF(sc, g, sh))
            for r in POOL:
                natF_m[r].append(natF(sc, g, tkby[r])); cov_m[r].append(cov(g, tkby[r])); E_m[r].append(e2e(sc, g, tkby[r]))
        if not ok: continue
        macro = {r: {"C": float(np.mean(cov_m[r])), "F": float(np.mean(natF_m[r])), "E": float(np.mean(E_m[r]))} for r in POOL}
        fwin = max(POOL, key=lambda r: macro[r]["F"]); ewin = max(POOL, key=lambda r: macro[r]["E"])
        bestE = max(macro[r]["E"] for r in POOL)
        per_seed[seed] = {"macro": macro, "common_F": float(np.mean(com)),
                          "F_spread_pp": (max(macro[r]["F"] for r in POOL)-min(macro[r]["F"] for r in POOL))*100,
                          "common_spread_pp": 0.0,
                          "anchor_F_gap_pp": (macro["e5-base-v2"]["F"]-macro["bge-m3"]["F"])*100,
                          "anchor_E_adv_pp": (macro["bge-m3"]["E"]-macro["e5-base-v2"]["E"])*100,
                          "regret_by_F_pp": (bestE-macro[fwin]["E"])*100, "F_win": fwin, "E_win": ewin}
    # aggregate
    agg = {k: float(np.mean([per_seed[s][k] for s in per_seed])) for k in
           ["common_F", "F_spread_pp", "anchor_F_gap_pp", "anchor_E_adv_pp", "regret_by_F_pp"]}
    report = {"pool": POOL, "K": K, "seeds": list(per_seed.keys()), "per_seed": per_seed, "mean": agg}
    out = r"E:\RouteB_experiment_summary\reports\therapy_final.json"
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("mean over seeds:", json.dumps(agg, indent=1))
    print("seed42 macro e5:", per_seed[42]["macro"]["e5-base-v2"])
    print("seed42 macro bge-m3:", per_seed[42]["macro"]["bge-m3"])
    print("WROTE", out)

if __name__ == "__main__":
    main()