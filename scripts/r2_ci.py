"""R2 paired query-bootstrap CIs for the uncovered weak-minus-strong distractor contrast, per pair (macro over 4 locales)."""
import json, os, sys
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"; sys.path.insert(0, BASE)
from src.metrics import _restricted_pred
V12 = os.path.join(BASE, "outputs_v12"); SEEDS=[42,43,44,45,46]; K=4
LOCS=["am-ET","my-MM","jv-ID","sw-KE"]
PAIRS=[("e5-base-v2","bge-m3"),("bge-base-en-v1.5","multilingual-e5-base"),("paraphrase-multilingual-MiniLM-L12-v2","multilingual-e5-large"),("e5-base-v2","LaBSE")]
tk=np.load(os.path.join(V12,"topk_cache_massive.npz"),allow_pickle=True)
def ng(c,g): return [x for x in c if x!=g][:K-1]
rng=np.random.default_rng(20261201)
out={}
for weak,strong in PAIRS:
    # collect per (locale) list of per-query diffs averaged over seeds
    loc_diffs={}
    for loc in LOCS:
        cw=[list(c[:K]) for c in tk[f"{weak}|{loc}|test"]]; cs=[list(c[:K]) for c in tk[f"{strong}|{loc}|test"]]
        # average correctness over seeds per query for unc rows
        accw=[]; accs=[]; unc=None
        for seed in SEEDS:
            z=np.load(os.path.join(V12,f"scores_xlmr_ce_seed{seed}_{loc}_test.npz"),allow_pickle=True)
            sc,gold=z["scores"],z["gold"]
            u=np.array([g not in a for g,a in zip(gold,cw)]); unc=u
            idx=np.where(u)[0]
            fw=[ng(cw[i],gold[i])+[int(gold[i])] for i in idx]; fs=[ng(cs[i],gold[i])+[int(gold[i])] for i in idx]
            accw.append((_restricted_pred(sc[idx],fw)==gold[idx]).astype(float))
            accs.append((_restricted_pred(sc[idx],fs)==gold[idx]).astype(float))
        dw=np.mean(accw,axis=0); ds=np.mean(accs,axis=0)
        loc_diffs[loc]=(dw-ds)*100
    mean=float(np.mean([loc_diffs[l].mean() for l in LOCS]))
    boots=[]
    for _ in range(4000):
        per=[]
        for l in LOCS:
            v=loc_diffs[l]; per.append(v[rng.integers(0,len(v),len(v))].mean())
        boots.append(float(np.mean(per)))
    out[f"{weak}__vs__{strong}"]={"unc_mean":round(mean,2),"unc_ci":[round(float(np.percentile(boots,2.5)),2),round(float(np.percentile(boots,97.5)),2)]}
dst=r"E:\RouteB_experiment_summary\reports\r2_ci.json"
json.dump(out,open(dst,"w",encoding="utf-8"),indent=2)
print(json.dumps(out,indent=2)); print("WROTE",dst)