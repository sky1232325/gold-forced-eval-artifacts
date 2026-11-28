"""Stats-only rerun: paired cluster + hierarchical v3 (shared cluster resample) on MAIN frozen pair.
Output: E:\stats_outputs\hierarchical_report.json (overwrites v2)."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import LocaleData, Row, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import per_example_vectors
from src.stats import paired_cluster_ci_diff
V12 = ROOT/"outputs_v12"; CANON = ROOT/"outputs_probeB2"/"canonical_split"; SOUT = Path(r"E:\stats_outputs")
SEEDS=[42,43,44,45,46]; PK=4; MAIN_F,MAIN_E2E="e5-base-v2","multilingual-e5-base"
def main():
    cfg = yaml.safe_load(open(ROOT/"config"/"protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]; tl = cfg["dataset"]["train_locale"]
    data={}
    for loc in [tl]+locales:
        ld=LocaleData(locale=loc)
        for split in ("train","validation","test"):
            for line in open(CANON/f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld,split).append(Row(**json.loads(line)))
        data[loc]=ld
    specs = cfg["retrievers"]["G1"]["models"]+cfg["retrievers"]["G3"]["models"]
    spec_of = {s["name"]:s for s in specs}
    scores={}
    for s in SEEDS:
        for loc in locales:
            z=np.load(V12/f"scores_xlmr_ce_seed{s}_{loc}_test.npz"); scores[(s,loc)]=(z["scores"],z["gold"],z["source_ids"])
    tables={}
    for n in (MAIN_F,MAIN_E2E):
        r=DenseRetriever(dict(spec_of[n],index_locale=tl),device="cuda"); r.build_index(build_index_rows(data[tl]))
        for loc in locales:
            tables[(n,loc)]=r.retrieve(data[loc].test,8,max_K=8).topk_intents
        del r
    import torch; torch.cuda.empty_cache()
    wf,we = MAIN_F,MAIN_E2E
    per_seed_clusters={}; ids_pool=[]; va_pool=[]; vb_pool=[]
    for s in SEEDS:
        cl={}
        for loc in locales:
            sc,gold,sids = scores[(s,loc)]
            pv_we = per_example_vectors(sc,gold,tables[(we,loc)],PK)["natural_correct"]
            pv_wf = per_example_vectors(sc,gold,tables[(wf,loc)],PK)["natural_correct"]
            for sid,a,b in zip(sids,pv_we,pv_wf):
                t=cl.setdefault(sid,[0.0,0.0,0]); t[0]+=a; t[1]+=b; t[2]+=1
                ids_pool.append(sid); va_pool.append(a); vb_pool.append(b)
        per_seed_clusters[s]=cl
    paired = paired_cluster_ci_diff(ids_pool,np.array(va_pool,float),ids_pool,np.array(vb_pool,float),draws=10000,seed=20261127)
    rng=np.random.default_rng(20261127)
    common_ids=sorted({sid for cl in per_seed_clusters.values() for sid in cl}); cpos={sid:i for i,sid in enumerate(common_ids)}; nc=len(common_ids)
    seed_arr={}
    for s,cl in per_seed_clusters.items():
        a=np.zeros(nc); b=np.zeros(nc); c=np.zeros(nc)
        for sid,v in cl.items():
            i=cpos[sid]; a[i]=v[0]; b[i]=v[1]; c[i]=v[2]
        seed_arr[s]=(a,b,c)
    draws=10000; diffs=np.empty(draws)
    for d in range(draws):
        ss=rng.choice(SEEDS,size=len(SEEDS),replace=True)
        idx=rng.integers(0,nc,size=nc)
        ta=tb=tn=0.0
        for s in ss:
            a,b,c=seed_arr[s]; ta+=a[idx].sum(); tb+=b[idx].sum(); tn+=c[idx].sum()
        diffs[d]=(ta-tb)/tn
    lo,hi=np.percentile(diffs,[2.5,97.5])
    hier={"point_pp":float(diffs.mean()*100),"ci_low_pp":float(lo*100),"ci_high_pp":float(hi*100)}
    SOUT.mkdir(parents=True,exist_ok=True)
    (SOUT/"hierarchical_report.json").write_text(json.dumps({
        "Q_definition":"E2E(E2Ewinner)-E2E(Fwinner), en-index, K=4, MAIN prereg frozen pair",
        "frozen_F":wf,"frozen_E2E":we,
        "main_interval_source":"paired_cluster_ci_pp_seed20261127",
        "paired_cluster_ci_pp_seed20261127":{k:(v*100 if k in ("point","ci_low","ci_high") else v) for k,v in paired.items()},
        "hierarchical_bootstrap_v3_shared_clusters":hier,
        "consistent":hier["ci_low_pp"]>0.0},indent=2),encoding="utf-8")
    print("paired",round(paired["point"]*100,2),[round(paired["ci_low"]*100,2),round(paired["ci_high"]*100,2)],"hier_v3",round(hier["point_pp"],2),[round(hier["ci_low_pp"],2),round(hier["ci_high_pp"],2)])
if __name__=="__main__": main()