"""Exp 2: realistic multilingual retriever pool + regret-vs-coverage-spread curve (en-index, val-select/test-eval).
Regret = E2E_test(E2E-winner) - E2E_test(F-winner) over random sub-pools; x-axis coverage spread (max-min C).
Output: E:\pool_outputs\regret_report.json
"""
from __future__ import annotations
import sys, json, itertools, random
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import LocaleData, Row, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell
V12 = ROOT/"outputs_v12"; CANON = ROOT/"outputs_probeB2"/"canonical_split"; OUT = Path(r"D:\pool_outputs")
SEEDS = [42,43,44,45,46]; PK = 4
POOL = [
 {"name":"multilingual-e5-small","repo":"intfloat/multilingual-e5-small","kind":"sentence_transformers","query_prefix":"query: ","passage_prefix":"passage: "},
 {"name":"multilingual-e5-base","repo":"intfloat/multilingual-e5-base","kind":"sentence_transformers","query_prefix":"query: ","passage_prefix":"passage: "},
 {"name":"multilingual-e5-large","repo":"intfloat/multilingual-e5-large","kind":"sentence_transformers","query_prefix":"query: ","passage_prefix":"passage: "},
 {"name":"bge-m3","repo":"BAAI/bge-m3","kind":"hf_dense","mode":"dense"},
 {"name":"LaBSE","repo":"sentence-transformers/LaBSE","kind":"sentence_transformers","query_prefix":"","passage_prefix":""},
 {"name":"paraphrase-multilingual-MiniLM-L12-v2","repo":"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2","kind":"sentence_transformers","query_prefix":"","passage_prefix":""},
]
LOCS = ["am-ET","my-MM","jv-ID","sw-KE"]
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT/"config"/"protocol_v1.2.yaml", encoding="utf-8"))
    data = {}
    for loc in [cfg["dataset"]["train_locale"]]+LOCS:
        ld = LocaleData(locale=loc)
        for split in ("train","validation","test"):
            for line in open(CANON/f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld, split).append(Row(**json.loads(line)))
        data[loc]=ld
    train_loc = cfg["dataset"]["train_locale"]
    scores={}
    for s in SEEDS:
        for loc in LOCS:
            for split in ("validation","test"):
                z=np.load(V12/f"scores_xlmr_ce_seed{s}_{loc}_{split}.npz"); scores[(s,loc,split)]=(z["scores"],z["gold"])
    tables={}
    for spec in POOL:
        r=DenseRetriever(dict(spec,index_locale=train_loc),device="cuda"); r.build_index(build_index_rows(data[train_loc]))
        for loc in LOCS:
            for split in ("validation","test"):
                tables[(spec["name"],loc,split)]=r.retrieve(getattr(data[loc],split),8,max_K=8).topk_intents
        del r
    import torch; torch.cuda.empty_cache()
    cell={}; cov={}
    for s in SEEDS:
        for loc in LOCS:
            sc,gold=scores[(s,loc,"test")]; scv,goldv=scores[(s,loc,"validation")]
            for sp in POOL:
                n=sp["name"]
                cell[(s,loc,n,"val")]=compute_cell(scv,goldv,tables[(n,loc,"validation")],PK,"x",s,loc,n,"G3","en")
                ct=compute_cell(sc,gold,tables[(n,loc,"test")],PK,"x",s,loc,n,"G3","en")
                cell[(s,loc,n,"test")]=ct; cov[(loc,n)]=ct.C
    rng=random.Random(20261128); points=[]
    names=[p["name"] for p in POOL]
    for loc in LOCS:
        for s in SEEDS:
            for size in (3,4):
                for _ in range(40):
                    sub=rng.sample(names,size)
                    ve={n:cell[(s,loc,n,"val")].E2E for n in sub}; vf={n:cell[(s,loc,n,"val")].F for n in sub}
                    we=max(ve,key=ve.get); wf=max(vf,key=vf.get)
                    regret=(cell[(s,loc,we,"test")].E2E-cell[(s,loc,wf,"test")].E2E)*100
                    spread=max(cov[(loc,n)] for n in sub)-min(cov[(loc,n)] for n in sub)
                    points.append({"loc":loc,"seed":s,"spread":round(spread,3),"regret_pp":round(regret,2),"div":wf!=we,"has_minilm":("paraphrase-multilingual-MiniLM-L12-v2" in sub)})
    # bins (with / without MiniLM); n = sub-pool draws (pseudo-replication), CI reported per-locale below
    bins=[(0,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5),(0.5,1.0)]
    def bin_summary(pts):
        out=[]
        for lo,hi in bins:
            sel=[p for p in pts if lo<=p["spread"]<hi]
            if sel: out.append({"spread_bin":[lo,hi],"n_draws":len(sel),"mean_regret_pp":round(float(np.mean([p["regret_pp"] for p in sel])),2),"div_rate":round(float(np.mean([p["div"] for p in sel])),3)})
        return out
    summary_with=bin_summary(points)
    summary_without=bin_summary([p for p in points if not p["has_minilm"]])
    # per-locale mean regret + bootstrap CI (resample sub-pool draws within locale)
    rng2=np.random.default_rng(20261128)
    per_locale={}
    for loc in LOCS:
        vals=np.array([p["regret_pp"] for p in points if p["loc"]==loc])
        boots=[float(np.mean(rng2.choice(vals,size=len(vals),replace=True))) for _ in range(2000)]
        per_locale[loc]={"mean_regret_pp":round(float(vals.mean()),2),"ci_low_pp":round(float(np.percentile(boots,2.5)),2),"ci_high_pp":round(float(np.percentile(boots,97.5)),2),"n_draws":len(vals)}
    full=[]
    for loc in LOCS:
        for s in SEEDS:
            ve={n:cell[(s,loc,n,"val")].E2E for n in names}; vf={n:cell[(s,loc,n,"val")].F for n in names}
            we=max(ve,key=ve.get); wf=max(vf,key=vf.get)
            full.append({"loc":loc,"seed":s,"F_winner":wf,"E2E_winner":we,"regret_pp":round((cell[(s,loc,we,"test")].E2E-cell[(s,loc,wf,"test")].E2E)*100,2)})
    rep={"design":"realistic pool regret vs coverage spread (en-index, val-select/test-eval); two curves with/without MiniLM; per-locale bootstrap CI",
         "pool":names,
         "coverage_K4":{l:{n:round(cov[(l,n)],3) for n in names} for l in LOCS},
         "bins_with_minilm":summary_with,"bins_without_minilm":summary_without,
         "per_locale_regret_ci":per_locale,"full_pool":full,"n_draws":len(points),
         "note":"bin n_draws are sub-pool draws (pseudo-replication); inference uses per-locale bootstrap CI"}
    (OUT/"regret_report.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
    (OUT/"regret_points.json").write_text(json.dumps(points),encoding="utf-8")
    print(json.dumps({"coverage":rep["coverage_K4"],"bins_with":summary_with,"bins_without":summary_without,"per_locale":per_locale},indent=2))
if __name__=="__main__": main()