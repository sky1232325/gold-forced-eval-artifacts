"""Extras: Table 2 (test seed-mean C/F/E, 4 retrievers x k{2,4,8}, en-index) +
native multilingual-only per-seed divergence cost (MASSIVE). Outputs D:\extras_outputs\*.json"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import LocaleData, Row, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell
V12 = ROOT/"outputs_v12"; CANON = ROOT/"outputs_probeB2"/"canonical_split"; OUT = ROOT/"outputs"/"extras_outputs"
SEEDS=[42,43,44,45,46]; KS=[2,4,8]; MULTI=["multilingual-e5-base","bge-m3"]
def main():
    OUT.mkdir(parents=True, exist_ok=True)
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
    names=[s["name"] for s in specs]
    scores={}
    for s in SEEDS:
        for loc in locales:
            for split in ("validation","test"):
                z=np.load(V12/f"scores_xlmr_ce_seed{s}_{loc}_{split}.npz"); scores[(s,loc,split)]=(z["scores"],z["gold"])
    # en-index tables (test+val) for all 4
    ten={}
    for spec in specs:
        r=DenseRetriever(dict(spec,index_locale=tl),device="cuda"); r.build_index(build_index_rows(data[tl]))
        for loc in locales:
            for split in ("validation","test"):
                ten[(spec["name"],loc,split)]=r.retrieve(getattr(data[loc],split),max(KS),max_K=max(KS)).topk_intents
        del r
    import torch; torch.cuda.empty_cache()
    # Table 2: test seed-mean macro C/F/E
    tab={}
    for n in names:
        for K in KS:
            per_seed=[]
            for s in SEEDS:
                cs=[]; fs=[]; es=[]
                for loc in locales:
                    sc,gold=scores[(s,loc,"test")]
                    c=compute_cell(sc,gold,ten[(n,loc,"test")],K,"x",s,loc,n,"G3","en")
                    cs.append(c.C); fs.append(c.F); es.append(c.E2E)
                per_seed.append((float(np.mean(cs)),float(np.mean(fs)),float(np.mean(es))))
            a=np.mean(per_seed,axis=0)
            tab[f"{n}|K{K}"]={"C":round(a[0],4),"F":round(a[1],4),"E":round(a[2],4)}
    (OUT/"table2.json").write_text(json.dumps(tab,indent=2),encoding="utf-8")
    # native multilingual-only per-seed divergence cost
    tnat={}
    for n in MULTI:
        spec=next(s for s in specs if s["name"]==n)
        for loc in locales:
            r=DenseRetriever(dict(spec,index_locale=loc),device="cuda"); r.build_index(build_index_rows(data[loc]))
            for split in ("validation","test"):
                tnat[(n,loc,split)]=r.retrieve(getattr(data[loc],split),max(KS),max_K=max(KS)).topk_intents
            del r
    import torch; torch.cuda.empty_cache()
    K=4
    detail=[]
    for s in SEEDS:
        val={n:{"F":float(np.mean([compute_cell(*scores[(s,l,"validation")],tnat[(n,l,"validation")],K,"x",s,l,n,"G3","native").F for l in locales])),
                "E2E":float(np.mean([compute_cell(*scores[(s,l,"validation")],tnat[(n,l,"validation")],K,"x",s,l,n,"G3","native").E2E for l in locales]))} for n in MULTI}
        wf=max(val,key=lambda n:val[n]["F"]); we=max(val,key=lambda n:val[n]["E2E"])
        adv=(float(np.mean([compute_cell(*scores[(s,l,"test")],tnat[(we,l,"test")],K,"x",s,l,we,"G3","native").E2E for l in locales]))
             -float(np.mean([compute_cell(*scores[(s,l,"test")],tnat[(wf,l,"test")],K,"x",s,l,wf,"G3","native").E2E for l in locales])))*100
        detail.append({"seed":s,"F_winner":wf,"E2E_winner":we,"divergent":wf!=we,"adv_pp":round(adv,2)})
    div=[d["adv_pp"] for d in detail if d["divergent"]]
    rep={"per_seed":detail,"divergence_seeds":sum(d["divergent"] for d in detail),
         "mean_adv_all_pp":round(float(np.mean([d["adv_pp"] for d in detail])),2),
         "mean_adv_on_divergent_seeds_pp":round(float(np.mean(div)),2) if div else 0.0}
    (OUT/"native_multi_detail.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
    print(json.dumps({"table2_sample":{k:tab[k] for k in list(tab)[:4]},"native_multi":rep},indent=2))
if __name__=="__main__": main()