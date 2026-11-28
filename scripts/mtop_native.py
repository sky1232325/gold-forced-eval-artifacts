"""Exp 4: MTOP native-index + qualified-subset boundary replication (val-select/test-eval).
Pre-registered: hi/th large coverage gap -> large effect; de/es/fr medium -> medium; comparable-coverage subset <=1pp.
Output: E:\mtop_outputs\mtop_native_report.json
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"scripts"))
from src.data import canonical_dedup, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell
import mtop_experiment as me
OUT = Path(r"E:\mtop_outputs"); SEEDS = me.SEEDS; KS = me.KS; PK = 4
LOCS = ["hi", "th", "de", "es", "fr"]; MULTI = ["multilingual-e5-base", "bge-m3"]

def select_val(names, K, macro_val):
    wf_votes = {}; we_votes = {}; div = 0
    for s in SEEDS:
        m = {k: v for k, v in macro_val[s].items() if k.endswith(f"K{K}") and k.split("|")[0] in names}
        if not m: continue
        wf = max(m, key=lambda k: m[k]["F"]); we = max(m, key=lambda k: m[k]["E2E"])
        div += wf != we; wf_votes[wf] = wf_votes.get(wf, 0)+1; we_votes[we] = we_votes.get(we, 0)+1
    if not wf_votes: return None
    return max(wf_votes, key=wf_votes.get), max(we_votes, key=we_votes.get), div

def main():
    cfg = yaml.safe_load(open(ROOT/"config"/"protocol_v1.2.yaml", encoding="utf-8"))
    en_raw, en_intents = me.load_locale("en", None)
    vocab = {n: i for i, n in enumerate(sorted(en_intents))}
    en, _ = me.load_locale("en", vocab); data = {"en": en}
    for lang in LOCS:
        ld, _ = me.load_locale(lang, vocab); data[lang] = ld
    dcfg = {"dataset": {"train_locale": "en", "target_locales": LOCS, "n_intents": len(vocab)},
            "training": cfg["training"], "dedup": cfg["dedup"]}
    data, _ = canonical_dedup(data, dcfg)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    names = [s["name"] for s in specs]
    # leakage check native train/test disjoint
    leak = {}
    for loc in LOCS:
        tr, te = data[loc].train, data[loc].test
        so = set(r.source_id for r in tr) & set(r.source_id for r in te)
        sh = set(r.norm_sha for r in tr) & set(r.norm_sha for r in te)
        leak[loc] = {"sid_overlap": len(so), "sha_overlap": len(sh)}
        assert not so and not sh, f"leak {loc}"
    scores = {}
    for s in SEEDS:
        for loc in LOCS:
            for split in ("validation", "test"):
                z = np.load(OUT/f"scores_xlmr_ce_seed{s}_{loc}_{split}.npz")
                scores[(s, loc, split)] = (z["scores"], z["gold"])
    tables = {}
    for spec in specs:
        r_en = DenseRetriever(dict(spec, index_locale="en"), device="cuda"); r_en.build_index(build_index_rows(data["en"]))
        for loc in LOCS:
            for split in ("validation", "test"):
                tables[("en", spec["name"], loc, split)] = r_en.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS)).topk_intents
        del r_en
        for loc in LOCS:
            r_nat = DenseRetriever(dict(spec, index_locale=loc), device="cuda"); r_nat.build_index(build_index_rows(data[loc]))
            for split in ("validation", "test"):
                tables[("native", spec["name"], loc, split)] = r_nat.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS)).topk_intents
            del r_nat
    import torch; torch.cuda.empty_cache()
    cell = {}; cov = {m: {} for m in ("en", "native")}
    for mode in ("en", "native"):
        for s in SEEDS:
            for loc in LOCS:
                sc, gold = scores[(s, loc, "test")]; scv, goldv = scores[(s, loc, "validation")]
                for n in names:
                    for K in KS:
                        cell[(mode, s, loc, n, K, "val")] = compute_cell(scv, goldv, tables[(mode, n, loc, "validation")], K, "x", s, loc, n, "G3", mode)
                        ct = compute_cell(sc, gold, tables[(mode, n, loc, "test")], K, "x", s, loc, n, "G3", mode)
                        cell[(mode, s, loc, n, K, "test")] = ct
                        if K == PK: cov[mode].setdefault(n, {})[loc] = ct.C
    macro_val = {m: {s: {} for s in SEEDS} for m in ("en", "native")}; macro_test = {m: {s: {} for s in SEEDS} for m in ("en", "native")}
    for mode in ("en", "native"):
        for s in SEEDS:
            for n in names:
                for K in KS:
                    key = f"{n}|K{K}"
                    macro_val[mode][s][key] = {"F": float(np.mean([cell[(mode, s, l, n, K, "val")].F for l in LOCS])), "E2E": float(np.mean([cell[(mode, s, l, n, K, "val")].E2E for l in LOCS]))}
                    macro_test[mode][s][key] = {"F": float(np.mean([cell[(mode, s, l, n, K, "test")].F for l in LOCS])), "E2E": float(np.mean([cell[(mode, s, l, n, K, "test")].E2E for l in LOCS]))}
    report = {"dataset": "MTOP", "leakage_check": leak, "per_K": {}}
    for K in KS:
        entry = {}
        for mode in ("en", "native"):
            for label, subset in (("all4", names), ("multilingual_only", MULTI)):
                sel = select_val(subset, K, macro_val[mode])
                if sel is None: continue
                wf, we, div = sel
                advs = [(macro_test[mode][s][we]["E2E"]-macro_test[mode][s][wf]["E2E"])*100 for s in SEEDS]
                entry[f"{mode}_{label}"] = {"F_winner": wf.split("|")[0], "E2E_winner": we.split("|")[0], "div": div, "mean_adv_pp": round(float(np.mean(advs)), 2)}
        report["per_K"][f"K{K}"] = entry
    # per-locale qualified subset (native val C>=0.5)
    qual = {}
    for loc in LOCS:
        qs = [n for n in names if cov["native"][n][loc] >= 0.5]
        if len(qs) >= 2:
            advs = []
            for s in SEEDS:
                ve = {n: cell[("native", s, loc, n, PK, "val")].E2E for n in qs}; vf = {n: cell[("native", s, loc, n, PK, "val")].F for n in qs}
                we = max(ve, key=ve.get); wf = max(vf, key=vf.get)
                advs.append((cell[("native", s, loc, we, PK, "test")].E2E-cell[("native", s, loc, wf, PK, "test")].E2E)*100)
            qual[loc] = {"subset": qs, "mean_adv_pp": round(float(np.mean(advs)), 2)}
    report["qualified_subset"] = qual
    report["per_locale_coverage_native"] = {n: {l: round(cov["native"][n][l], 3) for l in LOCS} for n in names}
    report["boundary_confirmed"] = all(abs(v["mean_adv_pp"]) <= 1.0 for v in qual.values()) if qual else None
    (Path(r"D:\mtop_native_out")/"mtop_native_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"K4": report["per_K"]["K4"], "qualified_subset": qual, "boundary_confirmed": report["boundary_confirmed"]}, indent=2))
if __name__ == "__main__": main()