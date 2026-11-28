"""Exp1 native-index control + Exp2 qualified-subset + Exp3 hierarchical bootstrap. (BUGFIX v2)

Fixes vs v1:
 Bug B: winners selected on VALIDATION macro, advantage evaluated on TEST macro (val-freeze->test-once).
 Bug A: Exp2 qualified subset computed from PER-LOCALE cells (not 4-locale macro).
 Bug C: Exp3 hierarchical uses the MAIN prereg frozen K4 pair (F=e5-base-v2, E2E=multilingual-e5-base).
 Leakage check: native index built only from target-locale TRAIN; assert train/test source_id & norm_sha disjoint.
Outputs: E:\native_outputs\native_index_report.json, E:\stats_outputs\hierarchical_report.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import LOG, write_json
from src.data import Row, LocaleData, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell, per_example_vectors
from src.stats import paired_cluster_ci_diff

V12 = ROOT / "outputs_v12"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
NOUT = ROOT/"outputs"/"native_outputs"; SOUT = ROOT/"outputs"/"stats_outputs"
KS = [2, 4, 8]; PK = 4
SEEDS = [42, 43, 44, 45, 46]
MULTI = ["multilingual-e5-base", "bge-m3"]
MAIN_F, MAIN_E2E = "e5-base-v2", "multilingual-e5-base"   # prereg frozen K4 pair (confirm_test)


def load_canonical(cfg):
    locales = [cfg["dataset"]["train_locale"]] + list(cfg["dataset"]["target_locales"])
    data = {}
    for loc in locales:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            for line in open(CANON / f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld, split).append(Row(**json.loads(line)))
        data[loc] = ld
    return data


def select_val(names, K, macro_val):
    div = 0; wf_votes = {}; we_votes = {}
    for s in SEEDS:
        m = {k: v for k, v in macro_val[s].items() if k.endswith(f"K{K}") and k.split("|")[0] in names}
        if not m:
            continue
        wf = max(m, key=lambda k: m[k]["F"]); we = max(m, key=lambda k: m[k]["E2E"])
        div += wf != we
        wf_votes[wf] = wf_votes.get(wf, 0) + 1; we_votes[we] = we_votes.get(we, 0) + 1
    if not wf_votes:
        return None
    return max(wf_votes, key=wf_votes.get), max(we_votes, key=we_votes.get), div


def main():
    NOUT.mkdir(parents=True, exist_ok=True); SOUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]; train_loc = cfg["dataset"]["train_locale"]
    data = load_canonical(cfg)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    names = [s["name"] for s in specs]

    # leakage check: native index uses only target-locale train
    leak = {}
    for loc in locales:
        tr, te = data[loc].train, data[loc].test
        sid_overlap = set(r.source_id for r in tr) & set(r.source_id for r in te)
        sha_overlap = set(r.norm_sha for r in tr) & set(r.norm_sha for r in te)
        leak[loc] = {"train_n": len(tr), "test_n": len(te),
                     "source_id_overlap": len(sid_overlap), "norm_sha_overlap": len(sha_overlap)}
        assert not sid_overlap and not sha_overlap, f"native index leakage in {loc}"
    LOG.info("leakage check passed (train/test disjoint)")

    scores = {}
    for s in SEEDS:
        for loc in locales:
            for split in ("validation", "test"):
                z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_{split}.npz")
                scores[(s, loc, split)] = (z["scores"], z["gold"], z["source_ids"])

    tables = {}
    for spec in specs:
        r_en = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r_en.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            for split in ("validation", "test"):
                tables[("en", spec["name"], loc, split)] = r_en.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS)).topk_intents
        del r_en
        for loc in locales:
            r_nat = DenseRetriever(dict(spec, index_locale=loc), device="cuda")
            r_nat.build_index(build_index_rows(data[loc]))   # train only
            for split in ("validation", "test"):
                tables[("native", spec["name"], loc, split)] = r_nat.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS)).topk_intents
            del r_nat
        LOG.info("indexed en+native %s", spec["name"])
    import torch; torch.cuda.empty_cache()

    # per-locale cells for val and test, all K
    cell = {}
    cov = {mode: {} for mode in ("en", "native")}
    for mode in ("en", "native"):
        for s in SEEDS:
            for loc in locales:
                sc, gold, sids = scores[(s, loc, "test")]
                scv, goldv, _ = scores[(s, loc, "validation")]
                for n in names:
                    for K in KS:
                        cell[(mode, s, loc, n, K, "val")] = compute_cell(scv, goldv, tables[(mode, n, loc, "validation")], K, "x", s, loc, n, "G3", mode)
                        ct = compute_cell(sc, gold, tables[(mode, n, loc, "test")], K, "x", s, loc, n, "G3", mode)
                        cell[(mode, s, loc, n, K, "test")] = ct
                        if K == PK:
                            cov[mode].setdefault(n, {})[loc] = ct.C
    # macros over locales, separate val/test
    macro_val = {m: {s: {} for s in SEEDS} for m in ("en", "native")}
    macro_test = {m: {s: {} for s in SEEDS} for m in ("en", "native")}
    for mode in ("en", "native"):
        for s in SEEDS:
            for n in names:
                for K in KS:
                    key = f"{n}|K{K}"
                    macro_val[mode][s][key] = {"F": float(np.mean([cell[(mode, s, l, n, K, "val")].F for l in locales])),
                                               "E2E": float(np.mean([cell[(mode, s, l, n, K, "val")].E2E for l in locales]))}
                    macro_test[mode][s][key] = {"F": float(np.mean([cell[(mode, s, l, n, K, "test")].F for l in locales])),
                                                "E2E": float(np.mean([cell[(mode, s, l, n, K, "test")].E2E for l in locales]))}

    report = {"design": "native-index control + qualified subset (BUGFIX v2: val-select/test-eval, per-locale subset)",
              "leakage_check": leak, "per_K": {}}
    for K in KS:
        entry = {}
        for mode in ("en", "native"):
            for label, subset in (("all4", names), ("multilingual_only", MULTI)):
                sel = select_val(subset, K, macro_val[mode])
                if sel is None:
                    continue
                wf, we, div = sel
                advs = [(macro_test[mode][s][we]["E2E"] - macro_test[mode][s][wf]["E2E"]) * 100 for s in SEEDS]
                entry[f"{mode}_{label}"] = {"divergence_seeds": div, "frozen_F": wf, "frozen_E2E": we,
                                            "mean_test_advantage_pp": float(np.mean(advs))}
        report["per_K"][K] = entry
    report["coverage_K4"] = cov

    # Exp2 per-locale qualified subset (native C>=0.5), val-select/test-eval, K=4
    subset = {}
    for loc in locales:
        qual = [n for n in names if cov["native"][n][loc] >= 0.5]
        div = 0; advs = []
        for s in SEEDS:
            mv = {n: cell[("native", s, loc, n, PK, "val")] for n in qual}
            if len(mv) < 2:
                continue
            wf = max(mv, key=lambda n: mv[n].F); we = max(mv, key=lambda n: mv[n].E2E)
            div += wf != we
            advs.append((cell[("native", s, loc, we, PK, "test")].E2E - cell[("native", s, loc, wf, PK, "test")].E2E) * 100)
        subset[loc] = {"qualified": qual, "divergence_seeds": div,
                       "mean_adv_pp": float(np.mean(advs)) if advs else None}
    report["qualified_subset_native_K4"] = subset
    write_json(NOUT / "native_index_report.json", report)
    LOG.info("NATIVE v2 K4 en_all=%s native_all=%s native_multi=%s",
             report["per_K"][PK].get("en_all4"), report["per_K"][PK].get("native_all4"),
             report["per_K"][PK].get("native_multilingual_only"))

    # Exp3 hierarchical on MAIN prereg frozen pair (e5 vs mE5), en-index, K=4
    wf, we = MAIN_F, MAIN_E2E
    per_seed_clusters = {}; ids_pool = []; va_pool = []; vb_pool = []
    for s in SEEDS:
        cl = {}
        for loc in locales:
            sc, gold, sids = scores[(s, loc, "test")]
            pv_we = per_example_vectors(sc, gold, tables[("en", we, loc, "test")], PK)["natural_correct"]
            pv_wf = per_example_vectors(sc, gold, tables[("en", wf, loc, "test")], PK)["natural_correct"]
            for sid, a, b in zip(sids, pv_we, pv_wf):
                t = cl.setdefault(sid, [0.0, 0.0, 0]); t[0] += a; t[1] += b; t[2] += 1
                ids_pool.append(sid); va_pool.append(a); vb_pool.append(b)
        per_seed_clusters[s] = cl
    paired = paired_cluster_ci_diff(ids_pool, np.array(va_pool, float), ids_pool, np.array(vb_pool, float),
                                    draws=10000, seed=20261127)
    rng = np.random.default_rng(20261127)
    seed_arr = {s: (np.array([v[0] for v in cl.values()]), np.array([v[1] for v in cl.values()]),
                    np.array([v[2] for v in cl.values()])) for s, cl in per_seed_clusters.items()}
    draws = 10000; diffs = np.empty(draws)
    for d in range(draws):
        ss = rng.choice(SEEDS, size=len(SEEDS), replace=True)
        ta = tb = tn = 0.0
        for s in ss:
            a, b, c = seed_arr[s]
            idx = rng.integers(0, len(c), size=len(c))
            ta += a[idx].sum(); tb += b[idx].sum(); tn += c[idx].sum()
        diffs[d] = (ta - tb) / tn
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    hier = {"point_pp": float(diffs.mean() * 100), "ci_low_pp": float(lo * 100), "ci_high_pp": float(hi * 100)}
    write_json(SOUT / "hierarchical_report.json", {
        "Q_definition": "E2E(E2Ewinner)-E2E(Fwinner), en-index, K=4, MAIN prereg frozen pair",
        "frozen_F": wf, "frozen_E2E": we,
        "paired_cluster_ci_pp_seed20261127": {k: (v * 100 if k in ("point", "ci_low", "ci_high") else v) for k, v in paired.items()},
        "hierarchical_bootstrap_seeds_then_clusters": hier,
        "consistent": hier["ci_low_pp"] > 0.0})
    LOG.info("HIER v2 (e5 vs mE5) paired=%.2f[%.2f,%.2f] hier=%.2f[%.2f,%.2f]", paired["point"] * 100,
             paired["ci_low"] * 100, paired["ci_high"] * 100, hier["point_pp"], hier["ci_low_pp"], hier["ci_high_pp"])


if __name__ == "__main__":
    main()