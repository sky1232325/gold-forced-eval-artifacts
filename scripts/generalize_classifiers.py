"""Generalization across classifiers: does the gold-forced reversal hold for all 3 systems?

Reuse v1.2 locked score matrices for xlmr_ce / xlmr_pairwise / mbert_ce (seeds 42-46).
Candidate tables are classifier-independent (retriever property) -> build once (val+test).
Per classifier: validation selection (gold-forced F vs natural E2E) -> divergence;
one-shot test advantage of frozen winners + paired source-ID cluster CI (primary K=4).
Output: outputs_gen/classifier_generalization.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import LOG, write_json
from src.data import prepare_data, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell, per_example_vectors
from src.stats import paired_cluster_ci_diff

V12 = ROOT / "outputs_v12"
OUT = ROOT / "outputs_gen"
SEEDS = [42, 43, 44, 45, 46]
KS = [2, 4, 8]
PRIMARY_K = 4
CLASSIFIERS = ["xlmr_ce", "xlmr_pairwise", "mbert_ce"]


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    OUT.mkdir(exist_ok=True)
    data, _ = prepare_data(cfg, OUT)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]

    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            for split in ("validation", "test"):
                res = r.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS))
                tables[(spec["name"], loc, split)] = (res.topk_intents, res.source_ids)
        LOG.info("gen indexed %s (val+test)", spec["name"])

    configs = [(f"{sp['name']}|K{K}", sp["name"], K) for sp in specs for K in KS]
    report = {}
    for clf in CLASSIFIERS:
        val_macro = {s: {} for s in SEEDS}
        test_macro = {s: {} for s in SEEDS}
        pv_test = {}
        for s in SEEDS:
            for split, store in (("validation", val_macro), ("test", test_macro)):
                acc = {}
                for loc in locales:
                    z = np.load(V12 / f"scores_{clf}_seed{s}_{loc}_{split}.npz")
                    scores, gold = z["scores"], z["gold"]
                    for name, sname, K in configs:
                        topk, sids = tables[(sname, loc, split)]
                        cell = compute_cell(scores, gold, topk, K, name, s, loc, sname, "G3", train_loc)
                        acc.setdefault(name, {"F": [], "E2E": []})
                        acc[name]["F"].append(cell.F)
                        acc[name]["E2E"].append(cell.E2E)
                        if split == "test":
                            pv = per_example_vectors(scores, gold, topk, K)
                            pv_test[(name, loc, s)] = (sids, np.array(pv["natural_correct"]))
                store[s] = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in acc.items()}

        # per-K val divergence + frozen-winner test advantage
        perK = {}
        for K in KS:
            div = 0
            wf_votes, we_votes = {}, {}
            for s in SEEDS:
                m = {k: v for k, v in val_macro[s].items() if k.endswith(f"K{K}")}
                wf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
                we = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
                div += wf != we
                wf_votes[wf] = wf_votes.get(wf, 0) + 1
                we_votes[we] = we_votes.get(we, 0) + 1
            wf = max(wf_votes, key=wf_votes.get)
            we = max(we_votes, key=we_votes.get)
            advs = [(test_macro[s][we]["E2E"] - test_macro[s][wf]["E2E"]) * 100.0 for s in SEEDS]
            perK[K] = {"val_divergence_seeds": div, "frozen_F": wf, "frozen_E2E": we,
                       "mean_test_advantage_pp": float(np.mean(advs))}

        # primary K=4 test CI
        wf, we = perK[PRIMARY_K]["frozen_F"], perK[PRIMARY_K]["frozen_E2E"]
        ids_pool, va, vb = [], [], []
        for loc in locales:
            for s in SEEDS:
                ia, vva = pv_test[(we, loc, s)]
                ib, vvb = pv_test[(wf, loc, s)]
                assert ia == ib
                ids_pool.extend(ia)
                va.append(vva)
                vb.append(vvb)
        ci = paired_cluster_ci_diff(ids_pool, np.concatenate(va), ids_pool, np.concatenate(vb),
                                    draws=10000, seed=20261126)
        ci = {k: (v * 100.0 if k in ("point", "ci_low", "ci_high") else v) for k, v in ci.items()}
        report[clf] = {"per_K": perK, "K4_test_ci_pp": ci,
                       "generalizes": perK[PRIMARY_K]["val_divergence_seeds"] >= 4
                                      and perK[PRIMARY_K]["mean_test_advantage_pp"] >= 1.0
                                      and ci["ci_low"] > 0.0}
        LOG.info("gen %s K4 div=%d/5 adv=%.3fpp CIlow=%.3f gen=%s", clf,
                 perK[PRIMARY_K]["val_divergence_seeds"], perK[PRIMARY_K]["mean_test_advantage_pp"],
                 ci["ci_low"], report[clf]["generalizes"])

    n_gen = sum(1 for c in CLASSIFIERS if report[c]["generalizes"])
    write_json(OUT / "classifier_generalization.json",
               {"n_classifiers_generalizing": n_gen, "n_classifiers": len(CLASSIFIERS), "per_classifier": report})
    LOG.info("CLASSIFIER GEN DONE %d/%d generalize", n_gen, len(CLASSIFIERS))


if __name__ == "__main__":
    main()