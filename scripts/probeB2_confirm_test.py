"""Route B confirmatory: one-shot TEST evaluation of validation-frozen winners.

probeB2 (exploratory) used VALIDATION only. This opens the untouched TEST split once.
Selection is frozen from validation (per K): gold-forced winner vs natural-E2E winner.
We evaluate both frozen winners on test, report the paired source-ID cluster CI of the
natural advantage, test-side divergence, full metric table, and coverage dose-response.
Fixed xlmr_ce, reuse outputs_v12 test score matrices (seeds 42-46). No new training.
Output: outputs_probeB2/confirm_test_report.json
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
from src.stats import paired_cluster_ci_diff, dose_response_spearman

V12 = ROOT / "outputs_v12"
OUT = ROOT / "outputs_probeB2"
SEEDS = [42, 43, 44, 45, 46]
KS = [2, 4, 8]
PRIMARY_K = 4


def val_winners():
    d = json_load(OUT / "probeB2_summary.json")
    win = {}
    for K in KS:
        wf_votes, we_votes = {}, {}
        for s in SEEDS:
            m = {k: v for k, v in d["per_seed"][str(s)]["macro"].items() if k.endswith(f"K{K}")}
            wf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
            we = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
            wf_votes[wf] = wf_votes.get(wf, 0) + 1
            we_votes[we] = we_votes.get(we, 0) + 1
        win[K] = (max(wf_votes, key=wf_votes.get), max(we_votes, key=we_votes.get))
    return win


def json_load(p):
    import json
    return json.load(open(p, encoding="utf-8"))


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    data, _ = prepare_data(cfg, OUT)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]

    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            res = r.retrieve(data[loc].test, max(KS), max_K=max(KS))
            tables[(spec["name"], loc)] = (res.topk_intents, res.source_ids)
        LOG.info("confirm indexed %s (en-index, TEST)", spec["name"])

    frozen = val_winners()
    LOG.info("frozen val winners %s", frozen)

    # test metrics per config
    test_macro = {s: {} for s in SEEDS}
    pv_store = {}
    cells = []
    for s in SEEDS:
        acc = {}
        for loc in locales:
            z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            scores, gold = z["scores"], z["gold"]
            for spec in specs:
                topk, sids = tables[(spec["name"], loc)]
                for K in KS:
                    name = f"{spec['name']}|K{K}"
                    cell = compute_cell(scores, gold, topk, K, name, s, loc, spec["name"], "G3", train_loc)
                    acc.setdefault(name, {"F": [], "E2E": [], "C": []})
                    acc[name]["F"].append(cell.F)
                    acc[name]["E2E"].append(cell.E2E)
                    acc[name]["C"].append(cell.C)
                    cells.append(cell.as_dict())
                    pv = per_example_vectors(scores, gold, topk, K)
                    pv_store[(name, loc, s)] = (sids, np.array(pv["natural_correct"]))
        test_macro[s] = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in acc.items()}

    # frozen-winner test advantage per K
    results = {}
    for K in KS:
        wf, we = frozen[K]
        advs = [(test_macro[s][we]["E2E"] - test_macro[s][wf]["E2E"]) * 100.0 for s in SEEDS]
        # test-side divergence (recompute winners on test)
        div = 0
        for s in SEEDS:
            m = {k: v for k, v in test_macro[s].items() if k.endswith(f"K{K}")}
            twf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
            twe = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
            div += twf != twe
        results[K] = {"val_frozen_F_winner": wf, "val_frozen_E2E_winner": we,
                      "test_divergence_seeds": div,
                      "mean_test_advantage_pp": float(np.mean(advs)),
                      "per_seed_test_advantage_pp": dict(zip(SEEDS, advs))}

    # primary K=4 paired cluster CI on test (frozen winners)
    wf, we = frozen[PRIMARY_K]
    ids_pool, va, vb = [], [], []
    for loc in locales:
        for s in SEEDS:
            ia, vva = pv_store[(we, loc, s)]
            ib, vvb = pv_store[(wf, loc, s)]
            assert ia == ib
            ids_pool.extend(ia)
            va.append(vva)
            vb.append(vvb)
    ci = paired_cluster_ci_diff(ids_pool, np.concatenate(va), ids_pool, np.concatenate(vb),
                                draws=10000, seed=20261126)
    ci = {k: (v * 100.0 if k in ("point", "ci_low", "ci_high") else v) for k, v in ci.items()}

    dose = dose_response_spearman([c for c in cells if c["K"] == PRIMARY_K], "C", "Q", 0.05)

    report = {
        "design": "one-shot TEST confirmation of validation-frozen retrieval-config winners",
        "primary_K": PRIMARY_K,
        "per_K": results,
        "primary_advantage_cluster_ci_pp": ci,
        "ci_excludes_zero": ci["ci_low"] > 0.0,
        "dose_response_coverage_vs_Q": dose,
        "confirmed_strong": results[PRIMARY_K]["test_divergence_seeds"] >= 4
                            and results[PRIMARY_K]["mean_test_advantage_pp"] >= 1.0
                            and ci["ci_low"] > 0.0,
        "test_macro_seed42": test_macro[42],
    }
    write_json(OUT / "confirm_test_report.json", report)
    LOG.info("CONFIRM TEST K4 div=%d/5 adv=%.3fpp CI=[%.3f,%.3f] confirmed=%s",
             results[PRIMARY_K]["test_divergence_seeds"], results[PRIMARY_K]["mean_test_advantage_pp"],
             ci["ci_low"], ci["ci_high"], report["confirmed_strong"])


if __name__ == "__main__":
    main()