"""Bulletproof confirmation: fresh held-out seeds 47-51 (never used in any probe).

Train xlmr_ce on en-US for seeds 47-51, lock by val full-space acc, produce test scores.
Build en-index test candidate tables for the 4 retrievers. Evaluate the validation-frozen
winners (gold-forced: e5-base-v2 ; natural: bge-m3) on test for the fresh seeds; report
divergence, advantage point + paired source-ID cluster CI, dose-response.
Output: outputs_v21/heldout_confirm_report.json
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
from src.train import train_one, produce_scores

OUT = ROOT / "outputs_v21"
SEEDS = [47, 48, 49, 50, 51]
KS = [2, 4, 8]
PRIMARY_K = 4
FROZEN_F = "e5-base-v2"      # validation gold-forced winner (probeB2)
FROZEN_E2E = "bge-m3"        # validation natural winner (probeB2)


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    OUT.mkdir(exist_ok=True)
    data, _ = prepare_data(cfg, OUT)
    sys_spec = next(s for s in cfg["systems"] if s["name"] == "xlmr_ce")

    # train fresh seeds + produce scores (skip if score matrices already exist; K-bug rerun)
    need_train = any(not (OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz").exists()
                     for s in SEEDS for loc in locales)
    if need_train:
        for s in SEEDS:
            info = train_one(sys_spec, s, data[train_loc].train, data[train_loc].validation, cfg, "cuda", OUT)
            produce_scores(sys_spec, s, Path(info["checkpoint"]), data, cfg, "cuda", OUT)
            LOG.info("heldout trained xlmr_ce seed%d val_acc=%.4f", s, info["best_val_acc"])
    else:
        LOG.info("reusing existing heldout score matrices (no retraining)")

    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            res = r.retrieve(data[loc].test, max(KS), max_K=max(KS))
            tables[(spec["name"], loc)] = (res.topk_intents, res.source_ids)
        LOG.info("heldout indexed %s (TEST)", spec["name"])

    test_macro = {s: {} for s in SEEDS}
    pv_store = {}
    cells = []
    for s in SEEDS:
        acc = {}
        for loc in locales:
            z = np.load(OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            scores, gold = z["scores"], z["gold"]
            for spec in specs:
                topk, sids = tables[(spec["name"], loc)]
                for K in KS:
                    name = f"{spec['name']}|K{K}"
                    cell = compute_cell(scores, gold, topk, K, name, s, loc, spec["name"], "G3", train_loc)
                    acc.setdefault(name, {"F": [], "E2E": [], "C": []})
                    for k in ("F", "E2E", "C"):
                        acc[name][k].append(getattr(cell, k))
                    cells.append(cell.as_dict())
                    pv = per_example_vectors(scores, gold, topk, K)
                    pv_store[(name, loc, s)] = (sids, np.array(pv["natural_correct"]))
        test_macro[s] = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in acc.items()}

    results = {}
    for K in KS:
        wf, we = f"{FROZEN_F}|K{K}", f"{FROZEN_E2E}|K{K}"
        advs = [(test_macro[s][we]["E2E"] - test_macro[s][wf]["E2E"]) * 100.0 for s in SEEDS]
        div = 0
        for s in SEEDS:
            m = {k: v for k, v in test_macro[s].items() if k.endswith(f"K{K}")}
            twf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
            twe = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
            div += twf != twe
        results[K] = {"test_divergence_seeds": div, "mean_test_advantage_pp": float(np.mean(advs)),
                      "per_seed_test_advantage_pp": dict(zip(SEEDS, advs))}

    wf, we = f"{FROZEN_F}|K{PRIMARY_K}", f"{FROZEN_E2E}|K{PRIMARY_K}"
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
        "design": "fresh held-out seeds 47-51, one-shot TEST, validation-frozen winners",
        "seeds": SEEDS, "primary_K": PRIMARY_K,
        "frozen_F_winner": FROZEN_F, "frozen_E2E_winner": FROZEN_E2E,
        "per_K": results,
        "primary_advantage_cluster_ci_pp": ci,
        "ci_excludes_zero": ci["ci_low"] > 0.0,
        "dose_response_coverage_vs_Q": dose,
        "confirmed_strong": results[PRIMARY_K]["test_divergence_seeds"] >= 4
                            and results[PRIMARY_K]["mean_test_advantage_pp"] >= 1.0 and ci["ci_low"] > 0.0,
    }
    write_json(OUT / "heldout_confirm_report.json", report)
    LOG.info("HELDOUT CONFIRM K4 div=%d/5 adv=%.3fpp CI=[%.3f,%.3f] confirmed=%s",
             results[PRIMARY_K]["test_divergence_seeds"], results[PRIMARY_K]["mean_test_advantage_pp"],
             ci["ci_low"], ci["ci_high"], report["confirmed_strong"])


if __name__ == "__main__":
    main()