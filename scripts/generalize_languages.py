"""Generalization across languages: 4 additional low-resource MASSIVE locales.

Add km-KH, ta-IN, te-IN, bn-BD (probe sweet-spot) to the original 4. Reuse locked xlmr_ce
checkpoints (outputs_v12) -> inference-only scoring of the new locales (no retraining).
Build en-index candidate tables, evaluate frozen winners (gold-forced e5-base-v2 vs natural
bge-m3) on the new locales' test; report divergence + advantage + cluster CI.
Output: outputs_gen/language_generalization.json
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
from src.train import produce_scores

V12 = ROOT / "outputs_v12"
OUT = ROOT / "outputs_gen"
SEEDS = [42, 43, 44, 45, 46]
NEW_LOCALES = ["km-KH", "ta-IN", "te-IN", "bn-BD"]
KS = [2, 4, 8]
PRIMARY_K = 4
FROZEN_F = "e5-base-v2"
FROZEN_E2E = "bge-m3"


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    cfg["dataset"]["target_locales"] = NEW_LOCALES
    train_loc = cfg["dataset"]["train_locale"]
    OUT.mkdir(exist_ok=True)
    data, _ = prepare_data(cfg, OUT)
    sys_spec = next(s for s in cfg["systems"] if s["name"] == "xlmr_ce")

    need_score = any(not (OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz").exists()
                     for s in SEEDS for loc in NEW_LOCALES)
    if need_score:
        for s in SEEDS:
            ckpt = V12 / f"xlmr_ce_seed{s}.pt"
            produce_scores(sys_spec, s, ckpt, data, cfg, "cuda", OUT)
            LOG.info("langgen scored xlmr_ce seed%d on %s", s, NEW_LOCALES)
    else:
        LOG.info("reusing existing new-locale score matrices (no checkpoint needed)")

    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in NEW_LOCALES:
            for split in ("validation", "test"):
                res = r.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS))
                tables[(spec["name"], loc, split)] = (res.topk_intents, res.source_ids)
        LOG.info("langgen indexed %s", spec["name"])

    test_macro = {s: {} for s in SEEDS}
    pv_test = {}
    for s in SEEDS:
        acc = {}
        for loc in NEW_LOCALES:
            z = np.load(OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            scores, gold = z["scores"], z["gold"]
            for spec in specs:
                topk, sids = tables[(spec["name"], loc, "test")]
                for K in KS:
                    name = f"{spec['name']}|K{K}"
                    cell = compute_cell(scores, gold, topk, K, name, s, loc, spec["name"], "G3", train_loc)
                    acc.setdefault(name, {"F": [], "E2E": [], "C": []})
                    for k in ("F", "E2E", "C"):
                        acc[name][k].append(getattr(cell, k))
                    pv = per_example_vectors(scores, gold, topk, K)
                    pv_test[(name, loc, s)] = (sids, np.array(pv["natural_correct"]))
        test_macro[s] = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in acc.items()}

    perK = {}
    for K in KS:
        wf, we = f"{FROZEN_F}|K{K}", f"{FROZEN_E2E}|K{K}"
        advs = [(test_macro[s][we]["E2E"] - test_macro[s][wf]["E2E"]) * 100.0 for s in SEEDS]
        div = 0
        for s in SEEDS:
            m = {k: v for k, v in test_macro[s].items() if k.endswith(f"K{K}")}
            twf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
            twe = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
            div += twf != twe
        perK[K] = {"test_divergence_seeds": div, "mean_test_advantage_pp": float(np.mean(advs)),
                   "per_seed_adv_pp": dict(zip(SEEDS, advs))}

    wf, we = f"{FROZEN_F}|K{PRIMARY_K}", f"{FROZEN_E2E}|K{PRIMARY_K}"
    ids_pool, va, vb = [], [], []
    for loc in NEW_LOCALES:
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

    # per-locale coverage of English-only vs multilingual (mechanism check)
    cov = {}
    for loc in NEW_LOCALES:
        cov[loc] = {n: test_macro[42][n]["C"] for n in [f"{FROZEN_F}|K{PRIMARY_K}", f"{FROZEN_E2E}|K{PRIMARY_K}"]}

    report = {"new_locales": NEW_LOCALES, "primary_K": PRIMARY_K, "per_K": perK,
              "K4_test_ci_pp": ci, "ci_excludes_zero": ci["ci_low"] > 0.0,
              "coverage_seed42_K4": cov,
              "generalizes": perK[PRIMARY_K]["test_divergence_seeds"] >= 4
                             and perK[PRIMARY_K]["mean_test_advantage_pp"] >= 1.0 and ci["ci_low"] > 0.0}
    write_json(OUT / "language_generalization.json", report)
    LOG.info("LANGGEN DONE K4 div=%d/5 adv=%.3fpp CIlow=%.3f gen=%s",
             perK[PRIMARY_K]["test_divergence_seeds"], perK[PRIMARY_K]["mean_test_advantage_pp"],
             ci["ci_low"], report["generalizes"])


if __name__ == "__main__":
    main()