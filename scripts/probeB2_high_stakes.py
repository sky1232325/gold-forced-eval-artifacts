"""Route B high-stakes probe: include English-only retrievers cross-lingually.

Hypothesis (mechanism-motivated, preregistered direction): English-only encoders
(bge-base-en-v1.5, e5-base-v2) applied to low-resource-language queries against an
English index have LOW coverage. Gold-forced evaluation rescues them (gold always in
candidates -> high F), but natural deployment E2E=C*A collapses. This yields a LARGE,
practically meaningful selection reversal vs multilingual retrievers -- the reality-check
that stakes <1pp in probeB could not provide.

Fixed xlmr_ce classifier (reuse outputs_v12 score matrices, seeds 42-46). Validation-only.
Configs: {bge-base-en-v1.5, e5-base-v2, multilingual-e5-base, bge-m3} x en-index x K{1,2,4,8}.
Reports divergence, advantage point + paired source-ID cluster bootstrap CI.
Output: outputs_probeB2/probeB2_summary.json
"""
from __future__ import annotations

import sys
from collections import Counter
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
OUT = ROOT / "outputs_probeB2"
SEEDS = [42, 43, 44, 45, 46]
KS = [1, 2, 4, 8]


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    OUT.mkdir(exist_ok=True)
    data, _ = prepare_data(cfg, OUT)

    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    index_loc = train_loc  # cross-lingual en-index only

    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=index_loc), device="cuda")
        r.build_index(build_index_rows(data[index_loc]))
        for loc in locales:
            res = r.retrieve(data[loc].validation, max(KS), max_K=max(KS))
            tables[(spec["name"], loc)] = (res.topk_intents, res.source_ids)
        LOG.info("probeB2 indexed %s (en-index)", spec["name"])

    configs = [(f"{sp['name']}|K{K}", sp["name"], K) for sp in specs for K in KS]

    per_seed = {}
    # store per-example natural_correct for CI: (config, locale, seed) -> (ids, vec)
    pv_store = {}
    for s in SEEDS:
        cs = {name: {"F": [], "E2E": [], "C": []} for name, *_ in configs}
        for loc in locales:
            z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_validation.npz")
            scores, gold = z["scores"], z["gold"]
            for name, sname, K in configs:
                topk, sids = tables[(sname, loc)]
                cell = compute_cell(scores, gold, topk, K, name, s, loc, sname, "G3", index_loc)
                cs[name]["F"].append(cell.F)
                cs[name]["E2E"].append(cell.E2E)
                cs[name]["C"].append(cell.C)
                pv = per_example_vectors(scores, gold, topk, K)
                pv_store[(name, loc, s)] = (sids, np.array(pv["natural_correct"]))
        macro = {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in cs.items()}
        wf = max(macro, key=lambda n: macro[n]["F"])
        we = max(macro, key=lambda n: macro[n]["E2E"])
        adv = (macro[we]["E2E"] - macro[wf]["E2E"]) * 100.0
        per_seed[s] = {"winner_F": wf, "winner_E2E": we, "divergence": wf != we,
                       "advantage_pp": adv, "macro": macro}
        LOG.info("probeB2 seed%d F=%s E2E=%s div=%s adv=%.3fpp", s, wf, we, wf != we, adv)

    div_seeds = sum(1 for s in SEEDS if per_seed[s]["divergence"])
    advs = [per_seed[s]["advantage_pp"] for s in SEEDS]
    modal_wf = Counter(per_seed[s]["winner_F"] for s in SEEDS).most_common(1)[0][0]
    modal_we = Counter(per_seed[s]["winner_E2E"] for s in SEEDS).most_common(1)[0][0]

    # pooled paired cluster CI for modal reversal pair (E2E-winner minus F-winner)
    ids_pool, va, vb = [], [], []
    for loc in locales:
        for s in SEEDS:
            ids_a, vec_a = pv_store[(modal_we, loc, s)]
            ids_b, vec_b = pv_store[(modal_wf, loc, s)]
            assert ids_a == ids_b
            ids_pool.extend(ids_a)
            va.append(vec_a)
            vb.append(vec_b)
    ci = paired_cluster_ci_diff(ids_pool, np.concatenate(va), ids_pool, np.concatenate(vb),
                                draws=10000, seed=20261126)
    ci = {k: (v * 100.0 if k in ("point", "ci_low", "ci_high") else v) for k, v in ci.items()}

    summary = {
        "design": "fixed xlmr_ce; systems = retriever(incl English-only) x en-index x K{1,2,4,8}",
        "n_configs": len(configs),
        "divergence_seeds": div_seeds,
        "mean_advantage_pp": float(np.mean(advs)),
        "per_seed_advantage_pp": dict(zip(SEEDS, advs)),
        "modal_winner_F": modal_wf,
        "modal_winner_E2E": modal_we,
        "advantage_cluster_ci_pp": ci,
        "ci_excludes_zero": ci["ci_low"] > 0.0,
        "per_seed": per_seed,
        "strong_lever": div_seeds >= 4 and float(np.mean(advs)) >= 1.0 and ci["ci_low"] > 0.0,
    }
    write_json(OUT / "probeB2_summary.json", summary)
    LOG.info("probeB2 DONE div=%d/5 mean_adv=%.3fpp CI=[%.3f,%.3f] strong=%s",
             div_seeds, float(np.mean(advs)), ci["ci_low"], ci["ci_high"], summary["strong_lever"])


if __name__ == "__main__":
    main()