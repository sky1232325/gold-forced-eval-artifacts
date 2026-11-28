"""Route B cheap feasibility probe: retrieval-CONFIG selection reality-check.

Fix the classifier (reuse locked xlmr_ce checkpoints' score matrices from outputs_v12).
Treat each retrieval configuration (retriever x index-language x top-k) as a "system"
being selected -- this mirrors REIC's retriever/top-k selection conclusions.

Mechanism that can produce reversal: gold-forced F ranks configs by conditional accuracy A
(gold always present, coverage removed); natural E2E = C*A ranks by coverage too. Configs
with high A but low C can win under F yet lose under E2E -> selection divergence.

Validation-only. No new training. Reuses frozen pipeline (data/retrievers/metrics).
Output: outputs_probeB/probeB_summary.json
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
from src.metrics import compute_cell

V12 = ROOT / "outputs_v12"
OUT = ROOT / "outputs_probeB"
SEEDS = [42, 43, 44, 45, 46]
KS = [4, 8, 16]


def main():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    OUT.mkdir(exist_ok=True)
    data, _ = prepare_data(cfg, OUT)

    specs = cfg["retrievers"]["G3"]["models"]
    # config name -> (spec, index_locale)
    index_options = [("en", train_loc)] + [("same", loc) for loc in locales]

    # Build candidate tables: (spec_name, index_locale, locale) -> topk (validation, max_K=32)
    tables = {}
    for spec in specs:
        for tag, index_loc in index_options:
            r = DenseRetriever(dict(spec, index_locale=index_loc), device="cuda")
            r.build_index(build_index_rows(data[index_loc]))
            for loc in locales:
                res = r.retrieve(data[loc].validation, max(KS), max_K=max(KS))
                tables[(spec["name"], index_loc, loc)] = res.topk_intents
            LOG.info("probeB indexed %s index=%s", spec["name"], index_loc)

    # config list
    configs = []
    for spec in specs:
        for tag, index_loc in index_options:
            for K in KS:
                configs.append((f"{spec['name']}|{tag}|K{K}", spec["name"], index_loc, K))

    # per seed: macro F / E2E / C over locales for each config
    per_seed = {}
    for s in SEEDS:
        cfg_scores = {name: {"F": [], "E2E": [], "C": [], "A": []} for name, *_ in configs}
        for loc in locales:
            z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_validation.npz")
            scores, gold = z["scores"], z["gold"]
            for name, sname, index_loc, K in configs:
                topk = tables[(sname, index_loc, loc)]
                cell = compute_cell(scores, gold, topk, K, name, s, loc, sname, "G3", index_loc)
                cfg_scores[name]["F"].append(cell.F)
                cfg_scores[name]["E2E"].append(cell.E2E)
                cfg_scores[name]["C"].append(cell.C)
                cfg_scores[name]["A"].append(cell.A)
        macro = {name: {k: float(np.mean(v)) for k, v in d.items()} for name, d in cfg_scores.items()}
        win_F = max(macro, key=lambda n: macro[n]["F"])
        win_E2E = max(macro, key=lambda n: macro[n]["E2E"])
        adv_pp = (macro[win_E2E]["E2E"] - macro[win_F]["E2E"]) * 100.0
        per_seed[s] = {
            "winner_gold_forced": win_F,
            "winner_natural_e2e": win_E2E,
            "divergence": win_F != win_E2E,
            "natural_advantage_pp": adv_pp,
            "macro": macro,
        }
        LOG.info("probeB seed%d F-win=%s E2E-win=%s div=%s adv=%.3fpp",
                 s, win_F, win_E2E, win_F != win_E2E, adv_pp)

    div_seeds = sum(1 for s in SEEDS if per_seed[s]["divergence"])
    advs = [per_seed[s]["natural_advantage_pp"] for s in SEEDS]
    # locale-level divergence (macro over seeds) for secondary check
    summary = {
        "design": "fixed xlmr_ce classifier; systems = retriever x index-language x top-k",
        "n_configs": len(configs),
        "divergence_seeds": div_seeds,
        "mean_natural_advantage_pp": float(np.mean(advs)),
        "per_seed_advantage_pp": dict(zip(SEEDS, advs)),
        "per_seed": per_seed,
        "feasible_for_routeB": div_seeds >= 4 and float(np.mean(advs)) >= 1.0,
    }
    write_json(OUT / "probeB_summary.json", summary)
    LOG.info("probeB DONE divergence_seeds=%d mean_adv=%.3fpp feasible=%s",
             div_seeds, float(np.mean(advs)), summary["feasible_for_routeB"])


if __name__ == "__main__":
    main()