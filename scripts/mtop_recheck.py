"""MTOP recheck: resolve 25.47 (macro-mean) vs 25.67 (pooled per-example) and fix coverage pairing.

Recompute high-resource (de/es/fr) K4 Q from per-example natural_correct of the ACTUAL frozen
winners (F=bge-base-en-v1.5, E2E=bge-m3): pooled cluster-bootstrap point/CI (seed 20261126) and
macro-mean-over-locales. Recompute coverage K4 for bge-base-en-v1.5 / bge-m3 / e5-base-v2 so the
dose-response pairing matches the winners. Add high-resource group back as dose-response boundary.
Output: E:\mtop_outputs\mtop_recheck.json
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.common import LOG, write_json
from src.data import canonical_dedup, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell, per_example_vectors
from src.stats import paired_cluster_ci_diff
import mtop_experiment as me

OUT = Path(r"E:\mtop_outputs")
SEEDS = me.SEEDS; KS = me.KS; PK = 4


def main():
    base_cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    en_raw, en_intents = me.load_locale("en", None)
    vocab = {n: i for i, n in enumerate(sorted(en_intents))}
    en, _ = me.load_locale("en", vocab)
    data = {"en": en}
    for lang in ["hi", "th", "de", "es", "fr"]:
        ld, _ = me.load_locale(lang, vocab); data[lang] = ld
    cfg = {"dataset": {"train_locale": "en", "target_locales": ["hi", "th", "de", "es", "fr"],
                       "n_intents": len(vocab)}, "training": base_cfg["training"], "dedup": base_cfg["dedup"]}
    data, _ = canonical_dedup(data, cfg)
    specs = base_cfg["retrievers"]["G1"]["models"] + base_cfg["retrievers"]["G3"]["models"]
    targets = cfg["dataset"]["target_locales"]
    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale="en"), device="cuda")
        r.build_index(build_index_rows(data["en"]))
        for loc in targets:
            res = r.retrieve(data[loc].test, max(KS), max_K=max(KS))
            tables[(spec["name"], loc)] = (res.topk_intents, res.source_ids)
        del r
    import torch; torch.cuda.empty_cache()

    groups = {"low_resource_hi_th": ["hi", "th"], "high_resource_de_es_fr": ["de", "es", "fr"]}
    report = {}
    for gname, locales in groups.items():
        # frozen winners from val (recompute quickly) -> use known F=bge-base-en, E2E=bge-m3
        wf, we = "bge-base-en-v1.5", "bge-m3"
        ids_pool = []; va = []; vb = []; macro_advs = []
        cov = {l: {} for l in locales}
        for s in SEEDS:
            e_we = []; e_wf = []
            for loc in locales:
                z = np.load(OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
                sc, gold = z["scores"], z["gold"]
                tk_we, sids = tables[(we, loc)]; tk_wf, _ = tables[(wf, loc)]
                pwe = np.array(per_example_vectors(sc, gold, tk_we, PK)["natural_correct"])
                pwf = np.array(per_example_vectors(sc, gold, tk_wf, PK)["natural_correct"])
                ids_pool.extend(sids); va.append(pwe); vb.append(pwf)
                e_we.append(pwe.mean()); e_wf.append(pwf.mean())
                for n in ["bge-base-en-v1.5", "bge-m3", "e5-base-v2"]:
                    c = compute_cell(sc, gold, tables[(n, loc)][0], PK, "x", s, loc, n, "G3", "en")
                    cov[loc].setdefault(n, []).append(c.C)
            macro_advs.append((np.mean(e_we) - np.mean(e_wf)) * 100)
        ci = paired_cluster_ci_diff(ids_pool, np.concatenate(va), ids_pool, np.concatenate(vb),
                                    draws=10000, seed=20261126)
        report[gname] = {
            "frozen_F": wf, "frozen_E2E": we,
            "pooled_perexample_Q_pp": ci["point"] * 100,
            "pooled_cluster_ci_pp": [ci["ci_low"] * 100, ci["ci_high"] * 100],
            "macro_mean_over_locales_pp": float(np.mean(macro_advs)),
            "coverage_K4_actual_winners": {l: {n: float(np.mean(v)) for n, v in d.items()} for l, d in cov.items()},
        }
        LOG.info("MTOP recheck %s pooled=%.4f CI[%.4f,%.4f] macro=%.4f", gname, ci["point"] * 100,
                 ci["ci_low"] * 100, ci["ci_high"] * 100, np.mean(macro_advs))
    write_json(OUT / "mtop_recheck.json", report)


if __name__ == "__main__":
    main()