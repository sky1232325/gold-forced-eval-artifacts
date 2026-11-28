"""Second-dataset experiment: MTOP (independent of MASSIVE).

Same frozen protocol as Route B: train xlmr_ce on en train (5 seeds), checkpoint by en eval
full-space acc, retrieval-config systems (4 retrievers x en-index x K{2,4,8}), validation
selection gold-forced F vs natural E2E, one-shot test of frozen winners + cluster CI.

Primary regime: hi/th (non-Latin, lower-resource -> low coverage expected).
Boundary regime: de/es/fr (high-resource -> weaker effect expected, dose-response consistency).
Parallel utterance IDs used as bootstrap clusters. Output: outputs_mtop/mtop_report.json
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import LOG, write_json, text_sha256
from src.data import LocaleData, Row, canonical_dedup, build_index_rows
from src.retrievers import DenseRetriever
from src.metrics import compute_cell, per_example_vectors
from src.stats import paired_cluster_ci_diff
from src.train import train_one, produce_scores

MTOP = ROOT / "data" / "mtop" / "mtop"
OUT = ROOT/"outputs"/"mtop_outputs"  # D盘满，输出写E盘(22GB空闲)；模型仍从D盘只读加载
SEEDS = [42, 43, 44, 45, 46]
KS = [2, 4, 8]
PRIMARY_K = 4
GROUPS = {"low_resource": ["hi", "th"], "high_resource": ["de", "es", "fr"]}


def load_locale(lang: str, vocab: dict | None):
    ld = LocaleData(locale=lang)
    split_map = {"train": "train", "eval": "validation", "test": "test"}
    new_intents = set()
    for fn, split in split_map.items():
        p = MTOP / lang / f"{fn}.txt"
        with open(p, encoding="utf-8") as f:
            for line in csv.reader(f, delimiter="\t"):
                if len(line) < 6:
                    continue
                uid, intent, _slots, utt, _domain, _loc = line[0], line[1], line[2], line[3], line[4], line[5]
                if vocab is None:
                    if intent not in new_intents:
                        new_intents.add(intent)
                    idx = -1
                else:
                    idx = vocab.get(intent, -1)
                if idx == -1 and vocab is not None:
                    continue  # intent unseen in en train; report count separately
                getattr(ld, split).append(Row(source_id=uid, locale=lang, partition=split,
                                              intent=idx, utt=utt, norm_sha=text_sha256(utt)))
    return ld, new_intents


def main():
    OUT.mkdir(exist_ok=True)
    base_cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))

    en_raw, en_intents = load_locale("en", None)
    vocab = {name: i for i, name in enumerate(sorted(en_intents))}
    n_intents = len(vocab)
    LOG.info("MTOP en intents=%d train=%d", n_intents, len(en_raw.train))
    # rebuild en with indices
    en, _ = load_locale("en", vocab)
    data = {"en": en}
    dropped = {}
    for lang in ["hi", "th", "de", "es", "fr"]:
        ld, _ = load_locale(lang, vocab)
        data[lang] = ld
        LOG.info("MTOP %s train=%d val=%d test=%d", lang, len(ld.train), len(ld.validation), len(ld.test))

    cfg = {"dataset": {"train_locale": "en", "target_locales": ["hi", "th", "de", "es", "fr"],
                       "n_intents": n_intents},
           "training": base_cfg["training"],
           "dedup": base_cfg["dedup"]}
    data, dedup_report = canonical_dedup(data, cfg)
    write_json(OUT / "dedup_report.json", dedup_report)
    sys_spec = next(s for s in base_cfg["systems"] if s["name"] == "xlmr_ce")

    _targets = ["hi", "th", "de", "es", "fr"]
    need_train = any(not (OUT / f"scores_xlmr_ce_seed{s}_{loc}_test.npz").exists()
                     for s in SEEDS for loc in _targets)
    if need_train:
        for s in SEEDS:
            info = train_one(sys_spec, s, data["en"].train, data["en"].validation, cfg, "cuda", OUT)
            produce_scores(sys_spec, s, Path(info["checkpoint"]), data, cfg, "cuda", OUT)
            LOG.info("mtop trained seed%d val_acc=%.4f", s, info["best_val_acc"])
    else:
        LOG.info("reusing existing MTOP score matrices (no retraining)")

    specs = base_cfg["retrievers"]["G1"]["models"] + base_cfg["retrievers"]["G3"]["models"]
    targets = cfg["dataset"]["target_locales"]
    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale="en"), device="cuda")
        r.build_index(build_index_rows(data["en"]))
        for loc in targets:
            for split in ("validation", "test"):
                res = r.retrieve(getattr(data[loc], split), max(KS), max_K=max(KS))
                tables[(spec["name"], loc, split)] = (res.topk_intents, res.source_ids)
        LOG.info("mtop indexed %s", spec["name"])

    configs = [(f"{sp['name']}|K{K}", sp["name"], K) for sp in specs for K in KS]

    def macro_metrics(split):
        store = {s: {} for s in SEEDS}
        pv = {}
        for s in SEEDS:
            acc = {}
            for loc in targets:
                z = np.load(OUT / f"scores_xlmr_ce_seed{s}_{loc}_{split}.npz")
                scores, gold = z["scores"], z["gold"]
                for name, sname, K in configs:
                    topk, sids = tables[(sname, loc, split)]
                    cell = compute_cell(scores, gold, topk, K, name, s, loc, sname, "G3", "en")
                    acc.setdefault(name, {}).setdefault(loc, {"F": cell.F, "E2E": cell.E2E, "C": cell.C})
                    if split == "test":
                        p = per_example_vectors(scores, gold, topk, K)
                        pv[(name, loc, s)] = (sids, np.array(p["natural_correct"]))
            store[s] = acc
        return store, pv

    val_m, _ = macro_metrics("validation")
    test_m, pv_test = macro_metrics("test")

    def group_analysis(locales):
        perK = {}
        for K in KS:
            div = 0
            wf_votes, we_votes = {}, {}
            for s in SEEDS:
                m = {}
                for name, sname, k in configs:
                    if k != K:
                        continue
                    m[name] = {"F": float(np.mean([val_m[s][name][l]["F"] for l in locales])),
                               "E2E": float(np.mean([val_m[s][name][l]["E2E"] for l in locales]))}
                wf = max(m, key=lambda n: (m[n]["F"], -list(m).index(n)))
                we = max(m, key=lambda n: (m[n]["E2E"], -list(m).index(n)))
                div += wf != we
                wf_votes[wf] = wf_votes.get(wf, 0) + 1
                we_votes[we] = we_votes.get(we, 0) + 1
            wf = max(wf_votes, key=wf_votes.get)
            we = max(we_votes, key=we_votes.get)
            advs = []
            for s in SEEDS:
                e_we = float(np.mean([test_m[s][we][l]["E2E"] for l in locales]))
                e_wf = float(np.mean([test_m[s][wf][l]["E2E"] for l in locales]))
                advs.append((e_we - e_wf) * 100.0)
            perK[K] = {"val_divergence_seeds": div, "frozen_F": wf, "frozen_E2E": we,
                       "mean_test_advantage_pp": float(np.mean(advs)),
                       "per_seed_adv_pp": dict(zip(SEEDS, advs))}
        # CI primary K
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
        cov = {l: {n: float(np.mean([test_m[s][n][l]["C"] for s in SEEDS]))
                   for n in [f"e5-base-v2|K{PRIMARY_K}", f"bge-m3|K{PRIMARY_K}"]} for l in locales}
        return {"per_K": perK, "K4_ci_pp": ci, "coverage_K4": cov,
                "strong": perK[PRIMARY_K]["val_divergence_seeds"] >= 4
                          and perK[PRIMARY_K]["mean_test_advantage_pp"] >= 1.0 and ci["ci_low"] > 0.0}

    report = {"dataset": "MTOP (official v2 zip, dl.fbaipublicfiles.com)", "n_intents": n_intents,
              "seeds": SEEDS, "primary_K": PRIMARY_K,
              "low_resource_hi_th": group_analysis(GROUPS["low_resource"]),
              "high_resource_de_es_fr": group_analysis(GROUPS["high_resource"])}
    write_json(OUT / "mtop_report.json", report)
    lo = report["low_resource_hi_th"]
    hi = report["high_resource_de_es_fr"]
    LOG.info("MTOP DONE low(hi/th) div=%d/5 adv=%.3f CIlow=%.3f strong=%s | high(de/es/fr) adv=%.3f",
             lo["per_K"][PRIMARY_K]["val_divergence_seeds"], lo["per_K"][PRIMARY_K]["mean_test_advantage_pp"],
             lo["K4_ci_pp"]["ci_low"], lo["strong"], hi["per_K"][PRIMARY_K]["mean_test_advantage_pp"])


if __name__ == "__main__":
    main()