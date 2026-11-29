"""Mechanism direct evidence: weak-distractor inflation.

Claim: a weak cross-lingual retriever fills the gold-forced shortlist with semantically
DISTANT (weak) distractors, inflating gold-forced accuracy. We measure distractor strength
directly with a fixed strong reference encoder (bge-m3): for each test query whose gold is
covered at K, distractor strength = mean cosine(query, prototype[distractor intent]) over the
non-gold candidates the retriever actually selected. Prototypes = mean bge-m3 embedding of
English train utterances per intent. Prediction: the gold-forced winner (e5-base-v2, weak)
has LOWER distractor strength than the natural winner (bge-m3, strong). Paired source-ID
cluster CI on the per-query difference. Reuses canonical_split (no re-download).
Output: outputs_mechanism/distractor_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import LOG, write_json
from src.data import Row, LocaleData, prepare_data, build_index_rows
from src.retrievers import DenseRetriever
from src.stats import paired_cluster_ci_diff

OUT = ROOT/"outputs"/"mechanism_outputs"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
KS = [2, 4, 8]
PRIMARY_K = 4


def load_canonical(cfg):
    locales = [cfg["dataset"]["train_locale"]] + list(cfg["dataset"]["target_locales"])
    if not CANON.exists():
        data, _ = prepare_data(cfg, ROOT / "outputs_probeB2")
        return data
    data = {}
    for loc in locales:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            p = CANON / f"{loc}.{split}.jsonl"
            for line in open(p, encoding="utf-8"):
                d = json.loads(line)
                getattr(ld, split).append(Row(**d))
        data[loc] = ld
    return data


def prototypes(ref, train_rows):
    ref.build_index(train_rows)            # stores _index_emb (per-utt), _index_intents
    emb = ref._index_emb
    intents = ref._index_intents
    n = int(intents.max()) + 1
    proto = np.zeros((n, emb.shape[1]), np.float32)
    for j in range(n):
        m = emb[intents == j]
        if len(m):
            v = m.mean(0)
            proto[j] = v / (np.linalg.norm(v) + 1e-12)
    return proto


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="bge-m3",
                    help="reference encoder for prototypes/query embeddings; "
                         "'labse' uses a third-party encoder outside the compared pool")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    data = load_canonical(cfg)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    if args.reference == "labse":
        ref_name = "LaBSE"
        ref_spec = {"name": "LaBSE", "repo": "sentence-transformers/LaBSE",
                    "kind": "sentence_transformers", "query_prefix": "", "passage_prefix": ""}
        out_name = "distractor_report_labse.json"
    else:
        ref_name = args.reference
        ref_spec = next(s for s in specs if s["name"] == ref_name)
        out_name = "distractor_report.json"

    # Reference encoder: intent prototypes + per-locale query embeddings.
    ref = DenseRetriever(dict(ref_spec, index_locale=train_loc), device="cuda")
    proto = prototypes(ref, build_index_rows(data[train_loc]))
    qemb = {}
    for loc in locales:
        qemb[loc] = ref._query_emb([r.utt for r in data[loc].test])
    LOG.info("reference=%s prototypes + query embeddings ready", ref_name)
    del ref
    torch.cuda.empty_cache()

    # Each retriever's selected candidates on test.
    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            res = r.retrieve(data[loc].test, max(KS), max_K=max(KS))
            tables[(spec["name"], loc)] = res.topk_intents
        LOG.info("indexed %s", spec["name"])
        del r
        torch.cuda.empty_cache()

    # Distractor strength per query (covered queries only), per retriever x locale x K.
    names = [s["name"] for s in specs]
    strength = {(n, loc, K): [] for n in names for loc in locales for K in KS}
    goldsim = {(n, loc, K): [] for n in names for loc in locales for K in KS}
    sids = {(n, loc, K): [] for n in names for loc in locales for K in KS}
    for loc in locales:
        test = data[loc].test
        qe = qemb[loc]
        for i, row in enumerate(test):
            g = row.intent
            for n in names:
                topk = tables[(n, loc)][i]
                for K in KS:
                    cand = topk[:K]
                    if g not in cand:
                        continue
                    distr = [c for c in cand if c != g]
                    if not distr:
                        continue
                    ds = float(np.mean([qe[i] @ proto[c] for c in distr]))
                    strength[(n, loc, K)].append(ds)
                    goldsim[(n, loc, K)].append(float(qe[i] @ proto[g]))
                    sids[(n, loc, K)].append(row.source_id)

    # Aggregate macro over locales.
    macro = {}
    for n in names:
        macro[n] = {}
        for K in KS:
            vals = [v for loc in locales for v in strength[(n, loc, K)]]
            gs = [v for loc in locales for v in goldsim[(n, loc, K)]]
            macro[n][f"K{K}"] = {"distractor_strength": float(np.mean(vals)),
                                 "gold_similarity": float(np.mean(gs)),
                                 "n_covered_queries": len(vals)}

    # Paired cluster CI: strong(bge-m3) - weak(e5-base-v2) distractor strength, K=4.
    # Align by source_id within each locale (same covered queries may differ; intersect).
    weak, strong = "e5-base-v2", "bge-m3"
    ids_pool, va, vb = [], [], []
    for loc in locales:
        sw = dict(zip(sids[(weak, loc, PRIMARY_K)], strength[(weak, loc, PRIMARY_K)]))
        ss = dict(zip(sids[(strong, loc, PRIMARY_K)], strength[(strong, loc, PRIMARY_K)]))
        common = [sid for sid in sw if sid in ss]
        ids_pool.extend(common)
        va.extend([ss[sid] for sid in common])   # strong
        vb.extend([sw[sid] for sid in common])   # weak
    ci = paired_cluster_ci_diff(ids_pool, np.array(va), ids_pool, np.array(vb),
                                draws=10000, seed=20261126)

    report = {
        "design": f"direct distractor-strength measurement (reference={ref_name} prototypes)",
        "reference_encoder": ref_name,
        "primary_K": PRIMARY_K,
        "macro_distractor_strength": macro,
        "strong_minus_weak_distractor_strength_K4": ci,
        "ci_excludes_zero": ci["ci_low"] > 0.0,
        "mechanism_confirmed": ci["ci_low"] > 0.0,
        "interpretation": "positive => strong retriever selects harder (closer) distractors; "
                          "weak retriever's distant distractors inflate gold-forced accuracy",
        "n_paired_clusters": ci.get("n_clusters"),
    }
    write_json(OUT / out_name, report)
    LOG.info("MECHANISM ref=%s K4 weak=%s strong=%s diff=%.4f CI=[%.4f,%.4f] confirmed=%s",
             ref_name,
             macro[weak][f"K{PRIMARY_K}"]["distractor_strength"],
             macro[strong][f"K{PRIMARY_K}"]["distractor_strength"],
             ci["point"], ci["ci_low"], ci["ci_high"], report["mechanism_confirmed"])


if __name__ == "__main__":
    main()