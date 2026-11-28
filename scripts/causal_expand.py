"""Exp3 expansion: causal distractor-difficulty intervention across 3 classifiers x 3 seeds x 5 levels.

Uses RETAINED score matrices (outputs_v12 scores_*.npz) -- no retraining. Reference bge-m3 prototypes
rank non-gold intents by query similarity; 5 difficulty levels = windows of K-1 distractors at
similarity quantiles 0/.25/.5/.75/1 (easiest..hardest). Measure gold-forced F per level.
Output: E:\causal_outputs\causal_expand_report.json (monotonic F-vs-difficulty curves + easy-hard CI).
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
from src.stats import paired_cluster_ci_diff

V12 = ROOT / "outputs_v12"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
OUT = Path(r"E:\causal_outputs")
KS = [4]; PK = 4
CLFS = ["xlmr_ce", "xlmr_pairwise", "mbert_ce"]
SEEDS = [42, 43, 44]
LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]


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


def prototypes(ref, train_rows):
    ref.build_index(train_rows)
    emb, intents = ref._index_emb, ref._index_intents
    n = int(intents.max()) + 1
    proto = np.zeros((n, emb.shape[1]), np.float32)
    for j in range(n):
        m = emb[intents == j]
        if len(m):
            v = m.mean(0); proto[j] = v / (np.linalg.norm(v) + 1e-12)
    return proto


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]; train_loc = cfg["dataset"]["train_locale"]
    data = load_canonical(cfg)
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    bge = next(s for s in specs if s["name"] == "bge-m3")
    ref = DenseRetriever(dict(bge, index_locale=train_loc), device="cuda")
    proto = prototypes(ref, build_index_rows(data[train_loc]))
    qemb = {loc: ref._query_emb([r.utt for r in data[loc].test]) for loc in locales}
    del ref
    import torch; torch.cuda.empty_cache()

    # precompute per-query distractor ordering + sims (classifier-independent)
    order = {}; sims = {}; golds = {}; sids = {}
    for loc in locales:
        test = data[loc].test; qe = qemb[loc]
        o = []; s = []; g = []; sid = []
        for i, row in enumerate(test):
            sm = qe[i] @ proto.T
            distr = np.argsort(sm)
            distr = distr[distr != row.intent]
            o.append(distr); s.append(sm); g.append(row.intent); sid.append(row.source_id)
        order[loc] = o; sims[loc] = s; golds[loc] = g; sids[loc] = sid

    report = {"design": "causal intervention 3 clf x 3 seed x 5 difficulty levels (retained scores)",
              "levels_quantile": LEVELS, "per_classifier": {}}
    for clf in CLFS:
        # F per level per seed, pooled ids for CI
        level_F = {L: [] for L in LEVELS}
        level_sim = {L: [] for L in LEVELS}
        ids_pool = []; easy_pool = []; hard_pool = []
        per_seed_diff = {}
        per_seed_levels = {}
        for sd in SEEDS:
            sc = {loc: np.load(V12 / f"scores_{clf}_seed{sd}_{loc}_test.npz")["scores"] for loc in locales}
            e_list = []; h_list = []; id_list = []
            seed_level_F = {L: [] for L in LEVELS}
            for loc in locales:
                S = sc[loc]
                for i in range(len(golds[loc])):
                    g = golds[loc][i]; d = order[loc][i]; sm = sims[loc][i]
                    m = PK - 1
                    for L in LEVELS:
                        start = int(round(L * (len(d) - m)))
                        cand = [g] + list(d[start:start + m])
                        f = int(cand[int(np.argmax(S[i][cand]))] == g)
                        level_F[L].append(f); level_sim[L].append(float(np.mean(sm[d[start:start + m]])))
                        seed_level_F[L].append(f)
                        if L == 0.0:
                            e_list.append(f); id_list.append(sids[loc][i])
                        if L == 1.0:
                            h_list.append(f)
            per_seed_diff[sd] = float((np.mean(e_list) - np.mean(h_list)) * 100)
            per_seed_levels[str(sd)] = {str(L): float(np.mean(seed_level_F[L])) for L in LEVELS}
            ids_pool.extend(id_list); easy_pool.extend(e_list); hard_pool.extend(h_list)
        ci = paired_cluster_ci_diff(ids_pool, np.array(easy_pool, float), ids_pool, np.array(hard_pool, float),
                                    draws=10000, seed=20261127)
        report["per_classifier"][clf] = {
            "F_by_level": {str(L): float(np.mean(level_F[L])) for L in LEVELS},
            "distractor_sim_by_level": {str(L): float(np.mean(level_sim[L])) for L in LEVELS},
            "easy_minus_hard_pp": ci["point"] * 100, "ci_low_pp": ci["ci_low"] * 100, "ci_high_pp": ci["ci_high"] * 100,
            "per_seed_diff_pp": per_seed_diff, "per_seed_F_by_level": per_seed_levels, "causal_confirmed": ci["ci_low"] > 0}
        LOG.info("CAUSAL-EXP %s easy-hard=%.2f CI[%.2f,%.2f] F_levels=%s", clf, ci["point"] * 100,
                 ci["ci_low"] * 100, ci["ci_high"] * 100,
                 [round(report["per_classifier"][clf]["F_by_level"][str(L)], 3) for L in LEVELS])
    write_json(OUT / "causal_expand_report.json", report)


if __name__ == "__main__":
    main()