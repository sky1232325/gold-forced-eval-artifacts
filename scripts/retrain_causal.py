"""Restore deleted xlmr_ce checkpoint (seed42) + CAUSAL mechanism intervention.

Part 1: retrain xlmr_ce seed42 on en-US train, val-selected, save to outputs/checkpoints.
Part 2: causal test of weak-distractor inflation. Hold gold & coverage FIXED (gold always
present), manipulate ONLY distractor difficulty using reference bge-m3 prototypes:
  EASY = K-1 least-similar distractors; HARD = K-1 most-similar distractors.
Measure gold-forced accuracy F under each. Prediction: F_easy > F_hard (paired cluster CI>0)
=> distractor difficulty CAUSALLY drives F, independent of retriever/coverage.
Output: outputs/causal_report.json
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
from src.train import train_one, _build_model, score_rows

CKPT_DIR = ROOT / "outputs" / "checkpoints"
OUT = ROOT/"outputs"/"causal_outputs"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
KS = [2, 4, 8]
PRIMARY_K = 4
SEED = 42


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
    import torch
    CKPT_DIR.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]; train_loc = cfg["dataset"]["train_locale"]
    data = load_canonical(cfg)
    system = next(s for s in cfg["systems"] if s["name"] == "xlmr_ce")

    # Part 1: restore checkpoint
    ckpt = CKPT_DIR / f"xlmr_ce_seed{SEED}.pt"
    if not ckpt.exists():
        info = train_one(system, SEED, data[train_loc].train, data[train_loc].validation,
                         cfg, "cuda", CKPT_DIR)
        LOG.info("RETRAINED xlmr_ce seed%d val_acc=%.4f", SEED, info["best_val_acc"])
    else:
        LOG.info("checkpoint exists, skip retrain")

    # classifier scores on test (fresh from restored ckpt)
    tok, encoder, head = _build_model(system["base"], system["revision"], cfg["dataset"]["n_intents"], "cuda")
    state = torch.load(ckpt, map_location="cuda")
    encoder.load_state_dict(state["encoder"]); head.load_state_dict(state["head"])
    scores = {}
    for loc in locales:
        scores[loc] = score_rows(tok, encoder, head, data[loc].test, "cuda", cfg["training"]["max_length"])
    del encoder, head, tok; torch.cuda.empty_cache()

    # reference bge-m3 prototypes + query embeddings
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    bge_spec = next(s for s in specs if s["name"] == "bge-m3")
    ref = DenseRetriever(dict(bge_spec, index_locale=train_loc), device="cuda")
    proto = prototypes(ref, build_index_rows(data[train_loc]))
    qemb = {loc: ref._query_emb([r.utt for r in data[loc].test]) for loc in locales}
    del ref; torch.cuda.empty_cache()
    n_intents = proto.shape[0]

    # Part 2: causal intervention
    res = {K: {"easy": [], "hard": [], "ids": [], "ds_easy": [], "ds_hard": []} for K in KS}
    for loc in locales:
        test = data[loc].test; qe = qemb[loc]; sc = scores[loc]
        for i, row in enumerate(test):
            g = row.intent
            sims = qe[i] @ proto.T           # (n_intents,)
            order = np.argsort(sims)         # ascending similarity
            distr = [d for d in order if d != g]
            for K in KS:
                m = K - 1
                easy = distr[:m]; hard = distr[-m:][::-1]
                ce = [g] + easy; ch = [g] + hard
                fe = int(ce[int(np.argmax(sc[i][ce]))] == g)
                fh = int(ch[int(np.argmax(sc[i][ch]))] == g)
                res[K]["easy"].append(fe); res[K]["hard"].append(fh)
                res[K]["ids"].append(row.source_id)
                res[K]["ds_easy"].append(float(np.mean(sims[easy])))
                res[K]["ds_hard"].append(float(np.mean(sims[hard])))

    report = {"design": "causal distractor-difficulty intervention (gold & coverage fixed)",
              "classifier": "xlmr_ce", "seed": SEED, "primary_K": PRIMARY_K, "per_K": {}}
    for K in KS:
        ids = res[K]["ids"]
        ci = paired_cluster_ci_diff(ids, np.array(res[K]["easy"], float),
                                    ids, np.array(res[K]["hard"], float),
                                    draws=10000, seed=20261126)
        report["per_K"][K] = {
            "F_easy": float(np.mean(res[K]["easy"])), "F_hard": float(np.mean(res[K]["hard"])),
            "easy_minus_hard_pp": ci["point"] * 100.0,
            "ci_low_pp": ci["ci_low"] * 100.0, "ci_high_pp": ci["ci_high"] * 100.0,
            "manipulation_distractor_sim_easy": float(np.mean(res[K]["ds_easy"])),
            "manipulation_distractor_sim_hard": float(np.mean(res[K]["ds_hard"])),
            "n_queries": len(ids), "causal_confirmed": ci["ci_low"] > 0.0}
        LOG.info("CAUSAL K%d F_easy=%.4f F_hard=%.4f diff=%.2fpp CI=[%.2f,%.2f] confirmed=%s",
                 K, report["per_K"][K]["F_easy"], report["per_K"][K]["F_hard"],
                 ci["point"] * 100, ci["ci_low"] * 100, ci["ci_high"] * 100, ci["ci_low"] > 0)
    write_json(OUT / "causal_report.json", report)
    LOG.info("CAUSAL DONE")


if __name__ == "__main__":
    main()