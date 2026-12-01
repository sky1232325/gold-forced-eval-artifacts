"""Work package A: monolingual English CLINC150 same-protocol replication.

Mirrors MASSIVE gold-forced protocol on a monolingual task (150 intents):
  index = train (15000), queries = test (4500), retrievers span coverage,
  classifier = xlmr_ce (xlm-roberta-base + linear, CE) trained on English train,
  metrics C/F/E @ K=4, costly-inversion detection with query-bootstrap CI.
If a costly inversion appears, also runs the common-distractor therapy control.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
from src.data import Row, LocaleData
from src.retrievers import DenseRetriever
from src import train as T
from src.metrics import compute_cell
from src.common import text_sha256

DATA = os.path.join(BASE, "data", "clinc150", "data_full.json")
OUT = r"E:\RouteB_experiment_summary\reports\clinc150"
os.makedirs(OUT, exist_ok=True)
K = 4
RETR = [
    {"name": "e5-base-v2", "repo": "intfloat/e5-base-v2", "kind": "sentence_transformers", "query_prefix": "query: ", "passage_prefix": "passage: "},
    {"name": "bge-base-en-v1.5", "repo": "BAAI/bge-base-en-v1.5", "kind": "sentence_transformers", "query_prefix": "", "passage_prefix": ""},
    {"name": "bge-m3", "repo": "BAAI/bge-m3", "kind": "hf_dense"},
    {"name": "paraphrase-multilingual-MiniLM-L12-v2", "repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "kind": "sentence_transformers", "query_prefix": "", "passage_prefix": ""},
]

def load_rows():
    d = json.load(open(DATA, encoding="utf-8"))
    intents = sorted(set(x[1] for x in d["train"]))
    imap = {n: i for i, n in enumerate(intents)}
    def mk(split):
        rows = []
        for j, (txt, lab) in enumerate(d[split]):
            rows.append(Row(source_id=f"{split}-{j}", locale="en", partition=split,
                            intent=imap[lab], utt=txt, norm_sha=text_sha256(txt)))
        return rows
    return mk("train"), mk("val"), mk("test"), intents

def retrieve_all(train_rows, test_rows):
    cache = {}
    for spec in RETR:
        t0 = time.time()
        r = DenseRetriever(spec, device="cuda")
        r.build_index(train_rows)
        res = r.retrieve(test_rows, K=K, max_K=8)
        cache[spec["name"]] = np.array(res.topk_intents, dtype=np.int32)
        cov = res.coverage
        print(f"[retr] {spec['name']}: C@{K}={cov:.4f} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(os.path.join(OUT, "topk_cache_clinc150.npz"), **cache)
    return cache

def train_classifier(train_rows, val_rows, test_rows, seed, n_intents):
    cfg = {"dataset": {"n_intents": n_intents, "train_locale": "en", "target_locales": []},
           "training": {"max_epochs": 5, "lr_candidates": [2e-5], "effective_batch_size": 32,
                        "max_length": 64, "weight_decay": 0.01, "grad_clip": 1.0}}
    system = {"name": "xlmr_ce", "base": "FacebookAI/xlm-roberta-base",
              "revision": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089", "loss": "ce"}
    ckpt_dir = os.path.join(OUT, "ckpt"); os.makedirs(ckpt_dir, exist_ok=True)
    from pathlib import Path
    info = T.train_one(system, seed, train_rows, val_rows, cfg, "cuda", Path(ckpt_dir))
    print(f"[train] seed{seed} val_acc={info['best_val_acc']:.4f}", flush=True)
    import torch
    tok, encoder, head = T._build_model(system["base"], system["revision"], n_intents, "cuda")
    state = torch.load(info["checkpoint"], map_location="cuda")
    encoder.load_state_dict(state["encoder"]); head.load_state_dict(state["head"])
    scores = T.score_rows(tok, encoder, head, test_rows, "cuda", 64)
    gold = np.array([r.intent for r in test_rows])
    np.savez(os.path.join(OUT, f"scores_xlmr_ce_seed{seed}_en_test.npz"), scores=scores, gold=gold)
    return scores, gold

def metrics_per_retr(scores, gold, cache):
    out = {}
    for r, tk in cache.items():
        topk = [list(row) for row in tk]
        c = compute_cell(scores, gold, topk, K, "xlmr_ce", 42, "en", r, "G1", "en")
        out[r] = {"C": c.C, "F": c.F, "E2E": c.E2E, "A": c.A, "U": c.U}
    return out

def bootstrap_regret(scores, gold, cache, r_weakF, r_strongE, draws=2000, seed=20261201):
    """Paired query-bootstrap CI for E2E advantage of strong-E over weak-F retriever."""
    rng = np.random.default_rng(seed)
    n = len(gold)
    def e2e_vec(r):
        tk = cache[r]; cand = [list(x[:K]) for x in tk]
        cov = np.array([g in c for g, c in zip(gold, cand)])
        preds = np.array([cand[i][int(np.argmax(scores[i, cand[i]]))] for i in range(n)])
        return ((preds == gold) & cov).astype(float)
    a = e2e_vec(r_strongE); b = e2e_vec(r_weakF)
    diff = a - b
    boots = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        boots.append(diff[idx].mean() * 100)
    boots = np.array(boots)
    return float(diff.mean() * 100), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    train_rows, val_rows, test_rows, intents = load_rows()
    print(f"CLINC150: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} intents={len(intents)}", flush=True)
    cache_path = os.path.join(OUT, "topk_cache_clinc150.npz")
    if os.path.exists(cache_path):
        cache = {k: np.load(cache_path)[k] for k in np.load(cache_path).keys()}
        print("[retr] loaded cache", flush=True)
    else:
        cache = retrieve_all(train_rows, test_rows)
    scores, gold = train_classifier(train_rows, val_rows, test_rows, seed, len(intents))
    m = metrics_per_retr(scores, gold, cache)
    print("=== per-retriever C/F/E @4 (seed%d) ===" % seed, flush=True)
    for r, v in m.items():
        print(f"  {r}: C={v['C']:.4f} F={v['F']:.4f} E2E={v['E2E']:.4f}", flush=True)
    # costly inversion: F-winner vs E-winner
    f_win = max(m, key=lambda r: m[r]["F"]); e_win = max(m, key=lambda r: m[r]["E2E"])
    report = {"seed": seed, "K": K, "n_intents": len(intents), "n_test": len(gold),
              "per_retriever": m, "F_winner": f_win, "E_winner": e_win}
    if f_win != e_win:
        adv, lo, hi = bootstrap_regret(scores, gold, cache, f_win, e_win)
        report["costly_inversion"] = {"F_winner": f_win, "E_winner": e_win,
                                      "E_advantage_pp": adv, "CI95": [lo, hi],
                                      "costly": lo > 1.0}
        print(f"[INVERSION] F-win={f_win} E-win={e_win} adv={adv:.2f}pp CI[{lo:.2f},{hi:.2f}] costly={lo>1.0}", flush=True)
    else:
        print("[NO INVERSION] F and E winners coincide", flush=True)
    with open(os.path.join(OUT, f"clinc150_report_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("WROTE report", flush=True)

if __name__ == "__main__":
    main()