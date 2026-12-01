"""Add a lexical BM25 retriever to the CLINC150 cache (weak-coverage anchor)."""
import json, os, sys, time
import numpy as np
from rank_bm25 import BM25Okapi

BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
DATA = os.path.join(BASE, "data", "clinc150", "data_full.json")
OUT = r"E:\RouteB_experiment_summary\reports\clinc150"
K = 4

def tok(s):
    return s.lower().replace("-", " ").replace("_", " ").split()

def main():
    d = json.load(open(DATA, encoding="utf-8"))
    intents = sorted(set(x[1] for x in d["train"]))
    imap = {n: i for i, n in enumerate(intents)}
    train = d["train"]; test = d["test"]
    corpus = [tok(t) for t, _ in train]
    train_int = np.array([imap[l] for _, l in train])
    t0 = time.time()
    bm25 = BM25Okapi(corpus)
    topk = []
    for j, (txt, lab) in enumerate(test):
        scores = bm25.get_scores(tok(txt))
        order = np.argsort(-scores, kind="stable")
        seen = []; 
        for idx in order:
            it = int(train_int[idx])
            if it not in seen:
                seen.append(it)
            if len(seen) >= 8:
                break
        topk.append(seen)
        if (j+1) % 1000 == 0:
            print(f"  {j+1}/{len(test)} ({time.time()-t0:.0f}s)", flush=True)
    topk = np.array(topk, dtype=np.int32)
    gold = np.array([imap[l] for _, l in test])
    cov = float(np.mean([gold[i] in topk[i, :K] for i in range(len(gold))]))
    print(f"BM25 C@{K}={cov:.4f} ({time.time()-t0:.0f}s)", flush=True)
    cp = os.path.join(OUT, "topk_cache_clinc150.npz")
    cache = {k: np.load(cp)[k] for k in np.load(cp).keys()} if os.path.exists(cp) else {}
    cache["bm25"] = topk
    np.savez(cp, **cache)
    print("merged bm25 into cache; retrievers:", list(cache.keys()), flush=True)

if __name__ == "__main__":
    main()