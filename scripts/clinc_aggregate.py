"""Aggregate CLINC150 over available seeds: mean C/F/E + pooled paired regret CI (F-win vs E-win)."""
import json, os, glob
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
import sys; sys.path.insert(0, BASE)
from src.metrics import compute_cell
CD = r"E:\RouteB_experiment_summary\reports\clinc150"
RETRS = ["bm25", "e5-base-v2", "bge-base-en-v1.5", "bge-m3", "paraphrase-multilingual-MiniLM-L12-v2"]
K = 4
tk = np.load(os.path.join(CD, "topk_cache_clinc150.npz"), allow_pickle=True)
seeds = sorted(int(os.path.basename(p).split("seed")[1].split(".")[0])
               for p in glob.glob(os.path.join(CD, "clinc150_report_seed*.json")))
acc = {r: {"C": [], "F": [], "E": []} for r in RETRS}
nat_correct = {r: [] for r in RETRS}  # pooled per-query natural correctness
for s in seeds:
    z = np.load(os.path.join(CD, f"scores_xlmr_ce_seed{s}_en_test.npz"), allow_pickle=True)
    sc, gold = z["scores"], z["gold"]
    for r in RETRS:
        cand = tk[r][:, :K]
        c = compute_cell(sc, gold, [list(x) for x in cand], K, "xlmr_ce", 0, "en", r, "G", "x")
        acc[r]["C"].append(c.C); acc[r]["F"].append(c.F); acc[r]["E"].append(c.E2E)
        sub = sc[np.arange(len(gold))[:, None], cand]      # (n,K)
        pred = cand[np.arange(len(gold)), sub.argmax(1)]
        nat_correct[r].append((pred == gold).astype(float))
mean = {r: {k: float(np.mean(v)) for k, v in d.items()} for r, d in acc.items()}
Fwin = max(RETRS, key=lambda r: mean[r]["F"])
Ewin = max(RETRS, key=lambda r: mean[r]["E"])
a = np.concatenate(nat_correct[Ewin]); b = np.concatenate(nat_correct[Fwin])
diff = a - b; point = diff.mean() * 100
rng = np.random.default_rng(20261201); n = len(diff); draws = 4000
bs = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(draws)]) * 100
lo, hi = np.percentile(bs, [2.5, 97.5])
out = {"seeds": seeds, "n_seeds": len(seeds), "K": K,
       "per_retriever_mean": {r: {k: round(v, 4) for k, v in mean[r].items()} for r in RETRS},
       "F_winner": Fwin, "E_winner": Ewin,
       "regret_pp": round(point, 2), "CI95": [round(lo, 2), round(hi, 2)],
       "coverage_spread": round(max(mean[r]["C"] for r in RETRS) - min(mean[r]["C"] for r in RETRS), 4)}
json.dump(out, open(os.path.join(CD, "clinc150_aggregate.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(out, indent=1))