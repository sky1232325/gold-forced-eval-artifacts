"""Table 18 (tab:pos-qa) Delta-F paired query-bootstrap CIs for the three Contriever-over-X pairs
under prepend / append / random oracle placement (Flan-T5-base, 512 tokens, n=5000)."""
import json, os
import numpy as np
D = r"D:\codex\ConvDecision-local\phase2_experiment\reports\routeA_witqa"
ORD = {"prep": "per_query_v2_base512.npz", "app": "per_query_v2_base512-append.npz", "rand": "per_query_v2_base512-random.npz"}
PAIRS = ["BGE-large", "GTR-large", "GTR-xl"]
rng = np.random.default_rng(20261201)
out = {}
for order, fn in ORD.items():
    d = np.load(os.path.join(D, fn), allow_pickle=True)
    cf = d["Contriever_F"].astype(float)
    out[order] = {}
    for x in PAIRS:
        diff = (cf - d[f"{x}_F"].astype(float)) * 100
        n = len(diff)
        bs = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(4000)])
        out[order][x] = {"mean": round(float(diff.mean()), 2),
                         "ci": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]}
dst = r"E:\RouteB_experiment_summary\reports\posqa_deltaF_ci.json"
json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
print(json.dumps(out, indent=2)); print("WROTE", dst)