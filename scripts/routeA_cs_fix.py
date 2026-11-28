"""Offline: add C_supp_contain (gold support text substring of natural top-1) to v2 reports.
E/F unchanged; C_supp exact-match kept alongside the containment variant for transparency."""
import csv, json, re
from pathlib import Path
import numpy as np

DATA = Path(r"D:\witqa_data")
OUT = Path(r"D:\codex\ConvDecision-local\phase2_experiment\reports\routeA_witqa")
RUNS = {"BM25": "witqa_bm25", "Contriever": "witqa_contriever", "BGE-large": "witqa_bge-large",
        "GTR-large": "witqa200_gtr-large", "GTR-xl": "witqa200_gtr-xl"}
SEED = 20261128

def norm(s):
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

rows = list(csv.DictReader(open(DATA / "data/witqa.tsv", encoding="utf-8"), delimiter="\t"))
runs = {k: [json.loads(l) for l in open(DATA / "retrieved_passages" / f"{v}.jsonl", encoding="utf-8")] for k, v in RUNS.items()}
rng = np.random.default_rng(SEED)
idx = np.sort(rng.choice(len(rows), size=5000, replace=False))
cs = {k: [] for k in RUNS}
for i in idx:
    g = norm(rows[i]["extracted_text"])
    for k in RUNS:
        cs[k].append(float(bool(g) and g in norm(runs[k][i])))
for tag in ("base", "small"):
    p = OUT / f"routeA_v2_{tag}.json"
    if not p.exists():
        continue
    d = json.load(open(p, encoding="utf-8"))
    for k in RUNS:
        d["per_retriever"][k]["C_supp_contain"] = float(np.mean(cs[k]))
    d["definitions"]["C_supp_contain"] = "gold support text is a substring of natural top-1 (normalized)"
    json.dump(d, open(p, "w", encoding="utf-8"), indent=2)
    print(tag, {k: round(d["per_retriever"][k]["C_supp_contain"], 4) for k in RUNS})