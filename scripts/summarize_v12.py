import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

out = Path(__file__).resolve().parents[1] / "outputs_v12"
cells = json.load(open(out / "metric_cells_phase2b.json", encoding="utf-8"))
test = [c for c in cells if c["index_locale"] == "en-US"]
print("main-generator (bge-m3, en-index) TEST macro over 4 locales x 5 seeds")
print("system         U      C      A      F      E2E    D=F-E2E(pp)")
for s in ["xlmr_ce", "xlmr_pairwise", "mbert_ce"]:
    sub = [c for c in test if c["system"] == s]
    m = {k: float(np.mean([c[k] for c in sub])) for k in ["U", "C", "A", "F", "E2E", "D"]}
    print(f"{s:14s} {m['U']:.3f}  {m['C']:.3f}  {m['A']:.3f}  {m['F']:.3f}  {m['E2E']:.3f}   {m['D']*100:.2f}")
print("n_test_cells", len(test))

# per-locale coverage (C) for bge-m3 en-index, macro over systems/seeds
print("\nper-locale coverage C (bge-m3 en-index, test):")
for loc in ["sw-KE", "am-ET", "my-MM", "jv-ID"]:
    sub = [c for c in test if c["locale"] == loc]
    print(f"  {loc}: C={np.mean([c['C'] for c in sub]):.3f}  E2E-U={np.mean([c['Q'] for c in sub])*100:.2f}pp")