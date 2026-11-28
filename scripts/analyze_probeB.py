import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

OUT = Path(__file__).resolve().parents[1] / "outputs_probeB"
d = json.load(open(OUT / "probeB_summary.json", encoding="utf-8"))
seeds = ["42", "43", "44", "45", "46"]


def restrict(filt):
    div = 0
    advs = []
    for s in seeds:
        m = {k: v for k, v in d["per_seed"][s]["macro"].items() if filt(k)}
        wf = max(m, key=lambda k: m[k]["F"])
        we = max(m, key=lambda k: m[k]["E2E"])
        div += wf != we
        advs.append((m[we]["E2E"] - m[wf]["E2E"]) * 100)
    return div, float(np.mean(advs)), advs


for label, filt in [("ALL", lambda k: True),
                    ("en-index only", lambda k: "|en|" in k),
                    ("same-index only", lambda k: "|same|" in k),
                    ("K4 only", lambda k: k.endswith("K4")),
                    ("en-index K4", lambda k: "|en|" in k and k.endswith("K4"))]:
    div, ma, advs = restrict(filt)
    print(f"{label:16s} div={div}/5 mean_adv={ma:.3f}pp per_seed={[round(a, 2) for a in advs]}")

print("\nseed42 en-index configs sorted by F (name | C | A | F | E2E):")
m = d["per_seed"]["42"]["macro"]
for k in sorted([k for k in m if "|en|" in k], key=lambda k: -m[k]["F"]):
    v = m[k]
    print(f"  {k:34s} C={v['C']:.3f} A={v['A']:.3f} F={v['F']:.3f} E2E={v['E2E']:.3f}")

print("\nseed42 same-index K4 (the winners):")
for k in ["multilingual-e5-base|same|K4", "bge-m3|same|K4"]:
    v = m[k]
    print(f"  {k:34s} C={v['C']:.3f} A={v['A']:.3f} F={v['F']:.3f} E2E={v['E2E']:.3f}")