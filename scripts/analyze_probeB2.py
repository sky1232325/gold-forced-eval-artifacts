import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

OUT = Path(__file__).resolve().parents[1] / "outputs_probeB2"
d = json.load(open(OUT / "probeB2_summary.json", encoding="utf-8"))
seeds = ["42", "43", "44", "45", "46"]


def restrict(filt):
    div = 0
    advs = []
    wf_list, we_list = [], []
    for s in seeds:
        m = {k: v for k, v in d["per_seed"][s]["macro"].items() if filt(k)}
        wf = max(m, key=lambda k: (m[k]["F"], -list(m).index(k)))
        we = max(m, key=lambda k: (m[k]["E2E"], -list(m).index(k)))
        div += wf != we
        advs.append((m[we]["E2E"] - m[wf]["E2E"]) * 100)
        wf_list.append(wf)
        we_list.append(we)
    return div, float(np.mean(advs)), advs, wf_list, we_list


for label, filt in [("K>=2", lambda k: not k.endswith("K1")),
                    ("K=2", lambda k: k.endswith("K2")),
                    ("K=4", lambda k: k.endswith("K4")),
                    ("K=8", lambda k: k.endswith("K8")),
                    ("K>=2 multiling-only", lambda k: not k.endswith("K1") and (k.startswith("multilingual") or k.startswith("bge-m3")))]:
    div, ma, advs, wfs, wes = restrict(filt)
    print(f"{label:22s} div={div}/5 mean_adv={ma:.3f}pp per_seed={[round(a, 2) for a in advs]}")
    print(f"    F-wins={set(wfs)}  E2E-wins={set(wes)}")

print("\nseed42 K=4 configs sorted by F (name | C | A? | F | E2E):")
m = d["per_seed"]["42"]["macro"]
for k in sorted([k for k in m if k.endswith("K4")], key=lambda k: -m[k]["F"]):
    v = m[k]
    print(f"  {k:32s} C={v['C']:.3f} F={v['F']:.3f} E2E={v['E2E']:.3f}")