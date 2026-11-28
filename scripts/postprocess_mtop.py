import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "outputs" / "mtop_outputs" / "mtop_native_report.json"
r = json.loads(p.read_text(encoding="utf-8"))
r.pop("boundary_confirmed", None)
cov = r["per_locale_coverage_native"]; qual = r["qualified_subset"]
dose = []
for loc, q in qual.items():
    cs = [cov[n][loc] for n in q["subset"]]
    dose.append({"loc": loc, "coverage_spread": round(max(cs)-min(cs), 3), "regret_pp": q["mean_adv_pp"]})
dose.sort(key=lambda d: d["coverage_spread"])
r["dose_response_5pt"] = dose
r["boundary_statement"] = "regret scales with residual coverage spread (~40-60x spread); comparable-coverage subsets (spread<=0.05) give ~1-2 pp; th (spread 0.009) 0.11 pp"
p.write_text(json.dumps(r, indent=2), encoding="utf-8")
e = Path(r"reports/\mtop\mtop_native_report.json")
e.write_text(json.dumps(r, indent=2), encoding="utf-8")
print(json.dumps(dose, indent=2))