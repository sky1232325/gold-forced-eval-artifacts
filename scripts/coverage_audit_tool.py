"""T: runnable coverage-audit tool (companion to Table 24 reporting template).
Input: JSON list of rows {retriever, C, F, F_cov?, E?} (per-query scores optional via --scores).
Output: per-retriever C*F_cov (or C*F fallback), coverage spread, and a 'comparison safe?' flag.
Usage: python coverage_audit_tool.py rows.json
Safety rule (descriptive, measured pools): spread <= 0.1 -> 'comparable'; else 'NOT safe (report E2E)'.
"""
import json, sys

def audit(rows, safe_spread=0.1):
    cs = [r["C"] for r in rows]
    spread = max(cs) - min(cs)
    out = []
    for r in rows:
        fc = r.get("F_cov", r.get("F"))
        prod = r["C"] * fc
        out.append({"retriever": r["retriever"], "C": round(r["C"], 4), "F": round(r.get("F", float("nan")), 4),
                    "F_cov": round(r.get("F_cov", float("nan")), 4) if "F_cov" in r else None,
                    "C_times_F_cov": round(prod, 4), "E": round(r["E"], 4) if "E" in r else None})
    safe = spread <= safe_spread
    return {"coverage_spread": round(spread, 4), "comparison_safe": safe,
            "verdict": "comparable (descriptive, within measured pools)" if safe else "NOT safe: report E2E / natural conditional accuracy",
            "rows": out}

def main():
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    print(json.dumps(audit(rows), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()