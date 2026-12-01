"""T: retrospective coverage audit of available published / paper tables using coverage_audit_tool.
Produces a one-page table: per-table coverage spread + safety verdict; notes coverage-reporting rarity in the audit."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from coverage_audit_tool import audit

TABLES = {
 "WiTQA (Table 14, gold-included)": [
   {"retriever": "BM25", "C": .648, "F": .662, "E": .373},
   {"retriever": "mE5-base", "C": .872, "F": .593, "E": .487},
   {"retriever": "Contriever-BGE", "C": .882, "F": .610, "E": .514},
   {"retriever": "LaBSE", "C": .785, "F": .596, "E": .438}],
 "MASSIVE (Table 1, gold-forced)": [
   {"retriever": "bge-base-en", "C": .181, "F": .970, "E": .146},
   {"retriever": "e5-base", "C": .189, "F": .979, "E": .151},
   {"retriever": "mE5-base", "C": .832, "F": .631, "E": .502},
   {"retriever": "bge-m3", "C": .852, "F": .628, "E": .508}],
}

def main():
    out = {}
    for name, rows in TABLES.items():
        out[name] = audit(rows)
    # coverage-reporting rarity among the 15 (c) audited papers: per-retriever coverage@k essentially never tabulated
    out["audit_coverage_reporting"] = {"n_c_papers": 15, "n_reporting_per_retriever_coverage_at_k": 0,
        "note": "None of the 15 gold-included (c) papers tabulates per-retriever coverage@k, so a reader cannot certify F-only comparison safety from the published table; the tool flags such tables 'coverage not reported'."}
    dst = r"E:\RouteB_experiment_summary\reports\t_retrospective_audit.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for name, o in out.items():
        if "coverage_spread" in o: print(name, "spread", o["coverage_spread"], "safe", o["comparison_safe"])
    print("WROTE", dst)

if __name__ == "__main__":
    main()