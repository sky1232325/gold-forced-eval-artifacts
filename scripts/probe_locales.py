"""Exploratory feasibility probe (NOT part of frozen Phase 2 judgment).

Question: does a NON-STRAWMAN low-coverage regime exist anywhere in MASSIVE?
Phase 2A stopped loss on de/fr/es/ja (cross-lingual coverage 0.92-0.95).
This probe extends target locales along a resource/distance gradient and asks,
per locale: same-language coverage@4 >= 0.90 (qualification) AND cross-lingual
(en-index) coverage@4 < 0.90 (low coverage). Validation only; test never opened.
Outputs go to outputs_probe/ and do not touch frozen outputs/.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_protocol, write_json, LOG
from src.data import prepare_data
from src.phase2a import build_coverage_cells

PROBE_LOCALES = [
    # mid-resource, distant script / alignment
    "zh-CN", "zh-TW", "ko-KR", "th-TH", "vi-VN", "hi-IN", "bn-BD",
    "ta-IN", "te-IN", "ml-IN", "tr-TR", "he-IL", "el-GR", "hu-HU", "fi-FI",
    # low-resource
    "sw-KE", "am-ET", "km-KH", "my-MM", "jv-ID",
]


def main():
    cfg = copy.deepcopy(load_protocol(ROOT / "config" / "protocol.yaml"))
    cfg["dataset"]["target_locales"] = PROBE_LOCALES
    out = ROOT / "outputs_probe"
    out.mkdir(parents=True, exist_ok=True)

    data, prep = prepare_data(cfg, out)
    cells = build_coverage_cells(data, cfg, "cuda", out)

    g3 = [c for c in cells if c["group"] == "G3" and c["K"] == cfg["primary_K"]]
    models = sorted({c["retriever"] for c in g3})
    summary = {"probe_locales": PROBE_LOCALES, "models": {}}
    sweet = []
    for m in models:
        rows = {}
        for loc in PROBE_LOCALES:
            same = [c["coverage"] for c in g3
                    if c["retriever"] == m and c["query_locale"] == loc and c["index_locale"] == loc]
            cross = [c["coverage"] for c in g3
                     if c["retriever"] == m and c["query_locale"] == loc and c["index_locale"] == "en-US"]
            if not same or not cross:
                continue
            s, x = same[0], cross[0]
            qualified = s >= 0.90
            low = x < 0.90
            rows[loc] = {"same": round(s, 4), "cross_en": round(x, 4),
                         "qualified_same": qualified, "low_cross": low,
                         "sweet_spot": qualified and low}
            if qualified and low:
                sweet.append({"model": m, "locale": loc, "same": round(s, 4), "cross_en": round(x, 4)})
        summary["models"][m] = rows
    summary["sweet_spot_cells"] = sweet
    summary["n_sweet_locales_per_model"] = {
        m: sum(1 for r in summary["models"][m].values() if r["sweet_spot"]) for m in models}
    write_json(out / "probe_summary.json", summary)

    print("\n=== PROBE: same-lang / cross(en) coverage@4, validation ===")
    for m in models:
        print(f"\n{m}")
        for loc, r in summary["models"][m].items():
            flag = " <== SWEET SPOT" if r["sweet_spot"] else ""
            print(f"  {loc}: same={r['same']:.4f} cross={r['cross_en']:.4f}{flag}")
    print(f"\nsweet-spot cells: {len(sweet)}")
    LOG.info("probe done: %d sweet-spot cells", len(sweet))


if __name__ == "__main__":
    main()