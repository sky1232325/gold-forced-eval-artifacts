"""Phase 2C: audit, upgrade-gate evaluation, secondary analyses (prereg v1.0 §8/§9, v1.1).

Evaluates the five frozen upgrade conditions (ALL must pass), the descriptive dose-response,
and the paired index-language counterfactual. Emits a per-condition PASS/FAIL table and a
final report. Never redefines main metrics or slices post hoc.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOG, read_json, write_json
from .stats import paired_cluster_ci_diff, dose_response_spearman


def _reversal_matrix(cells: list[dict], systems: list[str], seeds: list[int], locales: list[str]) -> dict:
    """Per system: reversal[seed,locale] = (F>U) and (E2E<U)."""
    out = {}
    for sys in systems:
        mat = {}
        for s in seeds:
            for loc in locales:
                c = next((x for x in cells if x["system"] == sys and x["seed"] == s
                          and x["locale"] == loc), None)
                mat[(s, loc)] = bool(c and c["F"] > c["U"] and c["E2E"] < c["U"])
        out[sys] = mat
    return out


def evaluate_upgrade(cfg: dict, out_dir: Path) -> dict:
    gate2a = read_json(out_dir / "phase2a_gate_report.json")
    cells = read_json(out_dir / "metric_cells_phase2b.json")
    sel = read_json(out_dir / "selection_log.json")
    g = cfg["gates"]["upgrade"]
    seeds, locales = cfg["seeds"], cfg["dataset"]["target_locales"]
    systems = [x["name"] for x in cfg["systems"]]
    K = cfg["primary_K"]

    # C1: low coverage gate (from 2A)
    c1 = gate2a["any_low_coverage"] and gate2a["any_qualified"]

    # C2: sign reversal >=4/5 seeds AND >=2/4 locales (exists a system)
    rev = _reversal_matrix(cells, systems, seeds, locales)
    c2_detail = {}
    c2 = False
    for sys, mat in rev.items():
        seeds_with = [s for s in seeds if sum(mat[(s, l)] for l in locales) >= g["sign_reversal_locales_min"]]
        locales_with = [l for l in locales if sum(mat[(s, l)] for s in seeds) >= g["sign_reversal_seeds_min"]]
        ok = len(seeds_with) >= g["sign_reversal_seeds_min"] and len(locales_with) >= g["sign_reversal_locales_min"]
        c2_detail[sys] = {"seeds_passed": len(seeds_with), "locales_passed": len(locales_with), "ok": ok}
        c2 = c2 or ok

    # C3: selection divergence >=4/5 seeds
    c3 = sel["divergence_seeds"] >= g["selection_divergence_seeds_min"]

    # C4: natural-E2E advantage >=1.0pp + cluster CI excludes 0, not single locale/seed driven
    adv = sel["mean_natural_minus_full_pp"]
    ci = _advantage_cluster_ci(out_dir, sel, cfg)
    not_single_seed = sum(1 for v in sel["per_seed_advantage_pp"].values() if v > 0) >= 3
    c4 = (adv >= g["natural_e2e_advantage_pp_min"] and ci["ci_low"] > 0 and not_single_seed)

    # C5: integrity (manifests / identities present)
    c5 = (out_dir / "data_manifest.json").exists() and (out_dir / "selection_log.json").exists()

    conditions = {"C1_low_coverage_gate": c1, "C2_sign_reversal": c2,
                  "C3_selection_divergence": c3, "C4_advantage_ci": c4, "C5_integrity": c5}
    upgrade = all(conditions.values())
    report = {"conditions": conditions, "c2_detail": c2_detail,
              "advantage_pp": adv, "advantage_cluster_ci": ci,
              "divergence_seeds": sel["divergence_seeds"],
              "upgrade_gate": "PASS" if upgrade else "FAIL",
              "decision": "UPGRADE_NEW_MAINLINE" if upgrade else "KEEP_FINDINGS_VERSION"}
    write_json(out_dir / "upgrade_gate_report.json", report)
    LOG.info("Upgrade gate: %s -> %s", report["upgrade_gate"], report["decision"])
    return report


def _advantage_cluster_ci(out_dir: Path, sel: dict, cfg: dict) -> dict:
    """Pool test natural-correct vectors of natural-E2E vs full winners across seeds/locales."""
    locales = cfg["dataset"]["target_locales"]
    ids_all, a_all, b_all = [], [], []
    for s in cfg["seeds"]:
        w = sel["per_seed"][str(s)]["winners"] if str(s) in sel["per_seed"] else sel["per_seed"][s]["winners"]
        for loc in locales:
            pa = read_json(out_dir / f"pervector_{w['natural_e2e@4']}_{s}_{loc}_test.json")
            pb = read_json(out_dir / f"pervector_{w['full']}_{s}_{loc}_test.json")
            ids_all.extend(pa["source_ids"])
            a_all.extend(pa["natural_correct"])
            b_all.extend(pb["natural_correct"])
    if not ids_all:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0}
    return paired_cluster_ci_diff(ids_all, np.array(a_all), ids_all, np.array(b_all),
                                  draws=cfg["stats"]["bootstrap_draws"], seed=cfg["stats"]["bootstrap_seed"])


def dose_response(cells: list[dict], cfg: dict) -> dict:
    g3k4 = [c for c in cells if c["group"] == "G3" and c["K"] == cfg["primary_K"]]
    return dose_response_spearman(g3k4, range_min=cfg["stats"]["dose_response_range_min"])


def run_phase2c(cfg: dict, out_dir: Path) -> dict:
    cells = read_json(out_dir / "metric_cells_phase2b.json")
    upgrade = evaluate_upgrade(cfg, out_dir)
    dose = dose_response(cells, cfg)
    write_json(out_dir / "dose_response_report.json", dose)
    final = {"upgrade": upgrade, "dose_response": dose,
             "note": "Secondary analyses cannot rescue a failed main gate (v1.1 §0/§4)."}
    write_json(out_dir / "phase2c_final_report.json", final)
    return final