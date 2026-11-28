"""Phase 2A: data integrity + validation retrieval gate (prereg v1.0 §9, v1.1 §1.3).

Runs BEFORE any training. Computes validation coverage-only for G1-G4 condition cells,
evaluates the non-strawman qualification gate and the low-coverage gate, and writes a
PASS/FAIL report. If gates fail, stops here (no training matrix, no target test).
Also emits the validation-only continuous coverage profile (v1.1 secondary analysis A).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOG, write_json, write_manifest
from .data import prepare_data, get_intent_names, build_index_rows
from .retrievers import DenseRetriever, IntentNameRetriever


def _g3_models(cfg):
    return cfg["retrievers"]["G3"]["models"]


def _g1_models(cfg):
    return cfg["retrievers"]["G1"]["models"]


def build_coverage_cells(data: dict, cfg: dict, device: str, out_dir: Path) -> list[dict]:
    """Compute validation coverage@K for each unique retrieval condition cell.

    Cell = retriever revision x query locale x index locale x K. Coverage computed once
    per cell from the unique query candidate table (not expanded by system/seed).
    """
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    Ks = [cfg["primary_K"]] + cfg["secondary_K"]
    max_K = max(Ks)
    intent_names = get_intent_names(cfg)
    cells: list[dict] = []

    # cache indices per (model, index_locale)
    index_cache: dict[tuple, DenseRetriever] = {}

    def get_indexed(spec: dict, index_locale: str) -> DenseRetriever:
        key = (spec["name"], index_locale)
        if key not in index_cache:
            r = DenseRetriever(spec, device=device)
            r.build_index(build_index_rows(data[index_locale]))
            r.spec = dict(spec, index_locale=index_locale)
            index_cache[key] = r
        return index_cache[key]

    # G1: en query -> en index (anchor)
    for spec in _g1_models(cfg):
        r = get_indexed(spec, train_loc)
        res = r.retrieve(data[train_loc].validation, cfg["primary_K"], max_K)
        for K in Ks:
            cells.append(_cell(res, "G1", spec["name"], train_loc, train_loc, K, max_K))

    # G2: target query -> en index (stress arm, en models)
    for spec in _g1_models(cfg):
        r = get_indexed(spec, train_loc)
        for loc in locales:
            res = r.retrieve(data[loc].validation, cfg["primary_K"], max_K)
            for K in Ks:
                cells.append(_cell(res, "G2", spec["name"], loc, train_loc, K, max_K))

    # G3: multilingual, target query -> en index AND same-locale index (MAIN)
    for spec in _g3_models(cfg):
        for loc in locales:
            for index_loc in [train_loc, loc]:
                r = get_indexed(spec, index_loc)
                res = r.retrieve(data[loc].validation, cfg["primary_K"], max_K)
                for K in Ks:
                    cells.append(_cell(res, "G3", spec["name"], loc, index_loc, K, max_K))

    # G4: intent-name lower bound
    g4spec = {"base_model": "BAAI/bge-base-en-v1.5",
              "base_revision": cfg["retrievers"]["G1"]["models"][0]["revision"]}
    g4 = IntentNameRetriever(intent_names, g4spec, device=device)
    for loc in locales:
        res = g4.retrieve(data[loc].validation, cfg["primary_K"], max_K)
        for K in Ks:
            cells.append(_cell(res, "G4", "intent-name", loc, "intent-name", K, max_K))

    write_json(out_dir / "coverage_cells_validation.json", cells)
    return cells


def _cell(res, group, retriever, query_locale, index_locale, K, max_K) -> dict:
    from .retrievers import _coverage
    cov = _coverage(res.topk_intents, res.gold, K)
    return {"group": group, "retriever": retriever, "query_locale": query_locale,
            "index_locale": index_locale, "K": K, "coverage": cov,
            "n_queries": len(res.gold)}


def evaluate_gates(cells: list[dict], cfg: dict) -> dict:
    g = cfg["gates"]
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    K = cfg["primary_K"]
    g3 = [c for c in cells if c["group"] == "G3" and c["K"] == K]

    # non-strawman: same-language index coverage >= thr in >= n locales (per model)
    non_strawman = {}
    for model in sorted({c["retriever"] for c in g3}):
        same = [c for c in g3 if c["retriever"] == model and c["index_locale"] == c["query_locale"]]
        passed = [c["query_locale"] for c in same if c["coverage"] >= g["non_strawman_same_lang_coverage_min"]]
        non_strawman[model] = {"locales_passed": passed, "n_passed": len(passed),
                               "qualified": len(passed) >= g["non_strawman_same_lang_locales_min"]}
    any_qualified = any(v["qualified"] for v in non_strawman.values())

    # low coverage: cross-lingual (en index) coverage < thr in >= n locales, among qualified models
    low_cov = {}
    qualified_models = [m for m, v in non_strawman.items() if v["qualified"]]
    for model in qualified_models:
        cross = [c for c in g3 if c["retriever"] == model and c["index_locale"] == train_loc]
        low = [c["query_locale"] for c in cross if c["coverage"] < g["low_coverage_cross_lang_threshold"]]
        low_cov[model] = {"locales_low": low, "n_low": len(low),
                          "low_coverage_confirmed": len(low) >= g["low_coverage_cross_lang_locales_min"]}
    any_low = any(v["low_coverage_confirmed"] for v in low_cov.values())

    proceed = any_qualified and any_low
    return {"non_strawman": non_strawman, "any_qualified": any_qualified,
            "low_coverage": low_cov, "any_low_coverage": any_low,
            "proceed_to_phase2b": proceed,
            "decision": "PROCEED" if proceed else "STOP_LOSS"}


def run_phase2a(cfg: dict, out_dir: Path, device: str = "cuda") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data, prep = prepare_data(cfg, out_dir)
    cells = build_coverage_cells(data, cfg, device, out_dir)
    gates = evaluate_gates(cells, cfg)
    write_json(out_dir / "phase2a_gate_report.json", gates)
    # validation-only continuous coverage profile (G3, K=4)
    profile = [c for c in cells if c["group"] == "G3" and c["K"] == cfg["primary_K"]]
    write_json(out_dir / "coverage_profile_validation.json", profile)
    write_manifest(out_dir, [out_dir / "phase2a_gate_report.json",
                             out_dir / "coverage_cells_validation.json",
                             out_dir / "dedup_report.json", out_dir / "alignment_report.json"],
                   extra={"phase": "2A", "decision": gates["decision"]})
    LOG.info("Phase 2A decision: %s (qualified=%s low_coverage=%s)",
             gates["decision"], gates["any_qualified"], gates["any_low_coverage"])
    return {"gates": gates, "prep": prep, "n_cells": len(cells)}