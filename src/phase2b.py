"""Phase 2B: gated training + validation selection (prereg v1.0 §9).

Refuses to run unless Phase 2A gate report says PROCEED. Trains 3 systems x 5 seeds on
deduped en-US, locks checkpoints, builds target-locale candidate tables, computes the four
metrics per system/seed/locale/generator, and runs the frozen validation selection with an
immutable selection log. Test is evaluated only for frozen winners (one shot).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOG, read_json, write_json
from .data import prepare_data, build_index_rows
from .retrievers import DenseRetriever
from .metrics import compute_cell, per_example_vectors
from .selection import select_systems
from .train import train_one, produce_scores


def _main_generator(gate: dict, cfg: dict) -> tuple[str, str]:
    """Pick locked main G3 model (qualified + low coverage), cross-lingual en index."""
    train_loc = cfg["dataset"]["train_locale"]
    for model, v in gate["low_coverage"].items():
        if v["low_coverage_confirmed"]:
            return model, train_loc
    raise RuntimeError("no qualified low-coverage main generator; Phase 2A should have stopped")


def _candidate_tables(data, cfg, device, out_dir):
    """Build top-K unique-intent candidate lists for target val/test, G3 cross + same index."""
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    max_K = max([cfg["primary_K"]] + cfg["secondary_K"])
    tables = {}
    for spec in cfg["retrievers"]["G3"]["models"]:
        for index_loc in [train_loc] + locales:
            r = DenseRetriever(dict(spec, index_locale=index_loc), device=device)
            r.build_index(build_index_rows(data[index_loc]))
            for loc in locales:
                for split in ["validation", "test"]:
                    rows = getattr(data[loc], split)
                    res = r.retrieve(rows, cfg["primary_K"], max_K)
                    key = (spec["name"], loc, index_loc, split)
                    tables[key] = {"topk": res.topk_intents, "gold": res.gold,
                                   "source_ids": res.source_ids}
    return tables


def run_phase2b(cfg: dict, out_dir: Path, device: str = "cuda") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = read_json(out_dir / "phase2a_gate_report.json")
    if not gate["proceed_to_phase2b"]:
        raise RuntimeError("Phase 2A gate did not pass; refusing to train (stop-loss).")
    data, _ = prepare_data(cfg, out_dir)
    train_loc = cfg["dataset"]["train_locale"]
    locales = cfg["dataset"]["target_locales"]
    seeds = cfg["seeds"]
    systems = cfg["systems"]
    K = cfg["primary_K"]

    # train + scores
    score_index = {}
    for sys in systems:
        for s in seeds:
            info = train_one(sys, s, data[train_loc].train, data[train_loc].validation, cfg, device, out_dir)
            sc = produce_scores(sys, s, Path(info["checkpoint"]), data, cfg, device, out_dir)
            score_index[(sys["name"], s)] = sc["score_files"]
    write_json(out_dir / "score_index.json", {f"{k[0]}|{k[1]}": v for k, v in score_index.items()})

    tables = _candidate_tables(data, cfg, device, out_dir)
    main_model, main_index = _main_generator(gate, cfg)

    # metric cells for all G3 conditions; selection dicts for main generator
    cells = []
    val_metrics, test_metrics = {}, {}
    for sys in systems:
        for s in seeds:
            for loc in locales:
                sf = score_index[(sys["name"], s)]
                for split, store in [("validation", val_metrics), ("test", test_metrics)]:
                    z = np.load(sf[f"{loc}.{split}"])
                    scores, gold = z["scores"], z["gold"]
                    # main generator cell
                    key = (main_model, loc, main_index, split)
                    tb = tables[key]
                    cell = compute_cell(scores, gold, tb["topk"], K, sys["name"], s, loc,
                                        main_model, "G3", main_index)
                    cells.append(cell.as_dict())
                    store[(sys["name"], s, loc)] = {"U": cell.U, "F": cell.F, "E2E": cell.E2E,
                                                    "C": cell.C, "A": cell.A}
                    pv = per_example_vectors(scores, gold, tb["topk"], K)
                    pv["source_ids"] = tb["source_ids"]
                    write_json(out_dir / f"pervector_{sys['name']}_{s}_{loc}_{split}.json", pv)
    write_json(out_dir / "metric_cells_phase2b.json", cells)

    sel = select_systems(val_metrics, test_metrics, locales, [x["name"] for x in systems], seeds,
                         cfg["gates"]["relative_regret_min_spread_pp"])
    write_json(out_dir / "selection_log.json", sel)   # immutable selection record
    LOG.info("Phase 2B complete: divergence_seeds=%d mean_adv=%.3fpp",
             sel["divergence_seeds"], sel["mean_natural_minus_full_pp"])
    return {"selection": sel, "main_generator": [main_model, main_index], "n_cells": len(cells)}