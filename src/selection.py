"""Validation-set system selection and test regret (prereg v1.0 §6, v1.1 §2).

Three frozen selection rules per seed: full-space, gold-forced@4, natural-E2E@4.
Deployment target = equal-weight macro average over the 4 target locales.
Each rule selects once on validation; test evaluates only the frozen winner.

Regret (descriptive, post-hoc):
  R_abs(r,s) = max_m E2E_test(m,s) - E2E_test(winner_r,s)
  G(s)       = max_m E2E_test(m,s) - min_m E2E_test(m,s)   (oracle spread)
  R_rel(r,s) = R_abs / G, defined only when G >= 0.5 pp else NA.

Main upgrade gate compares natural-E2E vs full-space winner test E2E paired advantage
(>= 1.0 pp, cluster CI excludes 0) -- NOT distance to oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

RULES = ["full", "gold_forced@4", "natural_e2e@4"]


@dataclass
class SelectionRecord:
    seed: int
    rule: str
    winner: str
    val_score: float
    test_e2e: float
    test_full: float

    def as_dict(self) -> dict:
        return asdict(self)


def macro_value(per_locale: dict[str, float], locales: list[str]) -> float:
    vals = [per_locale[l] for l in locales if l in per_locale]
    return float(np.mean(vals)) if vals else 0.0


def select_systems(val_metrics: dict, test_metrics: dict, locales: list[str],
                   systems: list[str], seeds: list[int], min_spread_pp: float = 0.5) -> dict:
    """val_metrics/test_metrics: keyed (system, seed, locale) -> dict with U/F/E2E.

    Returns selection records, per-seed regret, divergence and paired advantage.
    """
    records: list[SelectionRecord] = []
    per_seed: dict[int, dict] = {}
    for s in seeds:
        # validation macro scores per system per rule
        val_by_sys = {}
        for m in systems:
            full = macro_value({l: val_metrics[(m, s, l)]["U"] for l in locales}, locales)
            forced = macro_value({l: val_metrics[(m, s, l)]["F"] for l in locales}, locales)
            nate2e = macro_value({l: val_metrics[(m, s, l)]["E2E"] for l in locales}, locales)
            val_by_sys[m] = {"full": full, "gold_forced@4": forced, "natural_e2e@4": nate2e}
        winners = {}
        for rule in RULES:
            # tie-break: deterministic by system order (frozen)
            w = max(systems, key=lambda m: (val_by_sys[m][rule], -systems.index(m)))
            winners[rule] = w
            tm = test_metrics[(w, s, locales[0])]  # placeholder; macro computed below
            test_e2e = macro_value({l: test_metrics[(w, s, l)]["E2E"] for l in locales}, locales)
            test_full = macro_value({l: test_metrics[(w, s, l)]["U"] for l in locales}, locales)
            records.append(SelectionRecord(s, rule, w, val_by_sys[w][rule], test_e2e, test_full))
        # oracle spread on test E2E across systems
        test_e2e_by_sys = {m: macro_value({l: test_metrics[(m, s, l)]["E2E"] for l in locales}, locales)
                           for m in systems}
        best = max(test_e2e_by_sys.values())
        worst = min(test_e2e_by_sys.values())
        G_pp = (best - worst) * 100.0
        regret = {}
        for rule in RULES:
            w = winners[rule]
            r_abs_pp = (best - test_e2e_by_sys[w]) * 100.0
            r_rel = (r_abs_pp / G_pp * 100.0) if G_pp >= min_spread_pp else None
            regret[rule] = {"winner": w, "R_abs_pp": r_abs_pp,
                            "R_rel_pct": r_rel, "G_pp": G_pp,
                            "R_rel_note": None if G_pp >= min_spread_pp else "NA-small oracle spread"}
        # divergence + paired advantage natural vs full
        div = winners["natural_e2e@4"] != winners["full"]
        adv_pp = (test_e2e_by_sys[winners["natural_e2e@4"]] - test_e2e_by_sys[winners["full"]]) * 100.0
        per_seed[s] = {"winners": winners, "regret": regret, "oracle_spread_pp": G_pp,
                       "divergence_natural_vs_full": div,
                       "natural_minus_full_test_e2e_pp": adv_pp,
                       "test_e2e_by_system": test_e2e_by_sys}
    # aggregate
    div_seeds = sum(1 for s in seeds if per_seed[s]["divergence_natural_vs_full"])
    advs = [per_seed[s]["natural_minus_full_test_e2e_pp"] for s in seeds]
    return {
        "records": [r.as_dict() for r in records],
        "per_seed": per_seed,
        "divergence_seeds": div_seeds,
        "mean_natural_minus_full_pp": float(np.mean(advs)),
        "per_seed_advantage_pp": dict(zip(seeds, advs)),
    }