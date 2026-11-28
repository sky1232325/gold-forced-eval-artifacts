"""Statistics: source-ID cluster bootstrap, Holm correction, dose-response (v1.0 §7, v1.1 §1.3).

Parallel rows sharing a source ID are one cluster. Bootstrap resamples source IDs jointly
across all cells/locales/systems/seeds (same multipliers), recomputing metrics on the rows
that exist in each cell. Training seeds are repeats, NOT bootstrap draws.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sstats


def cluster_bootstrap_ci(per_example: dict, source_ids: list[str], stat_fn, draws: int = 10000,
                         seed: int = 20261126, ci: float = 0.95) -> dict:
    """per_example: arrays aligned to source_ids. stat_fn(mask_indices) -> float.

    Resamples unique source IDs with replacement; a drawn ID contributes all its rows.
    """
    rng = np.random.default_rng(seed)
    sid = np.asarray(source_ids)
    uniq, inverse = np.unique(sid, return_inverse=True)
    groups = [np.where(inverse == k)[0] for k in range(len(uniq))]
    n_clusters = len(uniq)
    point = stat_fn(np.arange(len(sid)))
    vals = np.empty(draws)
    for b in range(draws):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([groups[d] for d in draw])
        vals[b] = stat_fn(idx)
    lo = (1 - ci) / 2
    hi = 1 - lo
    return {"point": float(point), "ci_low": float(np.quantile(vals, lo)),
            "ci_high": float(np.quantile(vals, hi)), "n_clusters": n_clusters, "draws": draws}


def paired_cluster_ci_diff(ids_a: list[str], correct_a: np.ndarray,
                           ids_b: list[str], correct_b: np.ndarray,
                           draws: int = 10000, seed: int = 20261126) -> dict:
    """Paired difference of two accuracy vectors aligned by source ID (joint resampling)."""
    assert ids_a == ids_b, "paired vectors must share source-ID ordering"
    diff = correct_a.astype(float) - correct_b.astype(float)

    def stat(idx):
        return float(diff[idx].mean())

    return cluster_bootstrap_ci({}, ids_a, stat, draws=draws, seed=seed)


def holm_correction(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def dose_response_spearman(cells: list[dict], coverage_key: str = "C", gap_key: str = "D",
                           range_min: float = 0.05) -> dict:
    """Descriptive Spearman rho across unique retrieval cells (K=4, G3 only).

    Each cell equal weight; ties averaged. If coverage range < range_min, mark
    range-restricted and do not estimate a stable slope. No significance filtering.
    """
    cov = np.array([c[coverage_key] for c in cells], dtype=float)
    gap = np.array([c[gap_key] for c in cells], dtype=float)
    rng = float(cov.max() - cov.min()) if len(cov) else 0.0
    if len(cov) < 3 or rng < range_min:
        return {"rho": None, "n_cells": len(cov), "coverage_range": rng,
                "range_restricted": True, "note": "slope not stably estimable"}
    rho, p = sstats.spearmanr(cov, gap)
    return {"rho": float(rho), "p_descriptive": float(p), "n_cells": len(cov),
            "coverage_range": rng, "range_restricted": False}