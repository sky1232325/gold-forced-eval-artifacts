"""Four deployment metrics + frozen mechanism decomposition (prereg v1.0 §5, v1.1 §1.2).

Given a classifier's full 60-intent score matrix and per-query candidate intent lists:
  U  full-space accuracy (argmax over all intents)
  C  gold coverage@K
  A  natural conditional accuracy (argmax within natural candidates, on covered rows only)
  F  gold-forced restricted accuracy (top K-1 non-gold + gold, over ALL rows)
  E2E = C * A  (gold miss counted wrong)

Decomposition (verified identities):
  M = (1-C) * A            miss penalty
  S = A - U                covered-subset + candidate-set contrast
  Q = E2E - U = S - M      deployment difference
  D = F - E2E = (F-A) + M  protocol gap
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class MetricCell:
    system: str
    seed: int
    locale: str
    retriever: str
    group: str
    index_locale: str
    K: int
    n: int
    U: float
    C: float
    A: float
    F: float
    E2E: float
    M: float
    S: float
    Q: float
    D: float
    F_minus_A: float

    def as_dict(self) -> dict:
        return asdict(self)


def _restricted_pred(scores: np.ndarray, candidates: list[list[int]]) -> np.ndarray:
    """argmax of classifier score within each query's candidate intent set."""
    preds = np.empty(len(candidates), dtype=np.int64)
    for i, cand in enumerate(candidates):
        if not cand:
            preds[i] = int(np.argmax(scores[i]))
            continue
        sub = scores[i, cand]
        preds[i] = cand[int(np.argmax(sub))]
    return preds


def compute_cell(scores: np.ndarray, gold: np.ndarray, topk: list[list[int]], K: int,
                 system: str, seed: int, locale: str, retriever: str, group: str,
                 index_locale: str) -> MetricCell:
    n = len(gold)
    candK = [t[:K] for t in topk]
    covered = np.array([g in c for g, c in zip(gold, candK)], dtype=bool)
    C = float(covered.mean()) if n else 0.0

    full_pred = np.argmax(scores, axis=1)
    U = float((full_pred == gold).mean()) if n else 0.0

    nat_pred = _restricted_pred(scores, candK)
    nat_correct = (nat_pred == gold)
    A = float(nat_correct[covered].mean()) if covered.any() else 0.0
    E2E = float((nat_correct & covered).mean()) if n else 0.0   # == C*A

    # gold-forced: top K-1 non-gold natural candidates + gold
    forced_cand: list[list[int]] = []
    for g, c in zip(gold, candK):
        non_gold = [x for x in c if x != g][: K - 1]
        forced_cand.append(non_gold + [int(g)])
    forced_pred = _restricted_pred(scores, forced_cand)
    F = float((forced_pred == gold).mean()) if n else 0.0

    M = (1.0 - C) * A
    S = A - U
    Q = E2E - U
    D = F - E2E
    cell = MetricCell(system, seed, locale, retriever, group, index_locale, K, n,
                      U, C, A, F, E2E, M, S, Q, D, F - A)
    _verify_identities(cell)
    return cell


def _verify_identities(c: MetricCell, tol: float = 1e-9) -> None:
    assert abs(c.E2E - c.C * c.A) < tol, "E2E != C*A"
    assert abs(c.Q - (c.S - c.M)) < tol, "Q != S-M"
    assert abs(c.D - (c.F_minus_A + c.M)) < tol, "D != (F-A)+M"
    assert abs(c.Q - (c.E2E - c.U)) < tol, "Q != E2E-U"
    assert abs(c.D - (c.F - c.E2E)) < tol, "D != F-E2E"


def per_example_vectors(scores: np.ndarray, gold: np.ndarray, topk: list[list[int]], K: int) -> dict:
    """Persist per-example correctness flags for audit / cluster bootstrap."""
    candK = [t[:K] for t in topk]
    covered = np.array([g in c for g, c in zip(gold, candK)], dtype=bool)
    nat_pred = _restricted_pred(scores, candK)
    full_pred = np.argmax(scores, axis=1)
    return {
        "covered": covered.astype(int).tolist(),
        "full_correct": (full_pred == gold).astype(int).tolist(),
        "natural_correct": ((nat_pred == gold) & covered).astype(int).tolist(),
        "gold": gold.tolist(),
    }