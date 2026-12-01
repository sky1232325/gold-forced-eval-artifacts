"""Work package B: retriever-fair gold-included protocol (common distractors).

The natural gold-forced metric F scores each retriever on {gold} + that retriever's
own top-(K-1) non-gold candidates. Weak retrievers bring weak distractors, inflating F.
This control replaces the retriever-specific distractors with a SINGLE shared set per
query (union of all retrievers' top-K non-gold, pick K-1 by cross-retriever frequency,
tie-break by intent id). Every retriever is then scored on {gold}+shared. Because the
discriminative classifier is candidate-agnostic (full-space scores), F_common is identical
across retrievers: the inversion vanishes by construction, isolating distractor composition
as the sole source of F's retriever-dependence beyond coverage.

Offline: uses cached top-k (outputs_v12/topk_cache_massive.npz) + locked score matrices.
"""
from __future__ import annotations
import json, glob, os
from collections import Counter
import numpy as np

BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
TOPK = os.path.join(BASE, "outputs_v12", "topk_cache_massive.npz")
LOCALES = ["am-ET", "jv-ID", "my-MM", "sw-KE"]
K = 4
ANCHOR = ("e5-base-v2", "bge-m3")

def restricted_pred(scores, cands):
    preds = np.empty(len(cands), dtype=np.int64)
    for i, c in enumerate(cands):
        sub = scores[i, c]
        preds[i] = c[int(np.argmax(sub))]
    return preds

def natural_F(scores, gold, topk, k):
    fc = []
    for g, c in zip(gold, topk):
        ng = [x for x in c[:k] if x != g][:k-1]
        fc.append(ng + [int(g)])
    return float((restricted_pred(scores, fc) == gold).mean()), fc

def coverage(gold, topk, k):
    return float(np.mean([g in c[:k] for g, c in zip(gold, topk)]))

def e2e(scores, gold, topk, k):
    cand = [c[:k] for c in topk]
    cov = np.array([g in c for g, c in zip(gold, cand)])
    pred = restricted_pred(scores, cand)
    return float(((pred == gold) & cov).mean())

def shared_distractors(topk_by_retr, gold, k):
    """Per query: union of non-gold top-k across retrievers, pick k-1 by frequency."""
    n = len(gold)
    shared = []
    for i in range(n):
        cnt = Counter()
        for r, tk in topk_by_retr.items():
            for x in tk[i][:k]:
                if x != gold[i]:
                    cnt[int(x)] += 1
        # most frequent first, tie-break by intent id (deterministic, retriever-independent)
        ordered = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        d = [x for x, _ in ordered[:k-1]]
        # pad if fewer than k-1 distinct distractors exist
        if len(d) < k-1:
            for x in range(60):
                if x != gold[i] and x not in d:
                    d.append(x)
                if len(d) == k-1:
                    break
        shared.append(d)
    return shared

def common_F(scores, gold, shared):
    fc = [d + [int(g)] for d, g in zip(shared, gold)]
    return float((restricted_pred(scores, fc) == gold).mean())

def find_seeds(system, locale):
    pat = os.path.join(BASE, "outputs*", f"scores_{system}_seed*_{locale}_test.npz")
    seeds = []
    for p in glob.glob(pat):
        s = int(os.path.basename(p).split("_seed")[1].split("_")[0])
        seeds.append((s, p))
    return sorted(seeds)

def score_path(system, seed, locale):
    pat = os.path.join(BASE, "outputs*", f"scores_{system}_seed{seed}_{locale}_test.npz")
    hits = glob.glob(pat)
    return hits[0] if hits else None

def main():
    d = np.load(TOPK, allow_pickle=True)
    retrs = sorted(set(k.split("|")[0] for k in d.keys()))
    systems = ["xlmr_ce", "xlmr_pairwise", "mbert_ce"]
    report = {"K": K, "locales": LOCALES, "retrievers": retrs, "anchor": ANCHOR, "systems": {}}
    for sys in systems:
        seeds = find_seeds(sys, LOCALES[0])
        if not seeds:
            continue
        per_seed = {}
        for seed, _ in seeds:
            # per retriever macro C/F/E and common F
            natF = {r: [] for r in retrs}; cov = {r: [] for r in retrs}; E = {r: [] for r in retrs}
            comF = []  # common F per locale (identical across retrievers)
            anchor_nat = []; anchor_com = []
            for loc in LOCALES:
                sp = score_path(sys, seed, loc)
                if sp is None:
                    comF = None; break
                s = np.load(sp, allow_pickle=True); scores = s["scores"]; gold = s["gold"]
                tk = {r: d[f"{r}|{loc}|test"] for r in retrs}
                shared = shared_distractors(tk, gold, K)
                cf = common_F(scores, gold, shared)
                comF.append(cf)
                for r in retrs:
                    f, _ = natural_F(scores, gold, tk[r], K)
                    natF[r].append(f); cov[r].append(coverage(gold, tk[r], K)); E[r].append(e2e(scores, gold, tk[r], K))
                # anchor pair natural F gap vs common gap (0)
                fa, _ = natural_F(scores, gold, tk[ANCHOR[0]], K)
                fb, _ = natural_F(scores, gold, tk[ANCHOR[1]], K)
                anchor_nat.append((fa - fb) * 100)
                anchor_com.append(0.0)
            if comF is None:
                continue
            macro = {r: {"C": float(np.mean(cov[r])), "F": float(np.mean(natF[r])), "E2E": float(np.mean(E[r]))} for r in retrs}
            # selection by natural F vs by E2E
            f_win = max(retrs, key=lambda r: macro[r]["F"])
            e_win = max(retrs, key=lambda r: macro[r]["E2E"])
            best_E = max(macro[r]["E2E"] for r in retrs)
            regret_F = (best_E - macro[f_win]["E2E"]) * 100
            regret_E = (best_E - macro[e_win]["E2E"]) * 100
            per_seed[seed] = {
                "macro": macro,
                "common_F_macro": float(np.mean(comF)),
                "common_F_per_locale": comF,
                "F_winner": f_win, "E_winner": e_win,
                "regret_select_by_F_pp": regret_F,
                "regret_select_by_E_pp": regret_E,
                "anchor_natural_F_gap_pp": float(np.mean(anchor_nat)),
                "anchor_common_F_gap_pp": 0.0,
                "natural_F_spread_pp": (max(macro[r]["F"] for r in retrs) - min(macro[r]["F"] for r in retrs)) * 100,
                "common_F_spread_pp": 0.0,
            }
        report["systems"][sys] = {"seeds": [s for s, _ in seeds], "per_seed": per_seed}
    out = r"E:\RouteB_experiment_summary\reports\therapy_common_distractor.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    # console summary for xlmr_ce seed42
    s42 = report["systems"].get("xlmr_ce", {}).get("per_seed", {}).get(42, {})
    print("=== xlmr_ce seed42 ===")
    print("natural F spread pp:", round(s42.get("natural_F_spread_pp", 0), 2))
    print("common  F spread pp:", round(s42.get("common_F_spread_pp", 0), 2))
    print("common F macro:", round(s42.get("common_F_macro", 0), 4))
    print("anchor natural F gap pp (e5-bge):", round(s42.get("anchor_natural_F_gap_pp", 0), 2))
    print("F winner:", s42.get("F_winner"), "E winner:", s42.get("E_winner"))
    print("regret select-by-F pp:", round(s42.get("regret_select_by_F_pp", 0), 2))
    for r in ["e5-base-v2", "bge-m3"]:
        m = s42.get("macro", {}).get(r, {})
        print(f"  {r}: C={m.get('C',0):.4f} F={m.get('F',0):.4f} E2E={m.get('E2E',0):.4f}")
    print("WROTE", out)

if __name__ == "__main__":
    main()