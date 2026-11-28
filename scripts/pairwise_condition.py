"""Selection-inversion condition: F_i - F_j = (E_i - E_j) + (U_i - U_j), U=(1-C)*F_unc.
When E_j > E_i, gold-forced selection prefers i iff U_i - U_j > E_j - E_i.
All-pairwise audit over 8 retrievers x 4 MASSIVE locales x 5 seeds, plus full
C/F_cov/F_unc/U/E table for the appendix. CPU only; reuses mechanism_full caches.
"""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np
import mechanism_full as mf

OUT = mf.OUT_MECH / "pairwise_condition_report.json"


def main():
    cm = np.load(mf.CACHE_M)
    names4 = ["bge-base-en-v1.5", "e5-base-v2", "multilingual-e5-base", "bge-m3"]
    names6 = [p["name"] for p in mf.POOL6]
    allM = sorted(set(names4) | set(names6))
    percell = {}
    for s in mf.SEEDS:
        for loc in mf.LOCS_M:
            z = np.load(mf.V12 / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            sc, gold = z["scores"], z["gold"]
            for name in allM:
                m = mf.metrics_per_retriever(sc, gold, cm[f"{name}|{loc}|test"])
                U = (1 - m["C"]) * m["F_unc"]
                percell[(s, loc, name)] = {"C": m["C"], "F_cov": m["F_cov"], "F_unc": m["F_unc"],
                                           "U": U, "F": m["F"], "E": m["E"]}
    # identity check F = E + U
    err = max(abs(v["F"] - v["E"] - v["U"]) for v in percell.values())
    # seed-mean per locale table
    table = {}
    for loc in mf.LOCS_M:
        table[loc] = {}
        for name in allM:
            rows = [percell[(s, loc, name)] for s in mf.SEEDS]
            table[loc][name] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                                for k in ("C", "F_cov", "F_unc", "U", "F", "E")}
    # pairwise per locale (seed-mean), and per-seed inversion counts
    pairs = {}
    inv_counts = {}
    for loc in mf.LOCS_M:
        rows = []
        n_inv = 0
        n_pairs = 0
        for a, b in itertools.combinations(allM, 2):
            dE = np.mean([percell[(s, loc, a)]["E"] - percell[(s, loc, b)]["E"] for s in mf.SEEDS])
            dU = np.mean([percell[(s, loc, a)]["U"] - percell[(s, loc, b)]["U"] for s in mf.SEEDS])
            dF = np.mean([percell[(s, loc, a)]["F"] - percell[(s, loc, b)]["F"] for s in mf.SEEDS])
            fw = a if dF > 0 else b
            ew = a if dE > 0 else b
            inv = fw != ew
            regret = abs(dE)
            # condition margin: with E_j>E_i (loser-under-E = the one with smaller E),
            # inversion iff dU_over_Eloser > -dE_over_Eloser
            if dE < 0:
                margin = dU + dE   # >0 iff F prefers a despite E preferring b
            else:
                margin = -dU - dE  # >0 iff F prefers b despite E preferring a
            rows.append({"pair": [a, b], "dE_pp": round(dE * 100, 2), "dU_pp": round(dU * 100, 2),
                         "dF_pp": round(dF * 100, 2), "F_winner": fw, "E_winner": ew,
                         "inverted": bool(inv), "regret_pp": round(regret * 100, 2),
                         "condition_margin_pp": round(margin * 100, 2),
                         "condition_holds": bool(inv == (margin > 0))})
            n_pairs += 1
            n_inv += int(inv)
        pairs[loc] = rows
        inv_counts[loc] = {"inverted_pairs": n_inv, "total_pairs": n_pairs}
    # per-seed inversion census (all locales pooled)
    per_seed = {}
    for s in mf.SEEDS:
        tot = inv = 0
        for loc in mf.LOCS_M:
            for a, b in itertools.combinations(allM, 2):
                fa, fb = percell[(s, loc, a)]["F"], percell[(s, loc, b)]["F"]
                ea, eb = percell[(s, loc, a)]["E"], percell[(s, loc, b)]["E"]
                tot += 1
                inv += int((fa > fb) != (ea > eb))
        per_seed[str(s)] = {"inverted": inv, "total": tot}
    mf.write_json(OUT, {
        "design": "F=E+U with U=(1-C)*F_unc; inversion iff uncovered-inflation差 outweighs end-to-end差; all 28 pairs x 4 locales, seed-mean; per-seed census",
        "identity_max_abs_error": float(err),
        "appendix_table_seed_mean": table,
        "pairwise_seed_mean": pairs,
        "inversion_counts_seed_mean": inv_counts,
        "inversion_census_per_seed": per_seed,
    })
    print("identity err", err)
    print(json.dumps(inv_counts))
    print(json.dumps(per_seed))


if __name__ == "__main__":
    main()