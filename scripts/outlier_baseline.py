"""Work package D2: classifier-free outlier baseline bounds the alternative explanation.

Alternative explanation (Claude): high F_unc on uncovered queries might be trivial outlier
detection -- the gold intent is the semantic outlier among weak distractors, so a rule that
picks the candidate least similar to the rest of the candidate group reproduces F_unc without
any classifier discrimination. We compute that classifier-free rule on the SAME forced candidate
sets and compare to the trained classifier's F_unc. Offline: cached bge-m3 prototypes + top-k.
"""
from __future__ import annotations
import json, os
import numpy as np

BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
OUT = r"E:\RouteB_experiment_summary\reports"
LOCALES = ["am-ET", "jv-ID", "my-MM", "sw-KE"]
K = 4
RETRS = ["e5-base-v2", "bge-m3", "paraphrase-multilingual-MiniLM-L12-v2"]

def main():
    ref = np.load(os.path.join(BASE, "outputs_v12", "ref_emb_massive.npz"), allow_pickle=True)
    proto = ref["proto"]; proto = proto / (np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12)
    tk = np.load(os.path.join(BASE, "outputs_v12", "topk_cache_massive.npz"), allow_pickle=True)
    report = {"K": K, "rule": "pick candidate with lowest mean cosine to other candidates (semantic outlier)", "retrievers": {}}
    for r in RETRS:
        per_loc = {}
        for loc in LOCALES:
            s = np.load(os.path.join(BASE, "outputs_v12", f"scores_xlmr_ce_seed42_{loc}_test.npz"), allow_pickle=True)
            scores = s["scores"]; gold = s["gold"]
            topk = tk[f"{r}|{loc}|test"]
            unc_outlier = []; unc_clf = []; n_unc = 0
            for i in range(len(gold)):
                c = [int(x) for x in topk[i][:K]]
                if gold[i] in c:
                    continue  # uncovered only
                n_unc += 1
                ng = [x for x in c if x != gold[i]][:K-1]
                cand = ng + [int(gold[i])]
                P = proto[cand]                      # (k,1024)
                sim = P @ P.T                        # pairwise cosine
                np.fill_diagonal(sim, np.nan)
                mean_sim = np.nanmean(sim, axis=1)   # mean sim to others
                outlier = cand[int(np.nanargmin(mean_sim))]
                unc_outlier.append(int(outlier == gold[i]))
                # classifier F on forced set
                sub = scores[i, cand]
                clf = cand[int(np.argmax(sub))]
                unc_clf.append(int(clf == gold[i]))
            per_loc[loc] = {"n_uncovered": n_unc,
                            "F_unc_outlier": float(np.mean(unc_outlier)) if unc_outlier else 0.0,
                            "F_unc_classifier": float(np.mean(unc_clf)) if unc_clf else 0.0}
        macro_out = float(np.mean([per_loc[l]["F_unc_outlier"] for l in LOCALES]))
        macro_clf = float(np.mean([per_loc[l]["F_unc_classifier"] for l in LOCALES]))
        report["retrievers"][r] = {"per_locale": per_loc, "F_unc_outlier_macro": macro_out,
                                   "F_unc_classifier_macro": macro_clf,
                                   "fraction_explained": macro_out / macro_clf if macro_clf else 0.0}
        print(f"{r}: outlier F_unc={macro_out:.4f}  classifier F_unc={macro_clf:.4f}  explained={macro_out/macro_clf:.2%}", flush=True)
    with open(os.path.join(OUT, "outlier_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("WROTE outlier_baseline.json", flush=True)

if __name__ == "__main__":
    main()