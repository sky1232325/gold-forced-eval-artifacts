"""Reviewer-round-3 fixes: uncovered/covered decomposition, 2x2 natural-candidate swap,
regret independence (LOO + unique sub-pools + MTOP out-of-sample), safe-boundary validation.

stage=cache : GPU. Cache top-8 tables for MASSIVE (8 retrievers) and MTOP (4), plus bge-m3
              intent prototypes and per-locale test query embeddings (MASSIVE).
stage=analyze: CPU. Reads cached tables + locked full-space score matrices; no retraining.
Outputs: reports/mechanism/decomposition_report.json, reports/mechanism/swap2x2_report.json,
         reports/pool/regret_independence_report.json
"""
from __future__ import annotations
import sys, json, random, itertools
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import LOG, write_json
from src.data import LocaleData, Row, build_index_rows, canonical_dedup
from src.retrievers import DenseRetriever
from src.stats import paired_cluster_ci_diff

V12 = ROOT / "outputs_v12"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
MTOP_SCORES = ROOT / "outputs" / "mtop_outputs"  # unpack scores_mtop.zip here (see README)
MTOP_DATA = ROOT / "data" / "mtop" / "mtop"
CACHE_M = V12 / "topk_cache_massive.npz"
CACHE_T = V12 / "topk_cache_mtop.npz"
REF_M = V12 / "ref_emb_massive.npz"
OUT_MECH = ROOT / "reports" / "mechanism"
OUT_POOL = ROOT / "reports" / "pool"
SEEDS = [42, 43, 44, 45, 46]
K = 4
LOCS_M = ["am-ET", "my-MM", "jv-ID", "sw-KE"]
LOCS_T = ["hi", "th", "de", "es", "fr"]
POOL6 = [
    {"name": "multilingual-e5-small", "repo": "intfloat/multilingual-e5-small", "kind": "sentence_transformers", "query_prefix": "query: ", "passage_prefix": "passage: "},
    {"name": "multilingual-e5-base", "repo": "intfloat/multilingual-e5-base", "kind": "sentence_transformers", "query_prefix": "query: ", "passage_prefix": "passage: "},
    {"name": "multilingual-e5-large", "repo": "intfloat/multilingual-e5-large", "kind": "sentence_transformers", "query_prefix": "query: ", "passage_prefix": "passage: "},
    {"name": "bge-m3", "repo": "BAAI/bge-m3", "kind": "hf_dense", "mode": "dense"},
    {"name": "LaBSE", "repo": "sentence-transformers/LaBSE", "kind": "sentence_transformers", "query_prefix": "", "passage_prefix": ""},
    {"name": "paraphrase-multilingual-MiniLM-L12-v2", "repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "kind": "sentence_transformers", "query_prefix": "", "passage_prefix": ""},
]
WEAK, STRONG = "e5-base-v2", "bge-m3"


def load_massive(cfg):
    data = {}
    for loc in [cfg["dataset"]["train_locale"]] + LOCS_M:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            for line in open(CANON / f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld, split).append(Row(**json.loads(line)))
        data[loc] = ld
    return data


def load_mtop(cfg):
    import csv
    from src.common import text_sha256
    def load(lang, vocab):
        ld = LocaleData(locale=lang)
        new = set()
        for fn, split in (("train", "train"), ("eval", "validation"), ("test", "test")):
            for line in csv.reader(open(MTOP_DATA / lang / f"{fn}.txt", encoding="utf-8"), delimiter="\t"):
                if len(line) < 6:
                    continue
                uid, intent, utt = line[0], line[1], line[3]
                if vocab is None:
                    new.add(intent)
                    idx = -1
                else:
                    idx = vocab.get(intent, -1)
                    if idx == -1:
                        continue
                getattr(ld, split).append(Row(source_id=uid, locale=lang, partition=split,
                                              intent=idx, utt=utt, norm_sha=text_sha256(utt)))
        return ld, new
    en_raw, en_intents = load("en", None)
    vocab = {n: i for i, n in enumerate(sorted(en_intents))}
    en, _ = load("en", vocab)
    data = {"en": en}
    for lang in LOCS_T:
        data[lang], _ = load(lang, vocab)
    dcfg = {"dataset": {"train_locale": "en", "target_locales": LOCS_T, "n_intents": len(vocab)},
            "training": cfg["training"], "dedup": cfg["dedup"]}
    data, _ = canonical_dedup(data, dcfg)
    return data


def stage_cache():
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    specs4 = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]
    names4 = [s["name"] for s in specs4]
    union = {s["name"]: s for s in specs4}
    for s in POOL6:
        union.setdefault(s["name"], s)
    # MASSIVE
    data = load_massive(cfg)
    train_loc = cfg["dataset"]["train_locale"]
    store = {}
    for name, spec in union.items():
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in LOCS_M:
            for split in ("validation", "test"):
                res = r.retrieve(getattr(data[loc], split), 8, max_K=8)
                store[f"{name}|{loc}|{split}"] = np.asarray(res.topk_intents, np.int32)
        LOG.info("massive indexed %s", name)
        del r
    np.savez_compressed(CACHE_M, **store)
    # reference embeddings for distractor strength
    ref_spec = next(s for s in specs4 if s["name"] == "bge-m3")
    ref = DenseRetriever(dict(ref_spec, index_locale=train_loc), device="cuda")
    ref.build_index(build_index_rows(data[train_loc]))
    emb, intents = ref._index_emb, ref._index_intents
    n = int(intents.max()) + 1
    proto = np.zeros((n, emb.shape[1]), np.float32)
    for j in range(n):
        m = emb[intents == j]
        if len(m):
            v = m.mean(0)
            proto[j] = v / (np.linalg.norm(v) + 1e-12)
    refs = {"proto": proto}
    for loc in LOCS_M:
        refs[f"qemb|{loc}"] = ref._query_emb([r.utt for r in data[loc].test])
    np.savez_compressed(REF_M, **refs)
    del ref
    import torch
    torch.cuda.empty_cache()
    # MTOP
    mdata = load_mtop(cfg)
    store = {}
    for spec in specs4:
        r = DenseRetriever(dict(spec, index_locale="en"), device="cuda")
        r.build_index(build_index_rows(mdata["en"]))
        for loc in LOCS_T:
            for split in ("validation", "test"):
                res = r.retrieve(getattr(mdata[loc], split), 8, max_K=8)
                store[f"{spec['name']}|{loc}|{split}"] = np.asarray(res.topk_intents, np.int32)
        LOG.info("mtop indexed %s", spec["name"])
        del r
    np.savez_compressed(CACHE_T, **store)
    LOG.info("cache done")


def forced_set(topk_row, g):
    nat = list(topk_row[:K])
    non_gold = [c for c in nat if c != g][:K - 1]
    return non_gold + [g]


def acc_set(sc, row, cands, g):
    vals = sc[row, cands]
    return int(cands[int(np.argmax(vals))] == g)


def metrics_per_retriever(scores, gold, topk):
    n = len(gold)
    cov = np.zeros(n, bool)
    fcov = np.zeros(n, np.float32)
    func = np.zeros(n, np.float32)
    e = np.zeros(n, np.float32)
    f = np.zeros(n, np.float32)
    for i in range(n):
        g = int(gold[i])
        nat = list(topk[i, :K])
        cov[i] = g in nat
        fs = forced_set(topk[i], g)
        f[i] = acc_set(scores, i, fs, g)
        e[i] = acc_set(scores, i, nat, g)
        if cov[i]:
            fcov[i] = f[i]
        else:
            func[i] = f[i]
    C = float(cov.mean())
    Fcov = float(fcov[cov].mean()) if cov.any() else 0.0
    Func = float(func[~cov].mean()) if (~cov).any() else 0.0
    return {"C": C, "F_cov": Fcov, "F_unc": Func, "F": float(f.mean()), "E": float(e.mean()),
            "n": n, "cov": cov, "f": f, "e": e}


def stage_analyze():
    OUT_MECH.mkdir(parents=True, exist_ok=True)
    OUT_POOL.mkdir(parents=True, exist_ok=True)
    cm = np.load(CACHE_M)
    ref = np.load(REF_M)
    proto = ref["proto"]
    names4 = ["bge-base-en-v1.5", "e5-base-v2", "multilingual-e5-base", "bge-m3"]
    names6 = [p["name"] for p in POOL6]
    allM = sorted(set(names4) | set(names6))

    # ---- MASSIVE per-retriever decomposition + distractor strength by regime ----
    dec = {}
    strength = {}
    percell = {}
    for s in SEEDS:
        for loc in LOCS_M:
            z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            sc, gold, sids = z["scores"], z["gold"], z["source_ids"]
            qe = ref[f"qemb|{loc}"]
            for name in allM:
                topk = cm[f"{name}|{loc}|test"]
                m = metrics_per_retriever(sc, gold, topk)
                percell[(s, loc, name)] = m
                ds_cov, ds_unc = [], []
                for i in range(len(gold)):
                    g = int(gold[i])
                    nat = list(topk[i, :K])
                    distr = [c for c in nat if c != g]
                    if not distr:
                        continue
                    v = float(np.mean([qe[i] @ proto[c] for c in distr]))
                    (ds_cov if m["cov"][i] else ds_unc).append(v)
                key = f"{name}|{loc}|{s}"
                dec[key] = {k: m[k] for k in ("C", "F_cov", "F_unc", "F", "E", "n")}
                strength[key] = {"distractor_sim_covered": float(np.mean(ds_cov)) if ds_cov else None,
                                 "distractor_sim_uncovered": float(np.mean(ds_unc)) if ds_unc else None,
                                 "n_covered": len(ds_cov), "n_uncovered": len(ds_unc)}
    # macro over seeds/locales
    macro = {}
    for name in allM:
        rows = [dec[f"{name}|{loc}|{s}"] for loc in LOCS_M for s in SEEDS]
        st = [strength[f"{name}|{loc}|{s}"] for loc in LOCS_M for s in SEEDS]
        macro[name] = {
            "C": float(np.mean([r["C"] for r in rows])),
            "F_cov": float(np.mean([r["F_cov"] for r in rows])),
            "F_unc": float(np.mean([r["F_unc"] for r in rows])),
            "F": float(np.mean([r["F"] for r in rows])),
            "E": float(np.mean([r["E"] for r in rows])),
            "distractor_sim_covered": float(np.mean([x["distractor_sim_covered"] for x in st if x["distractor_sim_covered"] is not None])),
            "distractor_sim_uncovered": float(np.mean([x["distractor_sim_uncovered"] for x in st if x["distractor_sim_uncovered"] is not None])),
        }
    # F_unc vs distractor strength across retriever x locale (seed-mean)
    xs, ys, labels = [], [], []
    for name in allM:
        for loc in LOCS_M:
            fu = np.mean([dec[f"{name}|{loc}|{s}"]["F_unc"] for s in SEEDS])
            ds = np.mean([strength[f"{name}|{loc}|{s}"]["distractor_sim_uncovered"] for s in SEEDS
                          if strength[f"{name}|{loc}|{s}"]["distractor_sim_uncovered"] is not None])
            xs.append(ds)
            ys.append(fu)
            labels.append(f"{name}|{loc}")
    rho = float(np.corrcoef(xs, ys)[0, 1])
    # paired CI: uncovered distractor sim strong - weak (same uncovered-by-weak queries? use per-locale intersect of uncovered sets)
    ci_unc = {}
    for loc in LOCS_M:
        z = np.load(V12 / f"scores_xlmr_ce_seed42_{loc}_test.npz")
        sids = z["source_ids"]
        gold = z["gold"]
        qe = ref[f"qemb|{loc}"]
        tw, ts = cm[f"{WEAK}|{loc}|test"], cm[f"{STRONG}|{loc}|test"]
        ids, va, vb = [], [], []
        for i in range(len(gold)):
            g = int(gold[i])
            if g in list(tw[i, :K]):
                continue
            dw = [c for c in tw[i, :K] if c != g]
            ds_ = [c for c in ts[i, :K] if c != g]
            if not dw or not ds_:
                continue
            ids.append(sids[i])
            va.append(float(np.mean([qe[i] @ proto[c] for c in ds_])))
            vb.append(float(np.mean([qe[i] @ proto[c] for c in dw])))
        ci_unc[loc] = paired_cluster_ci_diff(ids, np.array(va), ids, np.array(vb), draws=10000, seed=20261128)
    # contribution decomposition (Kitagawa) of F gap weak-strong, seed-mean per locale
    contrib = {}
    for loc in LOCS_M:
        cw = np.mean([dec[f"{WEAK}|{loc}|{s}"]["C"] for s in SEEDS])
        cs = np.mean([dec[f"{STRONG}|{loc}|{s}"]["C"] for s in SEEDS])
        uw = np.mean([dec[f"{WEAK}|{loc}|{s}"]["F_unc"] for s in SEEDS])
        us = np.mean([dec[f"{STRONG}|{loc}|{s}"]["F_unc"] for s in SEEDS])
        vw = np.mean([dec[f"{WEAK}|{loc}|{s}"]["F_cov"] for s in SEEDS])
        vs = np.mean([dec[f"{STRONG}|{loc}|{s}"]["F_cov"] for s in SEEDS])
        gapF = (cw * vw + (1 - cw) * uw) - (cs * vs + (1 - cs) * us)
        cov_term = (cw - cs) * ((vw + vs) / 2) + ((1 - cw) - (1 - cs)) * ((uw + us) / 2)
        rate_term = cw * (vw - vs) + (1 - cw) * (uw - us)
        unc_part = (1 - cw) * uw - (1 - cs) * us
        contrib[loc] = {"F_gap_pp": round(gapF * 100, 2), "coverage_weight_term_pp": round(cov_term * 100, 2),
                        "within_regime_rate_term_pp": round(rate_term * 100, 2),
                        "uncovered_component_pp": round(unc_part * 100, 2),
                        "uncovered_share_of_gap": round(unc_part / gapF, 3) if gapF else None}
    write_json(OUT_MECH / "decomposition_report.json", {
        "design": "F = C*F_cov + (1-C)*F_unc; F_cov = accuracy on covered queries (gold natural), F_unc = gold-forced accuracy on uncovered queries; distractor similarity by regime (bge-m3 prototypes)",
        "primary_K": K, "macro": macro,
        "spearman_note": "pearson r across retriever x locale between uncovered distractor sim and F_unc",
        "r_Func_vs_distractor_sim_uncovered": round(rho, 4),
        "paired_ci_uncovered_distractor_sim_strong_minus_weak": ci_unc,
        "contribution_decomposition_weak_minus_strong": contrib,
    })

    # ---- 2x2 swap on identical queries ----
    swap = {}
    for loc in LOCS_M:
        cells = {"cov_weak": [], "cov_strong": [], "unc_weak": [], "unc_strong": [], "unc_weak_natural": []}
        ids = {k: [] for k in cells}
        for s in SEEDS:
            z = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            sc, gold, sids = z["scores"], z["gold"], z["source_ids"]
            tw, ts = cm[f"{WEAK}|{loc}|test"], cm[f"{STRONG}|{loc}|test"]
            for i in range(len(gold)):
                g = int(gold[i])
                nw, ns = list(tw[i, :K]), list(ts[i, :K])
                dw = [c for c in nw if c != g][:K - 1]
                ds_ = [c for c in ns if c != g][:K - 1]
                if g in nw and g in ns and len(dw) == K - 1 and len(ds_) == K - 1:
                    cells["cov_weak"].append(acc_set(sc, i, dw + [g], g))
                    ids["cov_weak"].append(sids[i])
                    cells["cov_strong"].append(acc_set(sc, i, ds_ + [g], g))
                    ids["cov_strong"].append(sids[i])
                if g not in nw and len(dw) == K - 1:
                    cells["unc_weak"].append(acc_set(sc, i, dw + [g], g))
                    ids["unc_weak"].append(sids[i])
                    cells["unc_weak_natural"].append(acc_set(sc, i, nw, g))
                    ids["unc_weak_natural"].append(sids[i])
                    if len(ds_) == K - 1:
                        cells["unc_strong"].append(acc_set(sc, i, ds_ + [g], g))
                        ids["unc_strong"].append(sids[i])
        means = {k: round(float(np.mean(v)) * 100, 2) for k, v in cells.items() if v}
        cis = {}
        for a, b in (("cov_weak", "cov_strong"), ("unc_weak", "unc_strong"), ("unc_weak", "unc_weak_natural")):
            common = [i for i in ids[a] if i in set(ids[b])]
            da = dict(zip(ids[a], cells[a]))
            db = dict(zip(ids[b], cells[b]))
            va = np.array([da[i] for i in common], float)
            vb = np.array([db[i] for i in common], float)
            cis[f"{a}_minus_{b}"] = paired_cluster_ci_diff(common, va, common, vb, draws=10000, seed=20261128)
        swap[loc] = {"cell_means_pct": means, "n_cells": {k: len(v) for k, v in cells.items()}, "paired_ci": cis}
    write_json(OUT_MECH / "swap2x2_report.json", {
        "design": "2x2: coverage regime {covered-by-both, uncovered-by-weak} x distractor source {weak=e5-base-v2, strong=bge-m3}; identical queries within each regime; plus same-query gold-injection contrast (forced vs natural) at fixed weak distractors",
        "primary_K": K, "per_locale": swap,
    })

    # ---- regret independence: LOO + unique sub-pools (MASSIVE) ----
    valcell = {}
    for s in SEEDS:
        for loc in LOCS_M:
            zv = np.load(V12 / f"scores_xlmr_ce_seed{s}_{loc}_validation.npz")
            for name in names6:
                mv = metrics_per_retriever(zv["scores"], zv["gold"], cm[f"{name}|{loc}|validation"])
                valcell[(s, loc, name)] = mv
    covM = {(loc, n): percell[(42, loc, n)]["C"] for loc in LOCS_M for n in names6}
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0)]
    def draw_points(names, seed_rng):
        pts = []
        for loc in LOCS_M:
            for s in SEEDS:
                for size in (3, 4):
                    if size > len(names):
                        continue
                    for _ in range(40):
                        sub = seed_rng.sample(names, size)
                        ve = {n: valcell[(s, loc, n)]["E"] for n in sub}
                        vf = {n: valcell[(s, loc, n)]["F"] for n in sub}
                        we, wf = max(ve, key=ve.get), max(vf, key=vf.get)
                        regret = (percell[(s, loc, we)]["E"] - percell[(s, loc, wf)]["E"]) * 100
                        spread = max(covM[(loc, n)] for n in sub) - min(covM[(loc, n)] for n in sub)
                        pts.append({"loc": loc, "seed": s, "subset": tuple(sorted(sub)), "spread": spread, "regret_pp": regret})
        return pts
    def bin_summary(pts):
        out = []
        for lo, hi in bins:
            sel = [p for p in pts if lo <= p["spread"] < hi]
            if sel:
                out.append({"spread_bin": [lo, hi], "n_draws": len(sel),
                            "mean_regret_pp": round(float(np.mean([p["regret_pp"] for p in sel])), 2)})
        return out
    base_pts = draw_points(names6, random.Random(20261128))
    uniq = len({(p["loc"], p["seed"], p["subset"]) for p in base_pts})
    uniq_subsets = len({p["subset"] for p in base_pts})
    loo = {}
    for excl in names6:
        rest = [n for n in names6 if n != excl]
        pts = draw_points(rest, random.Random(20261128))
        loo[excl] = bin_summary(pts)
    write_json(OUT_POOL / "regret_independence_report.json", {
        "design": "pseudo-replication audit + leave-one-retriever-out + MTOP out-of-sample regret-spread and safe-boundary check",
        "massive": {"n_draws": len(base_pts), "unique_loc_seed_subset_cells": uniq,
                    "unique_subsets": uniq_subsets,
                    "possible_subsets_size3_4": len(list(itertools.combinations(names6, 3))) + len(list(itertools.combinations(names6, 4))),
                    "bins_full": bin_summary(base_pts), "leave_one_retriever_out": loo},
    })

    # ---- MTOP out-of-sample: regret vs spread + safe boundary ----
    if not CACHE_T.exists():
        LOG.info("MTOP cache not ready; skipping MTOP section")
        return
    ct = np.load(CACHE_T)
    mval, mtest, mcov = {}, {}, {}
    for s in SEEDS:
        for loc in LOCS_T:
            zv = np.load(MTOP_SCORES / f"scores_xlmr_ce_seed{s}_{loc}_validation.npz")
            zt = np.load(MTOP_SCORES / f"scores_xlmr_ce_seed{s}_{loc}_test.npz")
            for name in names4:
                mval[(s, loc, name)] = metrics_per_retriever(zv["scores"], zv["gold"], ct[f"{name}|{loc}|validation"])
                mt = metrics_per_retriever(zt["scores"], zt["gold"], ct[f"{name}|{loc}|test"])
                mtest[(s, loc, name)] = mt
                mcov[(loc, name)] = mt["C"]
    ptsT = []
    rngT = random.Random(20261128)
    for loc in LOCS_T:
        for s in SEEDS:
            for size in (2, 3):
                for _ in range(40):
                    sub = rngT.sample(names4, size)
                    ve = {n: mval[(s, loc, n)]["E"] for n in sub}
                    vf = {n: mval[(s, loc, n)]["F"] for n in sub}
                    we, wf = max(ve, key=ve.get), max(vf, key=vf.get)
                    regret = (mtest[(s, loc, we)]["E"] - mtest[(s, loc, wf)]["E"]) * 100
                    spread = max(mcov[(loc, n)] for n in sub) - min(mcov[(loc, n)] for n in sub)
                    ptsT.append({"loc": loc, "seed": s, "spread": spread, "regret_pp": regret})
    safe = [p for p in ptsT if p["spread"] <= 0.05]
    unsafe = [p for p in ptsT if p["spread"] > 0.2]
    rep = json.load(open(OUT_POOL / "regret_independence_report.json", encoding="utf-8"))
    rep["mtop_out_of_sample"] = {
        "n_draws": len(ptsT),
        "bins": bin_summary(ptsT),
        "safe_boundary_spread_le_0.05": {"n": len(safe), "mean_regret_pp": round(float(np.mean([p["regret_pp"] for p in safe])), 2) if safe else None,
                                          "max_regret_pp": round(float(np.max([p["regret_pp"] for p in safe])), 2) if safe else None},
        "high_spread_gt_0.2": {"n": len(unsafe), "mean_regret_pp": round(float(np.mean([p["regret_pp"] for p in unsafe])), 2) if unsafe else None},
        "coverage_K4": {loc: {n: round(mcov[(loc, n)], 3) for n in names4} for loc in LOCS_T},
    }
    write_json(OUT_POOL / "regret_independence_report.json", rep)
    LOG.info("analyze done")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("cache", "all"):
        stage_cache()
    if stage in ("analyze", "all"):
        stage_analyze()