"""Route A: WiTQA (Maekawa et al. 2024, NAACL) natural vs gold-forced retriever ranking.
Public top-1 run files (bm25/contriever/bge-large/gtr-large/gtr-xl) + gold supporting passage.
Fixed reader = Flan-T5-small (local). E = EM(reader(top-1 natural)); F = EM(reader(gold + top-1 distractor)).
Coverage C = gold answer present in top-1 natural. Tests whether gold-forced ranking inverts E ranking.
"""
import os, csv, json, re, argparse, itertools
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DATA = Path(r"D:\witqa_data")
OUT = Path(r"D:\codex\ConvDecision-local\phase2_experiment\reports\routeA_witqa")
RUNS = {"BM25": "witqa_bm25", "Contriever": "witqa_contriever", "BGE-large": "witqa_bge-large",
        "GTR-large": "witqa200_gtr-large", "GTR-xl": "witqa200_gtr-xl"}
SEED = 20261128


def norm(s):
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load():
    rows = list(csv.DictReader(open(DATA / "data/witqa.tsv", encoding="utf-8"), delimiter="\t"))
    runs = {k: [json.loads(l) for l in open(DATA / "retrieved_passages" / f"{v}.jsonl", encoding="utf-8")] for k, v in RUNS.items()}
    for k in runs:
        assert len(runs[k]) == len(rows)
    return rows, runs


def aliases(r):
    al = [r["object_surfaceform"]]
    try:
        al += json.loads(r["expanded_object_label"])
    except Exception:
        pass
    return [norm(a) for a in al if a]


def em(gen, al):
    g = norm(gen)
    if not g:
        return 0
    return int(any(g == a or a in g for a in al))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--model", default=r"D:\models\flan-t5-small")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, runs = load()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(rows), size=min(args.n, len(rows)), replace=False))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()

    def gen(prompts):
        outs = []
        nb = (len(prompts) + args.bs - 1) // args.bs
        for bi, i in enumerate(range(0, len(prompts), args.bs)):
            b = tok(prompts[i:i + args.bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            with torch.inference_mode():
                g = model.generate(**b, max_new_tokens=12, do_sample=False)
            outs += tok.batch_decode(g, skip_special_tokens=True)
            if bi % 25 == 0:
                print(f"  batch {bi}/{nb}", flush=True)
        return outs

    def prompt(ctx, q):
        return f"Read the passage and answer the question with a short entity name.\nPassage: {ctx}\nQuestion: {q}\nAnswer:"

    per = {}
    detail = {}
    for name in RUNS:
        E = np.zeros(len(idx), np.float32); F = np.zeros(len(idx), np.float32); C = np.zeros(len(idx), np.float32)
        nat_prompts, forc_prompts, al_list = [], [], []
        for j, i in enumerate(idx):
            r = rows[i]; nat = runs[name][i]; gold = r["extracted_text"]
            al = aliases(r); al_list.append(al)
            C[j] = float(norm(r["object_surfaceform"]) in norm(nat))
            nat_prompts.append(prompt(nat, r["output_question"]))
            forc = gold if norm(nat) == norm(gold) else gold + "\n" + nat
            forc_prompts.append(prompt(forc, r["output_question"]))
        eg = gen(nat_prompts); fg = gen(forc_prompts)
        for j in range(len(idx)):
            E[j] = em(eg[j], al_list[j]); F[j] = em(fg[j], al_list[j])
        per[name] = {"E": float(E.mean()), "F": float(F.mean()), "C": float(C.mean())}
        detail[name] = {"E": E.tolist(), "F": F.tolist(), "C": C.tolist()}
        print(name, {k: round(v, 4) for k, v in per[name].items()}, flush=True)

    # bootstrap CI per retriever (E,F)
    bs = np.random.default_rng(SEED)
    ci = {}
    for name in RUNS:
        E = np.array(detail[name]["E"]); F = np.array(detail[name]["F"])
        eb = []; fb = []
        for _ in range(2000):
            s = bs.integers(0, len(idx), len(idx))
            eb.append(E[s].mean()); fb.append(F[s].mean())
        ci[name] = {"E95": [float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5))],
                    "F95": [float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))]}
    # pairwise inversion
    pairs = []
    for a, b in itertools.combinations(RUNS, 2):
        dE = per[a]["E"] - per[b]["E"]; dF = per[a]["F"] - per[b]["F"]
        ew = a if dE > 0 else b; fw = a if dF > 0 else b
        pairs.append({"pair": [a, b], "dE_pp": round(dE * 100, 2), "dF_pp": round(dF * 100, 2),
                      "E_winner": ew, "F_winner": fw, "inverted": ew != fw,
                      "regret_pp": round(abs(dE) * 100, 2)})
    ninv = sum(p["inverted"] for p in pairs)
    report = {"design": "WiTQA top-1 public runs; reader Flan-T5-small (local); E=EM(natural top-1), F=EM(gold+top-1 distractor); C=gold-in-top1",
              "model": args.model, "n": len(idx), "seed": SEED, "per_retriever": per, "ci95": ci,
              "pairwise": pairs, "inverted_pairs": ninv, "total_pairs": len(pairs),
              "E_ranking": sorted(RUNS, key=lambda k: -per[k]["E"]),
              "F_ranking": sorted(RUNS, key=lambda k: -per[k]["F"])}
    json.dump(report, open(OUT / "routeA_report.json", "w"), indent=2)
    np.savez_compressed(OUT / "per_query.npz", idx=idx, **{f"{k}_{m}": np.array(detail[k][m]) for k in RUNS for m in ("E", "F", "C")})
    print("E_ranking", report["E_ranking"])
    print("F_ranking", report["F_ranking"])
    print("inverted", ninv, "/", len(pairs))


if __name__ == "__main__":
    main()