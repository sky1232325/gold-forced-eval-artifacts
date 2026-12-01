"""Route A position control: identical to routeA_witqa_sens.py EXCEPT oracle context order.
--order prepend (original: gold + "\n" + nat), append (nat + "\n" + gold), random (per-query
counterbalanced prepend/append, seed 20261130). Default max_length 512 (truncation <1.7%,
isolates position from length). Same 5000 queries / SEED / PROMPT / readers / greedy decoding.
Output: reports/routeA_witqa/routeA_v2_<tag>.json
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
POS_SEED = 20261130
PROMPT = "Read the passage and answer the question with a short entity name.\nPassage: {ctx}\nQuestion: {q}\nAnswer:"
PREFIX = "Read the passage and answer the question with a short entity name.\nPassage: "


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
    ap.add_argument("--model", default=r"D:\models\flan-t5-base")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tag", default="base512-append")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--order", choices=["prepend", "append", "random"], default="append")
    args = ap.parse_args()
    ML = args.max_length
    OUT.mkdir(parents=True, exist_ok=True)
    rows, runs = load()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(rows), size=min(args.n, len(rows)), replace=False))
    pos_rng = np.random.default_rng(POS_SEED)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()

    def ntok(s):
        return len(tok(s, truncation=False)["input_ids"])

    def gen(prompts):
        outs = []
        nb = (len(prompts) + args.bs - 1) // args.bs
        for bi, i in enumerate(range(0, len(prompts), args.bs)):
            b = tok(prompts[i:i + args.bs], return_tensors="pt", padding=True, truncation=True, max_length=ML).to("cuda")
            with torch.inference_mode():
                g = model.generate(**b, max_new_tokens=12, do_sample=False)
            outs += tok.batch_decode(g, skip_special_tokens=True)
            if bi % 25 == 0:
                print(f"  batch {bi}/{nb}", flush=True)
        return outs

    per, detail, dedup_count, diag = {}, {}, {}, {}
    n_append_total = 0
    for name in RUNS:
        E = np.zeros(len(idx), np.float32); F = np.zeros(len(idx), np.float32)
        Ca = np.zeros(len(idx), np.float32); Cs = np.zeros(len(idx), np.float32); Cse = np.zeros(len(idx), np.float32)
        nat_prompts, forc_prompts, al_list = [], [], []
        nat_len = np.zeros(len(idx), np.int32); forc_len = np.zeros(len(idx), np.int32)
        gold_ret = np.zeros(len(idx), np.float32)
        ndedup = 0; napp = 0
        for j, i in enumerate(idx):
            r = rows[i]; nat = runs[name][i]; gold = r["extracted_text"]
            al = aliases(r); al_list.append(al)
            nnat, ngold = norm(nat), norm(gold)
            Ca[j] = float(any(a and a in nnat for a in al))
            Cs[j] = float(bool(ngold) and ngold in nnat)
            Cse[j] = float(nnat == ngold)
            nprompt = PROMPT.format(ctx=nat, q=r["output_question"])
            nat_prompts.append(nprompt)
            if nnat == ngold:
                forc = gold; ndedup += 1; place = "dedup"
            else:
                if args.order == "prepend":
                    place = "prepend"
                elif args.order == "append":
                    place = "append"
                else:
                    place = "append" if pos_rng.random() < 0.5 else "prepend"
                forc = (gold + "\n" + nat) if place == "prepend" else (nat + "\n" + gold)
                if place == "append":
                    napp += 1
            fprompt = PROMPT.format(ctx=forc, q=r["output_question"])
            forc_prompts.append(fprompt)
            nat_len[j] = ntok(nprompt); forc_len[j] = ntok(fprompt)
            # gold retention under actual placement: leading span (prepend) or whole prompt (append)
            if place == "append":
                gold_ret[j] = float(ntok(fprompt) <= ML)
            else:
                gold_ret[j] = float(ntok(PREFIX + gold) <= ML)
        n_append_total += napp
        eg = gen(nat_prompts); fg = gen(forc_prompts)
        for j in range(len(idx)):
            E[j] = em(eg[j], al_list[j]); F[j] = em(fg[j], al_list[j])
        per[name] = {"E": float(E.mean()), "F": float(F.mean()),
                     "C_ans": float(Ca.mean()), "C_supp": float(Cs.mean()), "C_supp_exact": float(Cse.mean())}
        detail[name] = {"E": E, "F": F, "C_ans": Ca, "C_supp": Cs}
        dedup_count[name] = ndedup
        diag[name] = {
            "natural_len_mean": float(nat_len.mean()), "oracle_len_mean": float(forc_len.mean()),
            "natural_trunc_rate": float((nat_len > ML).mean()), "oracle_trunc_rate": float((forc_len > ML).mean()),
            "gold_support_retention": float(gold_ret.mean()), "n_append": napp,
        }
        print(name, {k: round(v, 4) for k, v in per[name].items()}, "dedup", ndedup, "append", napp,
              "trunc_orc", round(diag[name]["oracle_trunc_rate"], 3), "gold_ret", round(diag[name]["gold_support_retention"], 3), flush=True)

    bs = np.random.default_rng(SEED)
    draws = [bs.integers(0, len(idx), len(idx)) for _ in range(2000)]
    ci = {}
    for name in RUNS:
        E = detail[name]["E"]; F = detail[name]["F"]
        eb = [E[s].mean() for s in draws]; fb = [F[s].mean() for s in draws]
        ci[name] = {"E95": [float(np.percentile(eb, 2.5)), float(np.percentile(eb, 97.5))],
                    "F95": [float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))]}

    pairs = []
    for a, b in itertools.combinations(RUNS, 2):
        Ea, Eb = detail[a]["E"], detail[b]["E"]
        Fa, Fb = detail[a]["F"], detail[b]["F"]
        dE = float((Ea - Eb).mean()); dF = float((Fa - Fb).mean())
        ew = a if dE > 0 else b; fw = a if dF > 0 else b
        Eew = Ea if ew == a else Eb; Efw = Ea if fw == a else Eb
        reg = float((Eew - Efw).mean())
        dEb = [(Ea - Eb)[s].mean() for s in draws]
        dFb = [(Fa - Fb)[s].mean() for s in draws]
        regb = [(Eew - Efw)[s].mean() for s in draws]
        pairs.append({
            "pair": [a, b],
            "dE_pp": round(dE * 100, 2), "dF_pp": round(dF * 100, 2),
            "E_winner": ew, "F_winner": fw, "inverted": ew != fw,
            "regret_pp": round(reg * 100, 2),
            "regret_ci95_pp": [round(float(np.percentile(regb, 2.5)) * 100, 2), round(float(np.percentile(regb, 97.5)) * 100, 2)],
            "costly_inversion": (ew != fw) and (float(np.percentile(regb, 2.5)) * 100 > 1.0),
        })
    ninv = sum(p["inverted"] for p in pairs)
    ncostly = sum(p["costly_inversion"] for p in pairs)
    report = {
        "protocol": "oracle+retrieved-context position control",
        "order": args.order, "max_length": ML,
        "context_order": {"prepend": "[gold, nat]", "append": "[nat, gold]", "random": "per-query counterbalanced (seed 20261130)"}[args.order],
        "reader_prompt": PROMPT, "model": args.model, "n": len(idx), "seed": SEED,
        "dedup_count": dedup_count, "length_diagnostics": diag,
        "per_retriever": per, "ci95": ci, "pairwise": pairs,
        "inverted_pairs": ninv, "costly_inversions": ncostly, "total_pairs": len(pairs),
        "E_ranking": sorted(RUNS, key=lambda k: -per[k]["E"]),
        "F_ranking": sorted(RUNS, key=lambda k: -per[k]["F"]),
    }
    json.dump(report, open(OUT / f"routeA_v2_{args.tag}.json", "w"), indent=2)
    np.savez_compressed(OUT / f"per_query_v2_{args.tag}.npz", idx=idx,
                        **{f"{k}_{m}": detail[k][m] for k in RUNS for m in ("E", "F", "C_ans", "C_supp")})
    print("order", args.order, "max_length", ML)
    print("E_ranking", report["E_ranking"])
    print("F_ranking", report["F_ranking"])
    print("inverted", ninv, "/", len(pairs), "costly", ncostly)


if __name__ == "__main__":
    main()