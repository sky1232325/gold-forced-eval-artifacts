"""M7 generative sweep: identical protocol to llm_classifier.py (Qwen2.5-1.5B baseline),
only the classifier model changes. Same 4 retrievers x en-index x MASSIVE low-resource
test (sw/am/my/jv), K=4, same prompt / truncation / greedy decoding / name matching.
Usage: python llm_classifier_sweep.py --model E:\models\Qwen2.5-3B-Instruct --tag qwen25-3b --batch 16
Output: E:/llm_outputs/llm_report_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import LOG, write_json
from src.data import Row, LocaleData, prepare_data, build_index_rows, get_intent_names
from src.retrievers import DenseRetriever

OUT = ROOT / "outputs" / "llm_outputs"
CANON = ROOT / "outputs_probeB2" / "canonical_split"
K = 4


def load_canonical(cfg):
    locales = [cfg["dataset"]["train_locale"]] + list(cfg["dataset"]["target_locales"])
    if not CANON.exists():
        data, _ = prepare_data(cfg, ROOT / "outputs_probeB2")
        return data
    data = {}
    for loc in locales:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            for line in open(CANON / f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld, split).append(Row(**json.loads(line)))
        data[loc] = ld
    return data


def build_prompt(tok, utt, cand_names):
    msgs = [{"role": "system", "content": "You are an intent classifier. Reply with exactly one intent name from the candidates, nothing else."},
            {"role": "user", "content": f"Utterance: {utt}\nCandidate intents: {', '.join(cand_names)}\nIntent:"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gen_batch(model, tok, prompts, device):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=12, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(gen, skip_special_tokens=True)


def match_intent(text, cand_names, name2idx):
    t = text.strip().lower()
    best, best_len = -1, 0
    for nm in cand_names:
        nl = nm.lower()
        if nl in t and len(nl) > best_len:
            best, best_len = name2idx[nm], len(nl)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gold-position", choices=["last", "first", "random"], default="last",
                    help="position of the gold candidate in the forced prompt (last=original protocol)")
    args = ap.parse_args()
    pos_rng = np.random.default_rng(20261130)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    locales = cfg["dataset"]["target_locales"]
    train_loc = cfg["dataset"]["train_locale"]
    data = load_canonical(cfg)
    intent_names = get_intent_names(cfg)
    name2idx = {n: i for i, n in enumerate(intent_names)}
    specs = cfg["retrievers"]["G1"]["models"] + cfg["retrievers"]["G3"]["models"]

    tables = {}
    for spec in specs:
        r = DenseRetriever(dict(spec, index_locale=train_loc), device="cuda")
        r.build_index(build_index_rows(data[train_loc]))
        for loc in locales:
            res = r.retrieve(data[loc].test, K, max_K=8)
            tables[(spec["name"], loc)] = res.topk_intents
        LOG.info("sweep indexed %s", spec["name"])
        del r
        torch.cuda.empty_cache()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to("cuda")
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    LOG.info("sweep model loaded: %s", args.model)

    macro, per_locale = {}, {}
    for spec in specs:
        nm = spec["name"]
        nat_correct, forced_correct, covered = [], [], []
        for loc in locales:
            test = data[loc].test
            topk = tables[(nm, loc)]
            nat_prompts, forced_prompts, meta = [], [], []
            for i, row in enumerate(test):
                g = row.intent
                cand = topk[i][:K]
                cov = g in cand
                nat_names = [intent_names[c] for c in cand]
                non_gold = [c for c in cand if c != g][:K - 1]
                if args.gold_position == "last":
                    forced_cand = non_gold + [g]
                elif args.gold_position == "first":
                    forced_cand = [g] + non_gold
                else:
                    forced_cand = non_gold + [g]
                    pos_rng.shuffle(forced_cand)
                forced_names = [intent_names[c] for c in forced_cand]
                nat_prompts.append(build_prompt(tok, row.utt, nat_names))
                forced_prompts.append(build_prompt(tok, row.utt, forced_names))
                meta.append((g, cov, nat_names, forced_names))
            nat_pred, forced_pred = [], []
            for j in range(0, len(nat_prompts), args.batch):
                nat_pred += gen_batch(model, tok, nat_prompts[j:j + args.batch], "cuda")
                forced_pred += gen_batch(model, tok, forced_prompts[j:j + args.batch], "cuda")
            lc, lf, le = [], [], []
            for i, (g, cov, nn, fn) in enumerate(meta):
                np_ = match_intent(nat_pred[i], nn, name2idx)
                fp_ = match_intent(forced_pred[i], fn, name2idx)
                covered.append(cov)
                nat_correct.append(cov and np_ == g)
                forced_correct.append(fp_ == g)
                lc.append(cov); lf.append(fp_ == g); le.append(cov and np_ == g)
            per_locale.setdefault(nm, {})[loc] = {"C": float(np.mean(lc)), "F": float(np.mean(lf)),
                                                  "E2E": float(np.mean(le)), "n": len(test)}
            LOG.info("sweep scored %s %s (n=%d)", nm, loc, len(test))
        macro[nm] = {"C": float(np.mean(covered)), "F": float(np.mean(forced_correct)),
                     "E2E": float(np.mean(nat_correct))}
        write_json(OUT / f"llm_report_{args.tag}.partial.json",
                   {"macro_so_far": macro, "per_locale_so_far": per_locale})

    wf = max(macro, key=lambda n: macro[n]["F"])
    we = max(macro, key=lambda n: macro[n]["E2E"])
    report = {"classifier": args.tag, "model_path": args.model, "K": K,
              "gold_position": args.gold_position,
              "macro": macro, "per_locale": per_locale, "F_winner": wf, "E2E_winner": we,
              "divergence": wf != we,
              "advantage_pp": (macro[we]["E2E"] - macro[wf]["E2E"]) * 100.0,
              "generalizes_to_LLM": wf != we and macro[we]["E2E"] > macro[wf]["E2E"]}
    write_json(OUT / f"llm_report_{args.tag}.json", report)
    LOG.info("SWEEP DONE Fwin=%s Ewin=%s div=%s adv=%.2fpp", wf, we, wf != we, report["advantage_pp"])


if __name__ == "__main__":
    main()