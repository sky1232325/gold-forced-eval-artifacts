"""R1 FULL: candidate-dependent listwise reader (Qwen2.5-3B-Instruct) on the FULL MASSIVE test set
(2974 queries/locale x 4 low-resource locales), e5-base-v2 vs bge-m3, k=4. Batched greedy generation.
Saves per-query correctness; reports F / E2E (=C*A) macro + paired query-bootstrap 95% CI on the regret.
The reader is zero-shot/deterministic, so classifier training seeds do not apply; the interval is over queries."""
import json, os, sys
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
import src.data as d
import yaml, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
V12 = os.path.join(BASE, "outputs_v12")
CANON = os.path.join(BASE, "outputs_probeB2", "canonical_split")
LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]; K = 4
RETRS = ["e5-base-v2", "bge-m3"]
MODEL = r"E:\models\Qwen2.5-3B-Instruct"
BATCH = 24

def build_prompt(utt, opts):
    return (f"Classify the user query into exactly one of the candidate intents.\nQuery: {utt}\n"
            f"Candidate intents: {', '.join(opts)}\nAnswer with exactly one candidate intent name.")

def run_batch(model, tok, prompts, names_g, opts_list):
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=320).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    dec = tok.batch_decode(gen, skip_special_tokens=True)
    correct = []
    for txt, opts, g in zip(dec, opts_list, names_g):
        t = txt.strip().lower()
        pick = next((o for o in opts if o.lower() in t), None)
        correct.append(int(pick == g))
    return correct

def main():
    cfg = yaml.safe_load(open(os.path.join(BASE, "config", "protocol_v1.2.yaml"), encoding="utf-8"))
    names = d.get_intent_names(cfg)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda").eval()
    tk = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)
    # per locale: store forced correctness (all queries) and natural correctness+covered (all queries)
    store = {loc: {rt: {"F": None, "nat": None, "cov": None, "gold": None} for rt in RETRS} for loc in LOCS}
    for loc in LOCS:
        utt = {}
        for line in open(os.path.join(CANON, f"{loc}.test.jsonl"), encoding="utf-8"):
            r = json.loads(line); utt[str(r["source_id"])] = r["utt"]
        z = np.load(os.path.join(V12, f"scores_xlmr_ce_seed42_{loc}_test.npz"), allow_pickle=True)
        gold, sids = z["gold"], z["source_ids"]
        n = len(gold)
        for rt in RETRS:
            cand = tk[f"{rt}|{loc}|test"]
            Fc = np.zeros(n, dtype=int); natc = np.zeros(n, dtype=int); cov = np.zeros(n, dtype=int)
            # forced prompts (all rows)
            fp, fo, fg, fidx = [], [], [], []
            np_, no, ng, nidx = [], [], [], []
            for i in range(n):
                g = int(gold[i]); c = list(cand[i][:K]); ngold = [x for x in c if x != g][:K-1]
                fset = ngold + [g]
                fp.append(build_prompt(utt[str(sids[i])], [names[x] for x in fset])); fo.append([names[x] for x in fset]); fg.append(names[g]); fidx.append(i)
                cov[i] = int(g in c)
                if g in c:
                    np_.append(build_prompt(utt[str(sids[i])], [names[x] for x in c])); no.append([names[x] for x in c]); ng.append(names[g]); nidx.append(i)
            for s in range(0, len(fp), BATCH):
                cc = run_batch(model, tok, fp[s:s+BATCH], fg[s:s+BATCH], fo[s:s+BATCH])
                for j, v in zip(fidx[s:s+BATCH], cc): Fc[j] = v
            for s in range(0, len(np_), BATCH):
                cc = run_batch(model, tok, np_[s:s+BATCH], ng[s:s+BATCH], no[s:s+BATCH])
                for j, v in zip(nidx[s:s+BATCH], cc): natc[j] = v
            store[loc][rt] = {"F": Fc.tolist(), "nat": natc.tolist(), "cov": cov.tolist(), "gold": gold.tolist()}
            print(f"done {loc} {rt} F={Fc.mean():.4f} cov={cov.mean():.4f}", flush=True)
    # macro F / E2E + paired query bootstrap CI on regret (E2E_bge - E2E_e5)
    rng = np.random.default_rng(20261201)
    Fm = {rt: float(np.mean([np.mean(store[l][rt]["F"]) for l in LOCS])) for rt in RETRS}
    E2Em = {rt: float(np.mean([np.mean(np.array(store[l][rt]["nat"]) * np.array(store[l][rt]["cov"])) for l in LOCS])) for rt in RETRS}
    boots = []
    for _ in range(4000):
        per = []
        for l in LOCS:
            nn = len(store[l]["bge-m3"]["F"]); idx = rng.integers(0, nn, nn)
            e_b = np.mean(np.array(store[l]["bge-m3"]["nat"])[idx] * np.array(store[l]["bge-m3"]["cov"])[idx])
            e_e = np.mean(np.array(store[l]["e5-base-v2"]["nat"])[idx] * np.array(store[l]["e5-base-v2"]["cov"])[idx])
            per.append((e_b - e_e) * 100)
        boots.append(float(np.mean(per)))
    fw = max(Fm, key=Fm.get); ew = max(E2Em, key=E2Em.get)
    out = {"model": "Qwen2.5-3B-Instruct listwise reader", "n_per_locale": 2974, "locales": LOCS,
           "F_macro": {k: round(v, 4) for k, v in Fm.items()}, "E2E_macro": {k: round(v, 4) for k, v in E2Em.items()},
           "F_winner": fw, "E2E_winner": ew, "inversion": fw != ew,
           "regret_pp": round((E2Em[ew] - E2Em[fw]) * 100, 2),
           "regret_ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
           "note": "full test set; zero-shot deterministic reader; paired query-bootstrap over queries within locale, macro over 4 locales"}
    dst = r"E:\RouteB_experiment_summary\reports\r1_full.json"
    json.dump({"summary": out, "per_query": store}, open(dst, "w", encoding="utf-8"))
    print(json.dumps(out, indent=2)); print("WROTE", dst)

if __name__ == "__main__":
    main()