"""R1 probe: candidate-DEPENDENT (listwise) LLM reader on the MASSIVE anchor (4 locales, k=4, seed 42, 150-query subsample).
Qwen2.5-3B-Instruct reads the query + the full candidate list and picks one intent (listwise, set-dependent).
Compares F (gold-forced) vs E (natural) winners for e5-base-v2 vs bge-m3: does the inversion survive candidate-dependent scoring?"""
import json, os, sys, random
import numpy as np
BASE = r"D:\codex\ConvDecision-local\phase2_experiment"
sys.path.insert(0, BASE)
import src.data as d
import yaml
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
V12 = os.path.join(BASE, "outputs_v12")
CANON = os.path.join(BASE, "outputs_probeB2", "canonical_split")
LOCS = ["am-ET", "my-MM", "jv-ID", "sw-KE"]; K = 4; N = 150
RETRS = ["e5-base-v2", "bge-m3"]
MODEL = r"E:\models\Qwen2.5-3B-Instruct"

def main():
    cfg = yaml.safe_load(open(os.path.join(BASE, "config", "protocol_v1.2.yaml"), encoding="utf-8"))
    names = d.get_intent_names(cfg)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    tk = np.load(os.path.join(V12, "topk_cache_massive.npz"), allow_pickle=True)
    rng = random.Random(20261201)
    res = {r: {"F": [], "E": []} for r in RETRS}
    for loc in LOCS:
        utt = {}
        for line in open(os.path.join(CANON, f"{loc}.test.jsonl"), encoding="utf-8"):
            r = json.loads(line); utt[str(r["source_id"])] = r["utt"]
        z = np.load(os.path.join(V12, f"scores_xlmr_ce_seed42_{loc}_test.npz"), allow_pickle=True)
        gold, sids = z["gold"], z["source_ids"]
        idx = rng.sample(range(len(gold)), N)
        for rt in RETRS:
            cand = tk[f"{rt}|{loc}|test"]
            for i in idx:
                g = int(gold[i]); c = list(cand[i][:K])
                ng = [x for x in c if x != g][:K-1]
                sets = {"natural": c, "forced": ng + [g]}
                for proto, cs in sets.items():
                    if proto == "natural" and g not in cs: continue
                    opts = [names[x] for x in cs]
                    prompt = (f"Classify the user query into exactly one of the candidate intents.\nQuery: {utt[str(sids[i])]}\n"
                              f"Candidate intents: {', '.join(opts)}\nAnswer with exactly one candidate intent name.")
                    msg = [{"role": "user", "content": prompt}]
                    enc = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
                    with torch.no_grad():
                        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
                    txt = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
                    pick = next((o for o in opts if o.lower() in txt), None)
                    correct = int(pick == names[g])
                    res[rt]["F" if proto == "forced" else "E"].append(correct)
        print("done", loc, flush=True)
    M = {r: {"F": float(np.mean(v["F"])), "E": float(np.mean(v["E"])), "nF": len(v["F"]), "nE": len(v["E"])} for r, v in res.items()}
    fw = max(M, key=lambda r: M[r]["F"]); ew = max(M, key=lambda r: M[r]["E"])
    out = {"model": "Qwen2.5-3B-Instruct (listwise reader)", "n_per_cell": N, "per_retriever": M,
           "F_winner": fw, "E_winner": ew, "inversion": fw != ew,
           "regret_pp": round((M[ew]["E"] - M[fw]["E"]) * 100, 2)}
    dst = r"E:\RouteB_experiment_summary\reports\r1_reader_probe.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2)); print("WROTE", dst)

if __name__ == "__main__":
    main()