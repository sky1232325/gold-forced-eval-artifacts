import sys, json
import os
from pathlib import Path
import torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data import Row, LocaleData, build_index_rows, get_intent_names
from src.retrievers import DenseRetriever
from transformers import AutoModelForCausalLM, AutoTokenizer

cfg = yaml.safe_load(open(ROOT/"config"/"protocol_v1.2.yaml", encoding="utf-8"))
names = get_intent_names(cfg)
CANON = ROOT/"outputs_probeB2"/"canonical_split"
ld = LocaleData(locale="sw-KE")
for line in open(CANON/"sw-KE.test.jsonl", encoding="utf-8"):
    ld.test.append(Row(**json.loads(line)))
en = LocaleData(locale="en-US")
for line in open(CANON/"en-US.train.jsonl", encoding="utf-8"):
    en.train.append(Row(**json.loads(line)))
spec = next(s for s in cfg["retrievers"]["G3"]["models"] if s["name"]=="bge-m3")
r = DenseRetriever(dict(spec, index_locale="en-US"), device="cuda")
r.build_index(build_index_rows(en))
res = r.retrieve(ld.test[:8], 4, max_K=8)
tok = AutoTokenizer.from_pretrained(os.environ.get("QWEN_PATH", str(ROOT / "models" / "Qwen2.5-1.5B-Instruct"))); tok.padding_side="left"
model = AutoModelForCausalLM.from_pretrained(os.environ.get("QWEN_PATH", str(ROOT / "models" / "Qwen2.5-1.5B-Instruct")), torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda"); model.eval()
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
for i,row in enumerate(ld.test[:8]):
    cand=res.topk_intents[i][:4]; cn=[names[c] for c in cand]
    msgs=[{"role":"system","content":"You are an intent classifier. Reply with exactly one intent name from the candidates, nothing else."},
          {"role":"user","content":f"Utterance: {row.utt}\nCandidate intents: {', '.join(cn)}\nIntent:"}]
    p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc=tok([p], return_tensors="pt").to("cuda")
    out=model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
    gen=tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print("GOLD", names[row.intent], "| CAND", cn, "| OUT", repr(gen))