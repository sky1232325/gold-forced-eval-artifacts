"""Collect content-addressed provenance for all mirrored checkpoints used in the paper.
Hashes weight files (*.safetensors/*.bin) + config.json + index json. Stdlib only.
Output: E:/RouteB_experiment_summary/weights_provenance.json
"""
import hashlib, json, os
from pathlib import Path

MODELS = [
    ("Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", r"E:\models\Qwen2.5-1.5B-Instruct", "generative classifier (weak baseline)"),
    ("Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", r"E:\models\Qwen2.5-3B-Instruct", "generative classifier (mid-capability)"),
    ("flan-t5-base", "google/flan-t5-base (AI-ModelScope mirror)", r"D:\models\flan-t5-base", "WiTQA reader (base)"),
    ("flan-t5-small", "google/flan-t5-small (AI-ModelScope mirror)", r"D:\models\flan-t5-small", "WiTQA reader (small)"),
    ("bge-base-en-v1.5", "BAAI/bge-base-en-v1.5", r"D:\models\models\BAAI--bge-base-en-v1.5", "retriever G1 (English mono)"),
    ("e5-base-v2", "intfloat/e5-base-v2", r"D:\models\models\intfloat--e5-base-v2", "retriever G1 (English mono)"),
    ("multilingual-e5-base", "intfloat/multilingual-e5-base", r"D:\models\models\intfloat--multilingual-e5-base", "retriever G3 (multilingual)"),
    ("bge-m3", "BAAI/bge-m3", r"D:\models\models\BAAI--bge-m3", "retriever G3 (multilingual)"),
    ("xlm-roberta-base", "AI-ModelScope/xlm-roberta-base", r"D:\models\models\AI-ModelScope--xlm-roberta-base", "discriminative classifier encoder"),
    ("bert-base-multilingual-cased", "AI-ModelScope/bert-base-multilingual-cased", r"D:\models\models\AI-ModelScope--bert-base-multilingual-cased", "discriminative classifier encoder (mBERT)"),
    ("LaBSE", "sentence-transformers/LaBSE", r"D:\models_pool\models\sentence-transformers--LaBSE", "M6 external reference encoder"),
]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

out = []
for name, repo, path, role in MODELS:
    d = Path(path)
    entry = {"name": name, "source_repo": repo, "local_path": path, "role": role, "files": {}}
    if not d.exists():
        entry["error"] = "path not found"
        out.append(entry); print("MISSING", name); continue
    targets = []
    for pat in ("*.safetensors", "*.bin", "config.json", "model.safetensors.index.json", "generation_config.json"):
        targets += list(d.glob(pat))
    for f in sorted(set(targets)):
        if f.is_file():
            entry["files"][f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
            print("hashed", name, f.name, f.stat().st_size)
    out.append(entry)

json.dump(out, open(r"E:\RouteB_experiment_summary\weights_provenance.json", "w"), indent=2)
print("DONE", len(out), "models")