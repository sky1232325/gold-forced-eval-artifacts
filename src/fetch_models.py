"""Fetch retriever/classifier weights from ModelScope (HF egress quota blocked hf-mirror).

Downloads to $MODEL_ROOT (default <repo>/models) and writes outputs/model_paths.json mapping HF repo -> local snapshot
path. The intended HF revisions remain recorded in protocol.yaml for audit; the actual
weights source (ModelScope) is logged here as an environment adaptation. Model weights for
these public models are identical across hubs; coverage behavior is the gate target.
"""
import json
import os
from pathlib import Path

from modelscope import snapshot_download

OUT = Path(__file__).resolve().parent.parent / "outputs"
CACHE = Path(os.environ.get("MODEL_ROOT", str(Path(__file__).resolve().parents[1] / "models")))

# HF repo -> candidate ModelScope ids (first that resolves wins)
MODELS = {
    "BAAI/bge-base-en-v1.5": ["BAAI/bge-base-en-v1.5"],
    "intfloat/e5-base-v2": ["intfloat/e5-base-v2", "AI-ModelScope/e5-base-v2"],
    "intfloat/multilingual-e5-base": ["intfloat/multilingual-e5-base", "AI-ModelScope/multilingual-e5-base"],
    "BAAI/bge-m3": ["BAAI/bge-m3"],
    # classifiers (used only if Phase 2A gate passes)
    "FacebookAI/xlm-roberta-base": ["AI-ModelScope/xlm-roberta-base", "FacebookAI/xlm-roberta-base"],
    "google-bert/bert-base-multilingual-cased": ["AI-ModelScope/bert-base-multilingual-cased", "google-bert/bert-base-multilingual-cased"],
}


def fetch_one(candidates):
    last = None
    for mid in candidates:
        try:
            p = snapshot_download(mid, cache_dir=CACHE)
            return {"modelscope_id": mid, "local_path": p}
        except Exception as e:  # noqa: BLE001
            last = f"{mid}: {type(e).__name__}: {e}"
    raise RuntimeError(f"all candidates failed: {last}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for repo, candidates in MODELS.items():
        print(f"fetching {repo} ...", flush=True)
        info = fetch_one(candidates)
        mapping[repo] = info
        print(f"  -> {info['local_path']}", flush=True)
    (OUT / "model_paths.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", OUT / "model_paths.json")


if __name__ == "__main__":
    main()