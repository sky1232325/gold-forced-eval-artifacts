"""Candidate generators G1-G4 with locked revisions and prefix conventions.

Prereg v1.0 §4: generators read only query, train index, intent labels; never val/test gold.
Retrieved examples are mapped to unique intents, sorted by score, top-K unique intents taken
(multiple examples of one label do not occupy multiple candidate slots). Coverage@K is whether
the gold intent is among the top-K unique intents.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import LOG
from .data import Row


@dataclass
class CandidateResult:
    retriever: str          # model name
    group: str              # G1/G2/G3/G4
    query_locale: str
    index_locale: str
    K: int
    coverage: float
    topk_intents: list[list[int]]   # per query, ordered unique intents (len K)
    gold: list[int]
    source_ids: list[str]


def _encode_st(model, texts: list[str], prefix: str, batch_size: int = 64) -> np.ndarray:
    prefixed = [prefix + t for t in texts] if prefix else texts
    emb = model.encode(prefixed, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    return emb.astype(np.float32)


class DenseRetriever:
    """Sentence-transformers or BGE-M3 dense encoder over a train-example index."""

    def __init__(self, spec: dict, device: str = "cuda"):
        self.spec = spec
        self.name = spec["name"]
        self.kind = spec["kind"]
        self.qprefix = spec.get("query_prefix", "")
        self.pprefix = spec.get("passage_prefix", "")
        self.device = device
        self._model = None
        self._index_emb = None
        self._index_intents = None
        self._index_sids = None

    def _load(self):
        if self._model is not None:
            return
        from .common import resolve_model
        repo, rev = resolve_model(self.spec["repo"], self.spec.get("revision"))
        if self.kind == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(repo, revision=rev, device=self.device)
        elif self.kind == "flag_bge_m3":
            from FlagEmbedding import BGEM3FlagModel
            self._model = BGEM3FlagModel(repo, use_fp16=(self.device != "cpu"), device=self.device)
        elif self.kind == "hf_dense":
            # Fallback: load BGE-M3 (or any encoder) via transformers; CLS pooling + L2 norm
            # matches BGE-M3 dense output. Used if FlagEmbedding is unavailable (e.g. py3.13).
            # Dynamic padding (pad to batch max) avoids fixed-length waste on short utterances.
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(repo, revision=rev)
            # eager attention: sdpa/flash fused kernels hang (100% compute, ~0% mem)
            # on this laptop GPU/driver for the BGE-M3 (XLM-R large) backbone.
            self._model = AutoModel.from_pretrained(repo, revision=rev, attn_implementation="eager").to(self.device)
            self._model.eval()
        else:
            raise ValueError(self.kind)
        LOG.info("loaded retriever %s (%s) from %s", self.name, self.kind, repo)

    def _hf_encode(self, texts: list[str], batch_size: int = 128, max_length: int = 512) -> np.ndarray:
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = self._tok(texts[i:i + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt").to(self.device)
                hid = self._model(**enc).last_hidden_state[:, 0]   # CLS
                hid = torch.nn.functional.normalize(hid.float(), p=2, dim=1)
                out.append(hid.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32) if out else np.zeros((0, 1024), np.float32)

    def build_index(self, rows: list[Row]):
        self._load()
        texts = [r.utt for r in rows]
        if self.kind == "sentence_transformers":
            emb = _encode_st(self._model, texts, self.pprefix)
        elif self.kind == "hf_dense":
            emb = self._hf_encode([self.pprefix + t for t in texts] if self.pprefix else texts)
        else:
            out = self._model.encode(texts, batch_size=64, max_length=512,
                                     return_dense=True, return_sparse=False, return_colbert_vecs=False)
            emb = np.asarray(out["dense_vecs"], dtype=np.float32)
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        self._index_emb = emb
        self._index_intents = np.array([r.intent for r in rows], dtype=np.int64)
        self._index_sids = [r.source_id for r in rows]
        self._release_model()

    def _release_model(self):
        # Free GPU weights after encoding; cache keeps only index embeddings.
        # Prevents VRAM exhaustion when many retrievers are cached across cells.
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _query_emb(self, texts: list[str]) -> np.ndarray:
        self._load()
        if self.kind == "sentence_transformers":
            return _encode_st(self._model, texts, self.qprefix)
        if self.kind == "hf_dense":
            return self._hf_encode([self.qprefix + t for t in texts] if self.qprefix else texts)
        out = self._model.encode(texts, batch_size=64, max_length=512,
                                 return_dense=True, return_sparse=False, return_colbert_vecs=False)
        emb = np.asarray(out["dense_vecs"], dtype=np.float32)
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    def retrieve(self, queries: list[Row], K: int, max_K: int = 32) -> CandidateResult:
        """Return top-max_K unique intents per query; coverage computed at requested K."""
        qemb = self._query_emb([q.utt for q in queries])
        self._release_model()
        scores = qemb @ self._index_emb.T          # (nq, nindex)
        topk_intents: list[list[int]] = []
        for i in range(len(queries)):
            topk_intents.append(unique_intent_ranking(scores[i], self._index_intents, max_K))
        gold = [q.intent for q in queries]
        cov = _coverage(topk_intents, gold, K)
        return CandidateResult(self.name, self.spec.get("group", ""), queries[0].locale if queries else "",
                               self.spec.get("index_locale", ""), K, cov,
                               [t[:K] for t in topk_intents], gold, [q.source_id for q in queries])


class IntentNameRetriever:
    """G4 mechanism lower bound: encode intent names (id underscores -> spaces) as candidates."""

    def __init__(self, intent_names: list[str], spec: dict, device: str = "cuda"):
        from sentence_transformers import SentenceTransformer
        from .common import resolve_model
        self.name = "intent-name"
        self.device = device
        base = spec.get("base_model", "BAAI/bge-base-en-v1.5")
        rev = spec.get("base_revision")
        base, rev = resolve_model(base, rev)
        self._model = SentenceTransformer(base, revision=rev, device=device)
        self._names = [n.replace("_", " ") for n in intent_names]
        self._emb = _encode_st(self._model, self._names, "")
        self._emb = self._emb / (np.linalg.norm(self._emb, axis=1, keepdims=True) + 1e-12)

    def retrieve(self, queries: list[Row], K: int, max_K: int = 32) -> CandidateResult:
        qemb = _encode_st(self._model, [q.utt for q in queries], "")
        scores = qemb @ self._emb.T
        topk: list[list[int]] = []
        for i in range(len(queries)):
            order = np.argsort(-scores[i], kind="stable")[:max_K]
            topk.append([int(j) for j in order])
        gold = [q.intent for q in queries]
        return CandidateResult(self.name, "G4", queries[0].locale if queries else "", "intent-name",
                               K, _coverage(topk, gold, K), [t[:K] for t in topk], gold,
                               [q.source_id for q in queries])


def _coverage(topk: list[list[int]], gold: list[int], K: int) -> float:
    hit = sum(1 for t, g in zip(topk, gold) if g in t[:K])
    return hit / max(1, len(gold))


def unique_intent_ranking(scores_row: np.ndarray, index_intents: np.ndarray, max_K: int) -> list[int]:
    # Vectorized: sort examples by score (stable), then take unique intents in order
    # of first appearance. Equivalent to the naive scan but runs at C speed.
    order = np.argsort(-scores_row, kind="stable")
    sorted_intents = index_intents[order]
    _, first_idx = np.unique(sorted_intents, return_index=True)
    first_idx.sort()
    uniq = sorted_intents[first_idx][:max_K]
    return [int(x) for x in uniq]