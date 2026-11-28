"""Classifier training: 3 matched systems x 5 seeds (prereg v1.0 §3).

Train on deduped en-US train only; checkpoint selected once by en-US validation full-space
accuracy, then locked. Target-locale data never enters training or hyperparameter tuning.
Produces 60-intent score matrices for en-US val (checkpoint) and each target locale val/test
(for system selection and one-shot test). Cross-lingual full-space accuracy is the baseline U.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOG, write_json
from .data import LocaleData, Row


def _build_model(base: str, revision: str, n_intents: int, device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from .common import resolve_model

    base, revision = resolve_model(base, revision)
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    encoder = AutoModel.from_pretrained(base, revision=revision, attn_implementation="eager").to(device)
    head = torch.nn.Linear(encoder.config.hidden_size, n_intents).to(device)
    return tok, encoder, head


def _encode_batch(tok, encoder, texts, device, max_length):
    import torch

    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    out = encoder(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)   # mean pooling
    return pooled


def _loss(logits, gold, loss_kind, n_intents):
    import torch
    import torch.nn.functional as F

    if loss_kind == "ce":
        return F.cross_entropy(logits, gold)
    # pairwise softplus: mean over all negatives of softplus(s_neg - s_gold)
    gold_score = logits.gather(1, gold.unsqueeze(1))            # (B,1)
    diff = logits.unsqueeze(1) - gold_score.unsqueeze(2)        # (B,1,n)
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask.scatter_(1, gold.unsqueeze(1), False)
    neg_diff = diff.squeeze(1)[mask]
    return F.softplus(neg_diff).mean()


def train_one(system: dict, seed: int, train_rows: list[Row], val_rows: list[Row],
              cfg: dict, device: str, out_dir: Path) -> dict:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = cfg["training"]
    n_intents = cfg["dataset"]["n_intents"]
    tok, encoder, head = _build_model(system["base"], system["revision"], n_intents, device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=tr["lr_candidates"][0], weight_decay=tr["weight_decay"])

    texts = [r.utt for r in train_rows]
    labels = np.array([r.intent for r in train_rows], dtype=np.int64)
    bs = tr["effective_batch_size"]
    best_acc, best_state = -1.0, None
    for epoch in range(tr["max_epochs"]):
        encoder.train(); head.train()
        perm = np.random.permutation(len(texts))
        for i in range(0, len(texts), bs):
            idx = perm[i:i + bs]
            pooled = _encode_batch(tok, encoder, [texts[j] for j in idx], device, tr["max_length"])
            logits = head(pooled)
            gold = torch.tensor(labels[idx], device=device)
            loss = _loss(logits, gold, system["loss"], n_intents)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tr["grad_clip"])
            opt.step()
        acc = _eval_accuracy(tok, encoder, head, val_rows, device, tr["max_length"], n_intents)
        LOG.info("%s seed%d epoch%d val_acc=%.4f", system["name"], seed, epoch, acc)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_enc = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    head.load_state_dict(best_state); encoder.load_state_dict(best_enc)
    ckpt = out_dir / f"{system['name']}_seed{seed}.pt"
    torch.save({"head": best_state, "encoder": best_enc, "val_acc": best_acc}, ckpt)
    return {"system": system["name"], "seed": seed, "best_val_acc": best_acc, "checkpoint": str(ckpt)}


def _eval_accuracy(tok, encoder, head, rows, device, max_length, n_intents):
    encoder.eval(); head.eval()
    scores = score_rows(tok, encoder, head, rows, device, max_length)
    gold = np.array([r.intent for r in rows])
    return float((scores.argmax(1) == gold).mean()) if len(rows) else 0.0


def score_rows(tok, encoder, head, rows: list[Row], device: str, max_length: int,
               batch_size: int = 64) -> np.ndarray:
    import torch

    encoder.eval(); head.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            pooled = _encode_batch(tok, encoder, [r.utt for r in rows[i:i + batch_size]], device, max_length)
            out.append(head(pooled).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 60))


def produce_scores(system: dict, seed: int, ckpt_path: Path, data: dict[str, LocaleData],
                   cfg: dict, device: str, out_dir: Path) -> dict:
    """Load locked checkpoint, emit score matrices for en-US val + target val/test."""
    import torch

    tr = cfg["training"]
    n_intents = cfg["dataset"]["n_intents"]
    tok, encoder, head = _build_model(system["base"], system["revision"], n_intents, device)
    state = torch.load(ckpt_path, map_location=device)
    encoder.load_state_dict(state["encoder"]); head.load_state_dict(state["head"])
    paths = {}
    targets = [cfg["dataset"]["train_locale"]] + cfg["dataset"]["target_locales"]
    for loc in targets:
        ld = data[loc]
        splits = ["validation"] if loc == cfg["dataset"]["train_locale"] else ["validation", "test"]
        for split in splits:
            rows = getattr(ld, split)
            scores = score_rows(tok, encoder, head, rows, device, tr["max_length"])
            p = out_dir / f"scores_{system['name']}_seed{seed}_{loc}_{split}.npz"
            np.savez(p, scores=scores, gold=np.array([r.intent for r in rows]),
                     source_ids=np.array([r.source_id for r in rows]))
            paths[f"{loc}.{split}"] = str(p)
    return {"system": system["name"], "seed": seed, "score_files": paths}