"""Classifier training entry point (Reproducibility checklist: training details / hyperparameters / runs).

Trains the three matched systems (xlmr_ce, xlmr_pairwise, mbert_ce) on deduped en-US train only;
checkpoint selected once by en-US validation FULL-SPACE accuracy (60 intents), then locked.
Target-locale data never enters training or hyperparameter tuning. Mean-pooled encoder + linear
head, fp32 (no mixed precision in code), eager attention. Hyperparameters: config/training.yaml
(mirrors config/protocol_v1.2.yaml `training`).

Usage:
  python scripts/train_classifier.py --system xlmr_ce --seed 42
  python scripts/train_classifier.py --all --seeds 42 43 44 45 46
Outputs: outputs/checkpoints/<system>_seed<seed>.pt and outputs_v12/scores_<system>_seed<seed>_<loc>_<split>.npz
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.common import LOG, setup_logging, write_json
from src.data import LocaleData, Row
from src import train as T


def load_data(cfg):
    canon = ROOT / "outputs_probeB2" / "canonical_split"
    data = {}
    for loc in [cfg["dataset"]["train_locale"]] + cfg["dataset"]["target_locales"]:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            for line in open(canon / f"{loc}.{split}.jsonl", encoding="utf-8"):
                getattr(ld, split).append(Row(**json.loads(line)))
        data[loc] = ld
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "config" / "protocol_v1.2.yaml", encoding="utf-8"))
    tr_cfg = yaml.safe_load(open(ROOT / "config" / "training.yaml", encoding="utf-8"))
    cfg["training"] = tr_cfg["training"]
    setup_logging(ROOT / "outputs" / "train")
    data = load_data(cfg)
    systems = cfg["systems"] if args.all else [s for s in cfg["systems"] if s["name"] == args.system]
    seeds = args.seeds if args.seeds else ([args.seed] if not args.all else cfg["seeds"])
    ckpt_dir = ROOT / "outputs" / "checkpoints"; ckpt_dir.mkdir(parents=True, exist_ok=True)
    scores_dir = ROOT / "outputs_v12"; scores_dir.mkdir(parents=True, exist_ok=True)
    train_rows = data[cfg["dataset"]["train_locale"]].train
    val_rows = data[cfg["dataset"]["train_locale"]].validation
    manifest = []
    for sysm in systems:
        for seed in seeds:
            info = T.train_one(sysm, seed, train_rows, val_rows, cfg, args.device, ckpt_dir)
            paths = T.produce_scores(sysm, seed, Path(info["checkpoint"]), data, cfg, args.device, scores_dir)
            manifest.append({**info, "score_files": paths})
            LOG.info("done %s seed%d val_acc=%.4f", sysm["name"], seed, info["best_val_acc"])
    write_json(ROOT / "outputs" / "train" / "training_manifest.json", {"runs": manifest})


if __name__ == "__main__":
    main()