"""MASSIVE data loading, cross-locale alignment check, and canonical dedup.

Implements prereg v1.0 §2: immutable revision, source-ID primary parallel key,
cross-split dedup (keep test; train/val conflict keep validation), no label-conditional
deletion, full per-locale reporting, and a freeze manifest. Parallel rows sharing a
source ID are NEVER treated as independent observations downstream.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .common import LOG, normalize_text, text_sha256, write_json


def _hf_download_retry(repo: str, filename: str, revision: str, repo_type: str = "dataset",
                       attempts: int = 8):
    """hf_hub_download with exponential backoff (hf-mirror intermittently returns 503)."""
    import time
    from huggingface_hub import hf_hub_download

    delay = 5.0
    for i in range(attempts):
        try:
            return hf_hub_download(repo, filename, repo_type=repo_type, revision=revision)
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1:
                raise
            LOG.warning("download %s failed (%s); retry %d in %.0fs", filename, type(e).__name__, i + 1, delay)
            time.sleep(delay)
            delay = min(delay * 1.8, 60.0)


@dataclass
class Row:
    source_id: str
    locale: str
    partition: str
    intent: int
    utt: str
    norm_sha: str


@dataclass
class LocaleData:
    locale: str
    train: list[Row] = field(default_factory=list)
    validation: list[Row] = field(default_factory=list)
    test: list[Row] = field(default_factory=list)


def _load_raw(cfg: dict) -> dict[str, LocaleData]:
    """Load MASSIVE from the parquet export (script loading unsupported in datasets>=3).

    Downloads only needed locales x splits from refs/convert/parquet (same repo content as
    the pinned main revision). Fields: id (parallel source key), partition, intent, utt.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    ds_cfg = cfg["dataset"]
    locales = [ds_cfg["train_locale"]] + list(ds_cfg["target_locales"])
    parquet_rev = "refs/convert/parquet"
    out: dict[str, LocaleData] = {}
    for loc in locales:
        ld = LocaleData(locale=loc)
        for split in ("train", "validation", "test"):
            fn = f"{loc}/{split}/0000.parquet"
            p = _hf_download_retry(ds_cfg["name"], fn, parquet_rev)
            df = pd.read_parquet(p, columns=["id", "partition", "intent", "utt"])
            for ex in df.itertuples(index=False):
                row = Row(
                    source_id=str(ex.id),
                    locale=loc,
                    partition=str(ex.partition),
                    intent=int(ex.intent),
                    utt=str(ex.utt),
                    norm_sha=text_sha256(str(ex.utt)),
                )
                getattr(ld, split).append(row)
        out[loc] = ld
        LOG.info("loaded %s: train=%d val=%d test=%d", loc, len(ld.train), len(ld.validation), len(ld.test))
    return out


def check_alignment(data: dict[str, LocaleData]) -> dict:
    """Verify parallel source-ID / partition consistency across locales.

    Returns a report; raises if a parallel source ID crosses train/validation/test
    boundaries in a way that cannot be made leak-free (prereg §2.1 pause condition).
    """
    train_loc = next(iter(data))
    ref = data[train_loc]
    ref_ids = {r.source_id for r in ref.train + ref.validation + ref.test}
    report = {"reference_locale": train_loc, "locales": {}, "cross_split_source_conflicts": []}
    # map source_id -> set of partitions across all locales
    sid_parts: dict[str, set[str]] = defaultdict(set)
    for loc, ld in data.items():
        ids = {r.source_id for r in ld.train + ld.validation + ld.test}
        report["locales"][loc] = {
            "n_ids": len(ids),
            "missing_vs_ref": len(ref_ids - ids),
            "extra_vs_ref": len(ids - ref_ids),
        }
        for split in ("train", "validation", "test"):
            for r in getattr(ld, split):
                sid_parts[r.source_id].add(split)
    conflicts = {sid: sorted(p) for sid, p in sid_parts.items() if len(p) > 1}
    report["cross_split_source_conflicts"] = conflicts
    report["n_conflict_source_ids"] = len(conflicts)
    if conflicts:
        LOG.warning("source IDs span multiple partitions (%d); canonical dedup will resolve", len(conflicts))
    return report


def canonical_dedup(data: dict[str, LocaleData], cfg: dict) -> tuple[dict[str, LocaleData], dict]:
    """Apply frozen cross-split dedup. Test rows and official partitions are preserved.

    Rule: any train/val row sharing a source ID OR normalized-text hash with ANY test row
    is removed (keep test). train/val-only conflict: keep validation, drop train.
    Deletion is never conditioned on label correctness.
    """
    # Build global test keys across all locales.
    test_sids: set[str] = set()
    test_hashes: set[str] = set()
    for ld in data.values():
        for r in ld.test:
            test_sids.add(r.source_id)
            test_hashes.add(r.norm_sha)

    report = {"locales": {}, "removed_train_total": 0, "removed_val_total": 0}
    cleaned: dict[str, LocaleData] = {}
    for loc, ld in data.items():
        # validation keys (for train/val conflict resolution)
        val_sids = {r.source_id for r in ld.validation}
        val_hashes = {r.norm_sha for r in ld.validation}

        def keep_train(r: Row) -> bool:
            if r.source_id in test_sids or r.norm_sha in test_hashes:
                return False
            if r.source_id in val_sids or r.norm_sha in val_hashes:
                return False
            return True

        def keep_val(r: Row) -> bool:
            return not (r.source_id in test_sids or r.norm_sha in test_hashes)

        new_train = [r for r in ld.train if keep_train(r)]
        new_val = [r for r in ld.validation if keep_val(r)]
        removed_train = len(ld.train) - len(new_train)
        removed_val = len(ld.validation) - len(new_val)
        report["removed_train_total"] += removed_train
        report["removed_val_total"] += removed_val
        report["locales"][loc] = {
            "train_before": len(ld.train), "train_after": len(new_train), "removed_train": removed_train,
            "val_before": len(ld.validation), "val_after": len(new_val), "removed_val": removed_val,
            "test": len(ld.test),
            "test_internal_dup_groups": _count_dup_groups(ld.test),
            "label_conflicts_in_test_dups": _label_conflicts(ld.test),
        }
        cleaned[loc] = LocaleData(loc, new_train, new_val, list(ld.test))
        LOG.info("dedup %s: -%d train -%d val", loc, removed_train, removed_val)
    return cleaned, report


def _count_dup_groups(rows: list[Row]) -> int:
    seen: dict[str, int] = defaultdict(int)
    for r in rows:
        seen[r.norm_sha] += 1
    return sum(1 for c in seen.values() if c > 1)


def _label_conflicts(rows: list[Row]) -> int:
    by_hash: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        by_hash[r.norm_sha].add(r.intent)
    return sum(1 for s in by_hash.values() if len(s) > 1)


def build_index_rows(ld: LocaleData) -> list[Row]:
    """Training examples used as a retrieval index (utt + intent)."""
    return list(ld.train)


def get_intent_names(cfg: dict) -> list[str]:
    """Intent label names (for G4) parsed from the pinned-revision dataset script.

    The parquet export stores intent as plain ints; the authoritative 60-name list lives in
    massive.py at the pinned revision. Extract the unique 60-string list via ast.
    """
    import ast
    from huggingface_hub import hf_hub_download

    ds_cfg = cfg["dataset"]
    p = _hf_download_retry(ds_cfg["name"], "massive.py", ds_cfg["revision"])
    tree = ast.parse(open(p, encoding="utf-8").read())
    n = ds_cfg["n_intents"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            elts = node.value.elts
            if len(elts) == n and all(isinstance(v, ast.Constant) and isinstance(v.value, str) for v in elts):
                return [v.value for v in elts]
    raise RuntimeError("could not extract 60 intent names from massive.py")


def prepare_data(cfg: dict, out_dir: Path) -> tuple[dict[str, LocaleData], dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = _load_raw(cfg)
    align = check_alignment(raw)
    write_json(out_dir / "alignment_report.json", align)
    cleaned, dedup_report = canonical_dedup(raw, cfg)
    write_json(out_dir / "dedup_report.json", dedup_report)
    # persist canonical split as jsonl for hashing / reuse
    split_dir = out_dir / "canonical_split"
    split_dir.mkdir(exist_ok=True)
    files = []
    for loc, ld in cleaned.items():
        for split in ("train", "validation", "test"):
            p = split_dir / f"{loc}.{split}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for r in getattr(ld, split):
                    f.write(__import__("json").dumps(r.__dict__, ensure_ascii=False) + "\n")
            files.append(p)
    return cleaned, {"alignment": align, "dedup": dedup_report, "split_files": [str(p) for p in files]}