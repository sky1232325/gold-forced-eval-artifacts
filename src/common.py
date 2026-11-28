"""Shared utilities: hashing, text normalization, manifests, logging.

Implements the frozen dedup normalization (NFKC, lower, strip, collapse whitespace;
punctuation preserved) and SHA-256 manifest helpers used across all phases.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

LOG = logging.getLogger("phase2")


def setup_logging(out_dir: Path, name: str = "run") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    LOG.handlers.clear()
    LOG.addHandler(sh)
    LOG.addHandler(fh)


_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Frozen normalization: NFKC -> lower -> strip -> collapse whitespace. Keep punctuation."""
    t = unicodedata.normalize("NFKC", text)
    t = t.lower().strip()
    t = _WS.sub(" ", t)
    return t


def text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_manifest(out_dir: Path, files: list[Path], extra: dict | None = None) -> Path:
    """Write SHA256SUMS-style manifest for a set of artifact files."""
    entries = {str(p): file_sha256(p) for p in files if p.exists()}
    manifest = {"files": entries}
    if extra:
        manifest.update(extra)
    mp = out_dir / "data_manifest.json"
    write_json(mp, manifest)
    lines = [f"{h}  {name}" for name, h in entries.items()]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def load_protocol(config_path: Path) -> dict:
    import yaml

    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_MODEL_PATHS = None


def resolve_model(repo: str, revision: str | None):
    """Map an HF repo to a local ModelScope snapshot if available (HF egress quota workaround).

    Returns (path_or_repo, revision_or_None). The intended HF revision stays in protocol.yaml
    for audit; outputs/model_paths.json records the actual ModelScope source used.
    Local paths in model_paths.json are relative to $MODEL_ROOT (default: <repo>/models),
    so the package is portable across machines.
    """
    import os
    global _MODEL_PATHS
    if _MODEL_PATHS is None:
        p = Path(__file__).resolve().parent.parent / "outputs" / "model_paths.json"
        _MODEL_PATHS = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if repo in _MODEL_PATHS:
        lp = Path(_MODEL_PATHS[repo]["local_path"])
        if not lp.is_absolute():
            base = Path(os.environ.get("MODEL_ROOT", str(Path(__file__).resolve().parent.parent / "models")))
            lp = base / lp
        return str(lp), None
    return repo, revision