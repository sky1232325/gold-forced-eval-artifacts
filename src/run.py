"""Phase 2 experiment CLI.

Staged execution honoring the frozen prereg gate:
  python -m src.run phase2a   # data integrity + validation retrieval gate (cheap, run first)
  python -m src.run phase2b   # training + selection (REFUSES unless 2A PROCEED)
  python -m src.run phase2c   # audit + upgrade-gate PASS/FAIL + secondary analyses
  python -m src.run all       # 2a -> (if proceed) 2b -> 2c

Outputs land in --out (default: outputs/). Nothing here opens target test before the gate.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import LOG, setup_logging, load_protocol, file_sha256, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["phase2a", "phase2b", "phase2c", "all"])
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config" / "protocol.yaml"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "outputs"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    setup_logging(out, args.phase)
    cfg = load_protocol(Path(args.config))

    # record protocol hash for audit
    write_json(out / "protocol_hash.json", {"config_sha256": file_sha256(Path(args.config)),
                                            "protocol_version": cfg["protocol_version"]})

    from .phase2a import run_phase2a
    from .phase2b import run_phase2b
    from .phase2c import run_phase2c

    if args.phase == "phase2a":
        run_phase2a(cfg, out, args.device)
    elif args.phase == "phase2b":
        run_phase2b(cfg, out, args.device)
    elif args.phase == "phase2c":
        run_phase2c(cfg, out)
    elif args.phase == "all":
        a = run_phase2a(cfg, out, args.device)
        if a["gates"]["proceed_to_phase2b"]:
            run_phase2b(cfg, out, args.device)
            run_phase2c(cfg, out)
        else:
            LOG.info("STOP-LOSS at Phase 2A; training matrix not run. See phase2a_gate_report.json")


if __name__ == "__main__":
    main()