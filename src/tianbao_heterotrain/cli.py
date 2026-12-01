"""CLI for CPU-only archive/claims inspection."""

from __future__ import annotations

import argparse
import json
import sys

from .archive import verify_archive
from .capacity import budget
from .claims import load_claims, load_metrics, summarize_claims
from .checkpoint import validate_manifest
from .events import coverage


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("claims", help="summarize the frozen claims ledger")
    sub.add_parser("metrics", help="print aggregate verified metrics")
    b = sub.add_parser("budget", help="static parameter/KV bookkeeping")
    b.add_argument("--parameters", type=int, default=8_189_195_264)
    b.add_argument("--world", type=int, default=2)
    b.add_argument("--resident", type=int, default=1_543_571_456)
    b.add_argument("--context", type=int, default=40_960)
    b.add_argument("--layers", type=int, default=36)
    b.add_argument("--kv-heads", type=int, default=8)
    b.add_argument("--head-dim", type=int, default=128)
    b.add_argument("--batch", type=int, default=1)
    b.add_argument("--no-master", action="store_true")
    v = sub.add_parser("verify", help="verify a private inventory archive")
    v.add_argument("archive")
    e = sub.add_parser("events", help="report event coverage, not pass/fail")
    e.add_argument("log")
    m = sub.add_parser("manifest", help="structurally validate a TT_RAW_V1 manifest")
    m.add_argument("path")

    args = parser.parse_args(argv)
    try:
        if args.command == "claims":
            _print(summarize_claims(load_claims()))
        elif args.command == "metrics":
            _print(load_metrics())
        elif args.command == "budget":
            _print(budget(
                parameters=args.parameters,
                world_size=args.world,
                resident_params_per_rank=args.resident,
                context=args.context,
                layers=args.layers,
                kv_heads=args.kv_heads,
                head_dim=args.head_dim,
                batch=args.batch,
                fp32_master=not args.no_master,
            ))
        elif args.command == "verify":
            _print(verify_archive(args.archive))
        elif args.command == "events":
            _print(coverage(args.log))
        elif args.command == "manifest":
            _print(validate_manifest(args.path))
    except Exception as exc:  # CLI boundary: report, never fall back to training
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
