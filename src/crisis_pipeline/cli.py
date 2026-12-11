from __future__ import annotations

import argparse
import sys
from pathlib import Path

from crisis_pipeline.pipeline import CheckpointStore, HybridRAGStore, run_single_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mental Wellness Crisis Response CLI")
    parser.add_argument("--mode", choices=["generate", "audit", "both"], default="both")
    parser.add_argument("--trace-id", default="trace_001")
    parser.add_argument("--query", required=True)
    parser.add_argument("--role", default="warden")
    parser.add_argument("--location", default="hostel_b")
    parser.add_argument("--sop-file", default="data/sop_chunks.json")
    parser.add_argument("--roster-file", default="data/rosters.json")
    parser.add_argument("--checkpoint-file", default=".checkpoints/state.json")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--strict-gates", action="store_true")
    args = parser.parse_args(argv)

    try:
        store = HybridRAGStore.from_files(Path(args.sop_file), Path(args.roster_file))
        ckpt = CheckpointStore(Path(args.checkpoint_file))
        result = run_single_case(
            trace_id=args.trace_id,
            query=args.query,
            role=args.role,
            location=args.location,
            store=store,
            checkpoints=ckpt,
            mode=args.mode,
            resume=not args.no_resume,
        )
        print(result.model_dump_json(indent=2))
        if args.strict_gates and result.status in ("BLOCKED_ESCALATED", "SAFE_FALLBACK_SERVED"):
            return 2
        return 0
    except Exception as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
