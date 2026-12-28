#!/usr/bin/env python3
"""Validate a 2612-2B checkpoint against a reference-generated fixture."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--robot-type", choices=("desktop", "ex001"), default="desktop")
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--cuda-id", type=int, default=0)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    from wall_x.inference.mot2612.engine import MoT2612Engine, run_selfcheck

    engine = MoT2612Engine(
        args.checkpoint_path, f"cuda:{args.cuda_id}", robot_type=args.robot_type
    )
    report = run_selfcheck(engine, args.fixture)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}))


if __name__ == "__main__":
    main()
