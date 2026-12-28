#!/usr/bin/env python3
"""Validate a WALL-OSS-1.0 checkpoint against a reference-generated fixture."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-path", required=True, help="Hub root or model directory"
    )
    parser.add_argument(
        "--robot-type",
        choices=("teletwin_desktop", "quanta_x1_pro"),
        default="teletwin_desktop",
        help="Robot mode (default: %(default)s).",
    )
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
