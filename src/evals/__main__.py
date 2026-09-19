"""`python -m src.evals [--live] [--only id ...]` runs the scenario set and prints a score table."""

from __future__ import annotations

import argparse
import asyncio
import sys

from src.evals import live_available, run_scenarios, score_table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.evals")
    parser.add_argument("--live", action="store_true", help="call the real model (needs a key)")
    parser.add_argument("--only", nargs="*", help="scenario ids to run")
    args = parser.parse_args(argv)
    if args.live and not live_available():
        print("--live requested but ANTHROPIC_API_KEY is not set; nothing was run.")
        return 2
    mode, outcomes = asyncio.run(run_scenarios(live=args.live, only=args.only))
    print(score_table(mode, outcomes))
    return 0 if all(o.passed for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
