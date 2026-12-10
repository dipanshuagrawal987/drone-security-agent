"""Generate a simulated night: data/scenarios/<name>/frames.jsonl + ground_truth.json.

Usage (from the repository root):
    python scripts/generate_scenario.py              # default scenario "night_demo"
    python scripts/generate_scenario.py --force      # regenerate even if it exists
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sim.render import ensure_scenario  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default=None, help="scenario name (default from settings)")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()
    t0 = time.time()
    folder = ensure_scenario(args.scenario, force=args.force)
    n = sum(1 for _ in open(folder / "frames.jsonl", encoding="utf-8"))
    print(f"Scenario written to {folder} ({n} lines) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
