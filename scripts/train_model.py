#!/usr/bin/env python3
"""Train and export the depth-limited DT used by the online XLP detector."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.training import train_from_capture  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "data" / "capture" / "labeled_samples.csv")
    parser.add_argument("--model-json", type=Path, default=ROOT / "models" / "xlp_tree.json")
    parser.add_argument("--model-csv", type=Path, default=ROOT / "models" / "xlp_tree.csv")
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "training_metrics.json")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()
    report = train_from_capture(args.capture, args.model_json, args.model_csv,
                                args.metrics, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
