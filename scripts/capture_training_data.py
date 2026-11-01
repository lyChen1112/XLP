#!/usr/bin/env python3
"""Generate packet traces for the offline model-training pipeline."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.transport import simulate_flow  # noqa: E402

PROFILES = {
    "good": {"loss": 0.30, "bandwidth": 3.0, "rtt": 47.0},
    "median": {"loss": 0.36, "bandwidth": 1.7, "rtt": 47.0},
    "poor": {"loss": 0.41, "bandwidth": 1.4, "rtt": 47.0},
}
FIELDS = ["flow_id", "condition", "seed", "detector", "gamma", "alpha", "lambda",
          "event_time_s", "latest_seq", "seq", "attempts", "was_retransmitted",
          "dsack_seen", "label", "predicted_lost", "ground_truth_lost", "data_kind"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=4, help="Flows per network condition")
    parser.add_argument("--file-bytes", type=int, default=500_000)
    parser.add_argument("--reorder-probability", type=float, default=0.15)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "capture" / "packet_samples.csv")
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()
    if args.runs < 1 or args.file_bytes < 1400 or not 0.0 <= args.reorder_probability <= 1.0:
        raise SystemExit("runs must be positive and file-bytes must be at least one MSS")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    # The packet-level model uses the published profile averages as parameters;
    # it does not read or claim to contain Akamai packet captures.
    conditions = [(name, params) for name, params in PROFILES.items()]
    conditions += [("mixture", None)]
    for condition, nominal in conditions:
        for run in range(args.runs):
            params = nominal or PROFILES[rng.choice(tuple(PROFILES))]
            flow_seed = args.seed + len(rows) + run + 1
            flow_id = f"train-{condition}-{run + 1:03d}"
            result = simulate_flow(
                file_bytes=args.file_bytes, files=1, detector="FACK",
                loss_probability=params["loss"], ack_loss_probability=0.0,
                bandwidth_mbps=params["bandwidth"], rtt_ms=params["rtt"],
                reorder_probability=args.reorder_probability, reorder_extra_ms=12.0,
                rtt_jitter_ms=2.0, seed=flow_seed, flow_id=flow_id, capture_samples=True,
            )
            for sample in result.samples:
                rows.append({
                    **sample, "condition": condition, "seed": flow_seed,
                    "detector": "FACK", "data_kind": "PACKET_SIMULATION_TRAINING",
                })
            print(f"{condition} {run + 1}/{args.runs}: {len(result.samples)} packet samples", flush=True)

    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
