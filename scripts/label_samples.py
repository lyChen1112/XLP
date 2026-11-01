#!/usr/bin/env python3
"""Apply the server-side retransmission/D-SACK packet-label proxy."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.loss_detection import packet_label  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "capture" / "packet_samples.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "capture" / "labeled_samples.csv")
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"flow_id", "gamma", "alpha", "lambda", "was_retransmitted", "dsack_seen"}
    if rows and not required.issubset(rows[0]):
        raise SystemExit(f"Input is missing required columns: {', '.join(sorted(required - set(rows[0])))}")
    for row in rows:
        row["label"] = packet_label(bool(int(row["was_retransmitted"])), bool(int(row["dsack_seen"])))
        row["label_source"] = "retransmission_without_DSACK_proxy"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) + (["label_source"] if rows and "label_source" not in rows[0] else [])
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Labeled {len(rows)} packet samples -> {args.output}")


if __name__ == "__main__":
    main()
