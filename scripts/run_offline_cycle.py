#!/usr/bin/env python3
"""Run a simulated capture, label, train, and export cycle for the offline module."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def portable_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--runs-per-condition", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--file-bytes", type=int, default=500_000)
    parser.add_argument("--capture-dir", type=Path, default=ROOT / "data" / "capture")
    args = parser.parse_args()
    if args.cycles < 1 or args.runs_per_condition < 1:
        raise SystemExit("cycles and runs-per-condition must be positive")
    args.capture_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for cycle in range(args.cycles):
        raw = args.capture_dir / f"packet_samples_cycle_{cycle + 1:02d}.csv"
        labeled = args.capture_dir / f"labeled_samples_cycle_{cycle + 1:02d}.csv"
        train_metrics = ROOT / "results" / f"training_cycle_{cycle + 1:02d}.json"
        seed = args.seed + cycle * 100_000
        subprocess.run([sys.executable, str(ROOT / "scripts" / "capture_training_data.py"),
                        "--runs", str(args.runs_per_condition), "--file-bytes", str(args.file_bytes),
                        "--seed", str(seed), "--output", str(raw)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "label_samples.py"),
                        "--input", str(raw), "--output", str(labeled)], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_model.py"),
                        "--capture", str(labeled), "--model-json", str(ROOT / "models" / "xlp_tree.json"),
                        "--model-csv", str(ROOT / "models" / "xlp_tree.csv"),
                        "--metrics", str(train_metrics), "--seed", str(seed)], check=True)
        report = json.loads(train_metrics.read_text(encoding="utf-8"))
        reports.append({"cycle": cycle + 1, "simulated_elapsed_hours": 2 * (cycle + 1),
                        "capture_rows": report["rows_after_flow_filter"],
                        "metrics_file": portable_path(train_metrics),
                        "model_json": portable_path(ROOT / "models" / "xlp_tree.json"),
                        "model_csv": portable_path(ROOT / "models" / "xlp_tree.csv")})
    cycle_report = {"data_kind": "PACKET_SIMULATION_TRAINING", "cycle_interval_hours": 2,
                    "cycles": reports}
    (ROOT / "results" / "offline_training_cycles.json").write_text(
        json.dumps(cycle_report, indent=2), encoding="utf-8")
    print(json.dumps(cycle_report, indent=2))


if __name__ == "__main__":
    main()
