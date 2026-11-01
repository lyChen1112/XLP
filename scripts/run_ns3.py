#!/usr/bin/env python3
"""Build/run the NS-3 scenario and collect flow and per-file CSV results."""
from __future__ import annotations

import argparse
import csv
import json
import random
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.scenarios import (SCENARIO_FILE_SIZE, SCENARIO_LOSS_PROFILE,
                               SCENARIO_MULTI_CLIENT_WAN, SCENARIO_RACK_WINDOW)  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns3-dir", required=True, type=Path, help="NS-3.46.1 source checkout")
    parser.add_argument("--scenario", choices=(SCENARIO_MULTI_CLIENT_WAN, SCENARIO_FILE_SIZE,
                                                SCENARIO_LOSS_PROFILE, SCENARIO_RACK_WINDOW),
                        default=SCENARIO_MULTI_CLIENT_WAN)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--duration", type=float, default=30000.0)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--files", type=int, default=100)
    parser.add_argument("--file-bytes", type=int, default=10_000_000)
    parser.add_argument("--access-mbps", type=float, default=10.0)
    parser.add_argument("--wired-delay-ms", type=float, default=None,
                        help="One-way wired propagation delay; defaults to 10 ms, or 23.5 ms for loss_profile_sweep")
    parser.add_argument("--fack-threshold", type=int, default=3)
    parser.add_argument("--rack-factor", type=float, default=0.25,
                        help="Direct minRTT multiplier; 0.25 corresponds to minRTT/4")
    parser.add_argument("--xlp-model", type=Path, default=ROOT / "models" / "published_xlp_tree.csv",
                        help="Optional pre-order model CSV; defaults to the published XLP tree")
    parser.add_argument("--capture-samples", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("FACK", "RACK", "XLP"),
                        default=["FACK", "RACK", "XLP"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    args.clients = args.clients or (1 if args.scenario in {SCENARIO_LOSS_PROFILE,
                                                           SCENARIO_RACK_WINDOW} else 3)
    if (min(args.runs, args.clients, args.files, args.file_bytes) < 1
            or args.duration < 10 or args.access_mbps <= 0):
        raise SystemExit("runs, clients, file sizes, and access rate must be positive; duration must be >=10s")

    ns3_dir = args.ns3_dir.resolve()
    launcher = ns3_dir / "ns3"
    if not launcher.is_file():
        raise SystemExit(f"Could not find NS-3 launcher: {launcher}")
    scratch = ns3_dir / "scratch"
    scratch.mkdir(exist_ok=True)
    source = ROOT / "ns3" / "scratch" / "xlp-wan-scenario.cc"
    destination = scratch / source.name
    if destination.exists() and destination.read_bytes() != source.read_bytes():
        raise SystemExit(f"{destination} already exists with different contents; compare it before replacing")
    if not destination.exists():
        shutil.copy2(source, destination)

    rng = random.Random(args.seed)
    raw_flow_rows: list[dict[str, str]] = []
    raw_fct_rows: list[dict[str, str]] = []
    raw_sample_rows: list[dict[str, str]] = []
    cases = [{"condition": "baseline", "file_bytes": args.file_bytes, "files": args.files,
              "rack_factor": args.rack_factor, "rack_tick": None, "loss": None,
              "access_mbps": args.access_mbps, "delay_ms": args.wired_delay_ms or 10.0}]
    if args.scenario == SCENARIO_FILE_SIZE:
        cases = [{"condition": (f"request_{size // 1_000_000}mb" if size >= 1_000_000
                                 else f"request_{size // 1_000}kb"),
                  "file_bytes": size, "files": 1,
                  "rack_factor": args.rack_factor, "rack_tick": None, "loss": 0.07,
                  "access_mbps": args.access_mbps, "delay_ms": args.wired_delay_ms or 10.0}
                 for size in (100_000, 500_000, 27_000_000)]
    elif args.scenario == SCENARIO_LOSS_PROFILE:
        profiles = (("good", 0.30, 3.0), ("median", 0.36, 1.7), ("poor", 0.41, 1.4))
        cases = [{"condition": name, "file_bytes": 500_000, "files": 1,
                  "rack_factor": args.rack_factor, "rack_tick": None, "loss": loss,
                  "access_mbps": rate, "delay_ms": args.wired_delay_ms or 23.5}
                 for name, loss, rate in profiles]
        cases.append({"condition": "mixture", "file_bytes": 500_000, "files": 1,
                      "rack_factor": args.rack_factor, "rack_tick": None, "loss": None,
                      "access_mbps": None, "delay_ms": args.wired_delay_ms or 23.5})
    elif args.scenario == SCENARIO_RACK_WINDOW:
        # The sweep uses minRTT/4 * reo_wnd_incr; the CLI takes the direct multiplier.
        cases = [{"condition": f"rack_window_{i}_16", "file_bytes": args.file_bytes,
                  "files": args.files, "rack_factor": i / 64.0, "rack_tick": i,
                  "loss": 0.07, "access_mbps": args.access_mbps,
                  "delay_ms": args.wired_delay_ms or 10.0}
                 for i in range(9, 0, -1)]
        cases.append({"condition": "xlp_control", "file_bytes": args.file_bytes,
                      "files": args.files, "rack_factor": args.rack_factor, "rack_tick": None,
                      "loss": 0.07, "access_mbps": args.access_mbps,
                      "delay_ms": args.wired_delay_ms or 10.0})

    for run in range(1, args.runs + 1):
        for case in cases:
            condition = case["condition"]
            file_bytes, files = case["file_bytes"], case["files"]
            rack_factor, rack_tick = case["rack_factor"], case["rack_tick"]
            loss = case["loss"]
            access_mbps, delay_ms = case["access_mbps"], case["delay_ms"]
            if args.scenario == SCENARIO_MULTI_CLIENT_WAN:
                loss = rng.uniform(0.02, 0.12)
            elif args.scenario == SCENARIO_LOSS_PROFILE and condition == "mixture":
                profile = rng.choice(((0.30, 3.0), (0.36, 1.7), (0.41, 1.4)))
                loss, access_mbps = profile
            for variant in args.variants:
                selected_variants = [variant]
                if args.scenario == SCENARIO_RACK_WINDOW:
                    if condition.startswith("rack_window_") and variant != "RACK":
                        continue
                    if condition == "xlp_control" and variant != "XLP":
                        continue
                for selected in selected_variants:
                    run_seed = args.seed + (run - 1) * 1000 + (cases.index(case) * 10)
                    stem = f"{args.scenario}_r{run:03d}_{condition}_{selected}"
                    metric_path = args.output_dir / "ns3_runs" / f"{stem}.csv"
                    fct_path = args.output_dir / "ns3_runs" / f"{stem}_fct.csv"
                    sample_path = args.output_dir.parent / "capture" / f"{stem}_samples.csv"
                    metric_path.parent.mkdir(parents=True, exist_ok=True)
                    fct_path.parent.mkdir(parents=True, exist_ok=True)
                    if args.capture_samples or args.scenario == SCENARIO_LOSS_PROFILE:
                        sample_path.parent.mkdir(parents=True, exist_ok=True)
                    command_args = [
                        f"--seed={run_seed}", f"--clients={args.clients}",
                        f"--filesPerClient={files}", f"--fileBytes={file_bytes}",
                        f"--accessMbps={access_mbps}", f"--wiredLoss={loss:.8f}",
                        f"--wiredDelayMs={delay_ms}",
                        f"--duration={args.duration}", f"--variant={selected}",
                        f"--fackThreshold={args.fack_threshold}",
                        f"--rackReorderFactor={rack_factor:.8g}",
                        f"--csv={metric_path.resolve()}", f"--fctCsv={fct_path.resolve()}",
                    ]
                    if selected == "XLP" and args.xlp_model.is_file():
                        command_args.append(f"--xlpModel={args.xlp_model.resolve()}")
                    if args.capture_samples or args.scenario == SCENARIO_LOSS_PROFILE:
                        command_args += ["--captureSamples=1", f"--samplesCsv={sample_path.resolve()}"]
                    ns3_command = "scratch/xlp-wan-scenario " + " ".join(shlex.quote(v) for v in command_args)
                    print(f"NS-3 {run}/{args.runs}: {condition}, {selected}, seed={run_seed}, loss={loss:.4f}", flush=True)
                    proc = subprocess.run([sys.executable, str(launcher), "run", ns3_command],
                                          cwd=ns3_dir, text=True, capture_output=True)
                    if proc.returncode:
                        raise SystemExit(f"NS-3 scenario failed:\n{proc.stdout}\n{proc.stderr}")
                    current_flow_rows = read_rows(metric_path)
                    if not current_flow_rows or any(row.get("completed") != "1" for row in current_flow_rows):
                        raise SystemExit(
                            f"At least one transfer stopped before completion in {metric_path}. "
                            "Increase --duration and run again."
                        )
                    for row in current_flow_rows:
                        row.update({"scenario": args.scenario, "run": str(run), "condition": condition,
                                    "detector": selected, "files": str(files),
                                    "file_bytes": str(file_bytes), "duration_s": row.get("elapsed_s", "0"),
                                    "rto_file_ratio_pct": row.get("rto_ratio_pct", "0"),
                                    "download_kib_s": str(int(row.get("delivered_bytes", "0")) /
                                                           max(float(row.get("elapsed_s", "0")), 1e-12) / 1024),
                                    "data_kind": "NS3_SIMULATION"})
                        if rack_tick is not None:
                            row["rack_reordering_increment"] = f"{rack_tick}/16"
                        raw_flow_rows.append(row)
                    for row in read_rows(fct_path):
                        row.update({"scenario": args.scenario, "run": str(run), "condition": condition,
                                    "data_kind": "NS3_SIMULATION"})
                        if rack_tick is not None:
                            row["rack_reordering_increment"] = f"{rack_tick}/16"
                        raw_fct_rows.append(row)
                    if (args.capture_samples or args.scenario == SCENARIO_LOSS_PROFILE) and sample_path.exists():
                        for row in read_rows(sample_path):
                            row.update({"condition": condition, "data_kind": "NS3_SIMULATION_TRAINING"})
                            raw_sample_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / f"ns3_flow_metrics_{args.scenario}.csv", raw_flow_rows)
    write_rows(args.output_dir / f"ns3_file_fct_{args.scenario}.csv", raw_fct_rows)
    if raw_sample_rows:
        write_rows(args.output_dir.parent / "capture" / f"ns3_{args.scenario}_samples.csv", raw_sample_rows)
    metadata = {
        "scenario": args.scenario, "runs": args.runs, "clients": args.clients,
        "workloads": [{"condition": case["condition"], "file_bytes": case["file_bytes"],
                       "files_per_client": case["files"], "loss_probability": case["loss"],
                       "access_mbps": case["access_mbps"], "wired_delay_ms": case["delay_ms"]}
                      for case in cases],
        "base_seed": args.seed, "simulation_stop_s": args.duration,
        "access_mbps": args.access_mbps, "fack_threshold": args.fack_threshold,
        "rack_reordering_factor": args.rack_factor,
        "wired_loss_sampling": ("uniform over [0.02, 0.12] per run, paired across detectors"
                                 if args.scenario == SCENARIO_MULTI_CLIENT_WAN else "fixed or profile-selected; see workloads"),
        "mixture_profile_sampling": "random per run (one client per profile run)"
                                    if args.scenario == SCENARIO_LOSS_PROFILE else None,
        "xlp_model": args.xlp_model.resolve().relative_to(ROOT).as_posix()
                     if args.xlp_model.is_file() and args.xlp_model.resolve().is_relative_to(ROOT)
                     else (args.xlp_model.resolve().as_posix() if args.xlp_model.is_file()
                           else "published XLP tree"),
        "data_kind": "NS3_SIMULATION",
    }
    (args.output_dir / "ns3_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Collected {len(raw_flow_rows)} flow rows and {len(raw_fct_rows)} per-file FCT rows")


if __name__ == "__main__":
    main()
