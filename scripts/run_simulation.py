#!/usr/bin/env python3
"""Run packet-level XLP experiments and collect flow/FCT/sample data."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.transport import simulate_flow  # noqa: E402
from xlp_sim.scenarios import (SCENARIO_FILE_SIZE, SCENARIO_LOSS_PROFILE,
                               SCENARIO_MULTI_CLIENT_WAN, SCENARIO_RACK_WINDOW)
from xlp_sim.tree import DecisionTree, published_xlp_tree  # noqa: E402

DETECTORS = ("FACK", "RACK", "XLP")
FLOW_FIELDS = ["scenario", "run", "seed", "flow_id", "condition", "detector", "file_bytes",
               "files", "bandwidth_mbps", "rtt_ms", "loss_probability", "duration_s",
               "delivered_bytes", "goodput_mbps", "download_kib_s", "mean_fct_s", "p50_fct_s",
               "original_packets", "retransmitted_packets", "rto_retransmissions",
               "retransmission_ratio_pct", "rto_triggered_files", "rto_file_ratio_pct",
               "rto_packet_ratio_pct", "rto_retransmission_share_pct",
               "events_processed", "data_kind"]
FCT_FIELDS = ["scenario", "run", "seed", "flow_id", "condition", "detector", "file_bytes",
              "file_index", "fct_s", "download_kib_s", "data_kind"]
SAMPLE_FIELDS = ["flow_id", "condition", "seed", "detector", "gamma", "alpha", "lambda",
                 "event_time_s", "latest_seq", "seq", "attempts", "was_retransmitted",
                 "dsack_seen", "label", "predicted_lost", "ground_truth_lost", "data_kind"]
BASELINE_CONDITIONS = {"baseline": (0.07, 10.0, 30.0)}
LOSS_PROFILE_CONDITIONS = {
    "good": (0.30, 3.0, 47.0),
    "median": (0.36, 1.7, 47.0),
    "poor": (0.41, 1.4, 47.0),
}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(SCENARIO_FILE_SIZE, SCENARIO_MULTI_CLIENT_WAN,
                                                SCENARIO_LOSS_PROFILE, SCENARIO_RACK_WINDOW),
                        default=SCENARIO_FILE_SIZE)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--clients", type=int, default=None)
    parser.add_argument("--files", type=int, default=None, help="Requests per flow; V.B uses 100")
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--ack-loss", type=float, default=0.0,
                        help="ACK-path loss probability (0 by default;  does not specify direction)")
    parser.add_argument("--fack-threshold", type=int, default=3,
                        help="Higher SACKed packets required before FACK declares a gap lost")
    parser.add_argument("--rack-unit", type=float, default=1.0,
                        help="RACK reordering-window multiplier; the sweep varies this by 1/16 steps")
    parser.add_argument("--reorder-probability", type=float, default=0.03)
    parser.add_argument("--reorder-extra-ms", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "published_xlp_tree.json",
                        help="Online DT; defaults to the published XLP tree structure")
    parser.add_argument("--include-samples", action="store_true")
    args = parser.parse_args()
    args.clients = args.clients or (1 if args.scenario == SCENARIO_RACK_WINDOW else 3)
    args.files = args.files or (100 if args.scenario in {SCENARIO_MULTI_CLIENT_WAN,
                                                         SCENARIO_RACK_WINDOW} else 1)
    if (min(args.runs, args.clients, args.files, args.fack_threshold) < 1
            or args.rack_unit <= 0
            or not 0.0 <= args.ack_loss < 1.0
            or not 0.0 <= args.reorder_probability <= 1.0):
        raise SystemExit("runs, clients, and files must be positive")

    tree = DecisionTree.read_json(args.model) if args.model.is_file() else published_xlp_tree()
    flow_rows: list[dict] = []
    fct_rows: list[dict] = []
    sample_rows: list[dict] = []
    rng = random.Random(args.seed)

    if args.scenario == SCENARIO_FILE_SIZE:
        cases = [(SCENARIO_FILE_SIZE, condition, size, *BASELINE_CONDITIONS["baseline"])
                 for condition, size in (("request_100kb", 100_000),
                                         ("request_500kb", 500_000),
                                         ("request_27mb", 27_000_000))]
    elif args.scenario == SCENARIO_MULTI_CLIENT_WAN:
        cases = [(SCENARIO_MULTI_CLIENT_WAN, "baseline", 10_000_000,
                  *BASELINE_CONDITIONS["baseline"])]
    elif args.scenario == SCENARIO_LOSS_PROFILE:
        cases = [(SCENARIO_LOSS_PROFILE, condition, 500_000, *params)
                 for condition, params in LOSS_PROFILE_CONDITIONS.items()]
        cases += [(SCENARIO_LOSS_PROFILE, "mixture", 500_000, 0.36, 1.7, 47.0)]
    else:
        cases = [(SCENARIO_RACK_WINDOW, "baseline", 10_000_000,
                  *BASELINE_CONDITIONS["baseline"])]

    for run in range(1, args.runs + 1):
        for scenario, condition, file_bytes, nominal_loss, bandwidth, rtt_ms in cases:
            # Keep detectors paired on the same loss draw for each flow/seed.
            if scenario == SCENARIO_MULTI_CLIENT_WAN:
                loss = rng.uniform(0.02, 0.12)
            else:
                loss = nominal_loss
            for client in range(args.clients):
                seed = args.seed + (run - 1) * 10_000 + client
                flow_loss, flow_bandwidth, flow_rtt_ms = loss, bandwidth, rtt_ms
                if scenario == SCENARIO_LOSS_PROFILE and condition == "mixture":
                    flow_loss, flow_bandwidth, flow_rtt_ms = rng.choice(list(LOSS_PROFILE_CONDITIONS.values()))
                for detector in DETECTORS:
                    variants = [args.rack_unit]
                    if scenario == SCENARIO_RACK_WINDOW and detector == "RACK":
                        variants = [i / 16.0 for i in range(9, 0, -1)]
                    for rack_unit in variants:
                        variant_id = detector if len(variants) == 1 else f"RACK-{int(rack_unit * 16)}/16"
                        variant_condition = condition
                        if scenario == SCENARIO_RACK_WINDOW:
                            variant_condition = (f"rack_window_{int(rack_unit * 16)}_16"
                                                 if detector == "RACK" else "xlp_control")
                        flow_id = (f"{scenario}-r{run:03d}-{variant_condition}-c{client + 1:02d}")
                        result = simulate_flow(
                            file_bytes=file_bytes,
                            files=args.files if scenario in {SCENARIO_MULTI_CLIENT_WAN,
                                                           SCENARIO_RACK_WINDOW} else 1,
                            detector=detector, loss_probability=flow_loss, ack_loss_probability=args.ack_loss,
                            bandwidth_mbps=flow_bandwidth, rtt_ms=flow_rtt_ms, seed=seed,
                            flow_id=f"{flow_id}-{variant_id}", rack_unit=rack_unit,
                            fack_threshold=args.fack_threshold,
                            reorder_probability=args.reorder_probability,
                            reorder_extra_ms=args.reorder_extra_ms, rtt_jitter_ms=2.0,
                            xlp_tree=tree,
                            capture_samples=args.include_samples or scenario == SCENARIO_LOSS_PROFILE,
                        )
                        fcts = result.file_fct_s
                        row = {
                            "scenario": scenario, "run": run, "seed": seed,
                            "flow_id": result.flow_id, "condition": variant_condition,
                            "detector": variant_id, "file_bytes": file_bytes,
                            "files": args.files if scenario in {SCENARIO_MULTI_CLIENT_WAN,
                                                               SCENARIO_RACK_WINDOW} else 1,
                            "bandwidth_mbps": flow_bandwidth, "rtt_ms": flow_rtt_ms,
                            "loss_probability": flow_loss, "duration_s": result.duration_s,
                            "delivered_bytes": result.delivered_bytes,
                            "goodput_mbps": result.goodput_mbps,
                            "download_kib_s": result.download_kib_s,
                            "mean_fct_s": sum(fcts) / len(fcts) if fcts else 0.0,
                            "p50_fct_s": sorted(fcts)[len(fcts) // 2] if fcts else 0.0,
                            "original_packets": result.original_packets,
                            "retransmitted_packets": result.retransmitted_packets,
                            "rto_retransmissions": result.rto_retransmissions,
                            "retransmission_ratio_pct": result.retransmission_ratio_pct,
                            "rto_triggered_files": result.rto_triggered_files,
                            "rto_file_ratio_pct": result.rto_file_ratio_pct,
                            "rto_packet_ratio_pct": result.rto_packet_ratio_pct,
                            "rto_retransmission_share_pct": result.rto_retransmission_share_pct,
                            "events_processed": result.events_processed,
                            "data_kind": "PACKET_SIMULATION",
                        }
                        flow_rows.append(row)
                        for file_index, fct in enumerate(fcts, start=1):
                            fct_rows.append({
                                "scenario": scenario, "run": run, "seed": seed,
                                "flow_id": result.flow_id, "condition": variant_condition,
                                "detector": variant_id, "file_bytes": file_bytes,
                                "file_index": file_index, "fct_s": fct,
                                "download_kib_s": file_bytes / max(fct, 1e-12) / 1024,
                                "data_kind": "PACKET_SIMULATION",
                            })
                        for sample in result.samples:
                            sample_rows.append({**sample, "condition": variant_condition, "seed": seed,
                                                "detector": variant_id,
                                                "data_kind": "PACKET_SIMULATION_EVALUATION"})
                        print(f"{scenario} {condition} {variant_id} {file_bytes} B: "
                              f"FCT={row['mean_fct_s']:.4f}s, goodput={row['goodput_mbps']:.3f} Mbps",
                              flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / f"flow_metrics_{args.scenario}.csv", FLOW_FIELDS, flow_rows)
    write_csv(args.output_dir / f"file_fct_{args.scenario}.csv", FCT_FIELDS, fct_rows)
    if args.include_samples or sample_rows:
        write_csv(args.output_dir.parent / "capture" / f"{args.scenario}_samples.csv", SAMPLE_FIELDS, sample_rows)
    (args.output_dir / f"run_metadata_{args.scenario}.json").write_text(json.dumps({
        "scenario": args.scenario, "runs": args.runs, "clients": args.clients,
        "files_per_flow": args.files, "base_seed": args.seed,
        "detectors": list(DETECTORS), "data_kind": "PACKET_SIMULATION",
        "model": args.model.resolve().relative_to(ROOT).as_posix()
                 if args.model.is_file() and args.model.resolve().is_relative_to(ROOT)
                 else (args.model.resolve().as_posix() if args.model.is_file() else "published XLP tree"),
        "fack_threshold": args.fack_threshold,
        "rack_unit": args.rack_unit,
        "reorder_probability": args.reorder_probability,
        "reorder_extra_ms": args.reorder_extra_ms,
        "ack_loss_probability": args.ack_loss,
    }, indent=2), encoding="utf-8")
    print(f"Saved {len(flow_rows)} flow rows and {len(fct_rows)} file FCT rows to {args.output_dir}")


if __name__ == "__main__":
    main()
