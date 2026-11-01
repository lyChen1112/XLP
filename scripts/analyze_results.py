#!/usr/bin/env python3
"""Summarize simulated flows, file FCTs, classifier scores, and experiment metrics."""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xlp_sim.tree import classification_metrics  # noqa: E402
from xlp_sim.scenarios import (SCENARIO_FILE_SIZE, SCENARIO_LOSS_PROFILE,
                               SCENARIO_MULTI_CLIENT_WAN, SCENARIO_RACK_WINDOW)  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--capture-dir", type=Path, default=ROOT / "data" / "capture")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    flow_paths = sorted(args.data_dir.glob("flow_metrics_*.csv"))
    fct_paths = sorted(args.data_dir.glob("file_fct_*.csv"))
    if not flow_paths and (args.data_dir / "flow_metrics.csv").exists():
        flow_paths = [args.data_dir / "flow_metrics.csv"]
    if not fct_paths and (args.data_dir / "file_fct.csv").exists():
        fct_paths = [args.data_dir / "file_fct.csv"]
    flows = [row for path in flow_paths for row in read_csv(path)]
    fcts = [row for path in fct_paths for row in read_csv(path)]
    for row in flows:
        if "rto_packet_ratio_pct" not in row:
            row["rto_packet_ratio_pct"] = str(
                100.0 * int(row.get("rto_retransmissions", 0)) / max(int(row.get("original_packets", 0)), 1))
        if "rto_retransmission_share_pct" not in row:
            row["rto_retransmission_share_pct"] = str(
                100.0 * int(row.get("rto_retransmissions", 0)) / max(int(row.get("retransmitted_packets", 0)), 1))
    if not flows:
        raise SystemExit("No flow metrics found; run scripts/run_simulation.py first")
    if any(row.get("data_kind") != "PACKET_SIMULATION" for row in flows):
        raise SystemExit("Flow input contains rows not marked PACKET_SIMULATION")

    by_case: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in flows:
        by_case[(row["scenario"], row["condition"], row["detector"])].append(row)
    aggregate_rows = []
    for (scenario, condition, detector), rows in sorted(by_case.items()):
        metrics = {}
        for key in ("goodput_mbps", "download_kib_s", "mean_fct_s", "p50_fct_s",
                    "retransmission_ratio_pct", "rto_file_ratio_pct",
                    "rto_packet_ratio_pct", "rto_retransmission_share_pct"):
            values = [float(r[key]) for r in rows]
            metrics[key] = statistics.mean(values)
        aggregate_rows.append({"scenario": scenario, "condition": condition,
                               "detector": detector, "flows": len(rows),
                               **metrics,
                               "data_kind": "PACKET_SIMULATION"})

    size_groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in fcts:
        size_groups[(row["scenario"], row["condition"], row["detector"], row["file_bytes"])].append(row)
    size_summaries = []
    for (scenario, condition, detector, size), rows in sorted(size_groups.items()):
        fct_values = [float(row["fct_s"]) for row in rows]
        download_values = [float(row["download_kib_s"]) for row in rows]
        size_summaries.append({
            "scenario": scenario, "condition": condition, "detector": detector,
            "file_bytes": int(size), "n": len(rows),
            "mean_fct_s": statistics.mean(fct_values),
            "p50_fct_s": sorted(fct_values)[len(fct_values) // 2],
            "mean_download_kib_s": statistics.mean(download_values),
            "p50_download_kib_s": sorted(download_values)[len(download_values) // 2],
            "data_kind": "PACKET_SIMULATION",
        })
    baseline_runs: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in flows:
        if row["scenario"] == SCENARIO_MULTI_CLIENT_WAN:
            baseline_runs[(row["run"], row["detector"])].append(row)
    baseline_rows = []
    for (run, detector), rows in sorted(baseline_runs.items()):
        delivered = sum(int(r["delivered_bytes"]) for r in rows)
        elapsed = max((float(r["duration_s"]) for r in rows), default=1e-9)
        originals = sum(int(r["original_packets"]) for r in rows)
        retransmitted = sum(int(r["retransmitted_packets"]) for r in rows)
        rto_files = sum(int(r["rto_triggered_files"]) for r in rows)
        rto_packets = sum(int(r["rto_retransmissions"]) for r in rows)
        requested = sum(int(r["files"]) for r in rows)
        metrics = {
            "aggregate_goodput_mbps": 8.0 * delivered / max(elapsed, 1e-9) / 1e6,
            "retransmission_ratio_pct": 100.0 * retransmitted / max(originals, 1),
            "rto_file_ratio_pct": 100.0 * rto_files / max(requested, 1),
            "rto_packet_ratio_pct": 100.0 * rto_packets / max(originals, 1),
            "rto_retransmission_share_pct": 100.0 * rto_packets / max(retransmitted, 1),
        }
        baseline_rows.append({"run": run, "detector": detector, **metrics,
                              "clients": len(rows), "data_kind": "PACKET_SIMULATION"})
    classifier_scores = []
    for path in sorted(args.capture_dir.glob("*_samples.csv")):
        samples = read_csv(path)
        source_kind = "NS3_SIMULATION" if path.name.startswith("ns3_") else "PACKET_SIMULATION"
        grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in samples:
            if row.get("predicted_lost", "") != "":
                grouped[(row.get("condition", "unknown"), row.get("detector", "unknown"))].append(row)
        for (condition, detector), rows in grouped.items():
            score = classification_metrics([int(r["label"]) for r in rows],
                                           [int(r["predicted_lost"]) for r in rows])
            classifier_scores.append({"source_file": path.name, "condition": condition,
                                      "detector": detector, **score,
                                      "samples": len(rows), "data_kind": source_kind})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    with (args.out_dir / "file_size_sweep_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["scenario", "condition", "detector", "file_bytes", "n", "mean_fct_s", "p50_fct_s",
                  "mean_download_kib_s", "p50_download_kib_s", "data_kind"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in size_summaries if row["scenario"] == SCENARIO_FILE_SIZE)
    if baseline_rows:
        with (args.out_dir / "multi_client_wan_per_run_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(baseline_rows[0]))
            writer.writeheader()
            writer.writerows(baseline_rows)
    if classifier_scores:
        classifier_fields = ["source_file", "condition", "detector", "precision", "recall", "f1",
                             "accuracy", "specificity", "balanced_accuracy", "tp", "fp", "fn", "tn",
                             "samples", "data_kind"]
        with (args.out_dir / "classifier_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=classifier_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(classifier_scores)
    if classifier_scores:
        profile_rows = []
        cond_order = ["good", "median", "poor", "mixture"]
        for item in classifier_scores:
            if item["source_file"] != f"{SCENARIO_LOSS_PROFILE}_samples.csv":
                continue
            profile_rows.append({"condition": item["condition"], "detector": item["detector"],
                                 "precision_pct": 100 * item["precision"],
                                 "recall_pct": 100 * item["recall"], "samples": item["samples"],
                                 "data_kind": "PACKET_SIMULATION"})
        if profile_rows:
            with (args.out_dir / "loss_profile_sweep_classifier_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(profile_rows[0]))
                writer.writeheader()
                writer.writerows(profile_rows)
        ns3_profile_rows = []
        for item in classifier_scores:
            if item["data_kind"] != "NS3_SIMULATION" or item["condition"] not in cond_order:
                continue
            ns3_profile_rows.append({"condition": item["condition"], "detector": item["detector"],
                                     "precision_pct": 100 * item["precision"],
                                     "recall_pct": 100 * item["recall"], "samples": item["samples"],
                                     "data_kind": "NS3_SIMULATION"})
        if ns3_profile_rows:
            with (args.out_dir / "ns3_loss_profile_sweep_classifier_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(ns3_profile_rows[0]))
                writer.writeheader()
                writer.writerows(ns3_profile_rows)
    rack_window_rows = [r for r in flows if r["scenario"] == SCENARIO_RACK_WINDOW]
    if rack_window_rows:
        rack_values: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in rack_window_rows:
            rack_values[(row["condition"], row["detector"])].append(float(row["goodput_mbps"]) * 1000)
        with (args.out_dir / "rack_window_sweep_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["scenario", "condition", "detector", "samples", "mean_goodput_kbps", "data_kind"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for (condition, detector), values in sorted(rack_values.items()):
                writer.writerow({"scenario": SCENARIO_RACK_WINDOW, "condition": condition,
                                 "detector": detector, "samples": len(values),
                                 "mean_goodput_kbps": statistics.mean(values),
                                 "data_kind": "PACKET_SIMULATION"})

    ns3_flow_paths = sorted(args.data_dir.glob("ns3_flow_metrics_*.csv"))
    ns3_fct_paths = sorted(args.data_dir.glob("ns3_file_fct_*.csv"))
    ns3_flows = [row for path in ns3_flow_paths for row in read_csv(path)]
    ns3_fcts = [row for path in ns3_fct_paths for row in read_csv(path)]
    if ns3_flows:
        if any(r.get("data_kind") != "NS3_SIMULATION" for r in ns3_flows):
            raise SystemExit("NS-3 flow input contains rows not marked NS3_SIMULATION")
        ns3_runs: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for row in ns3_flows:
            ns3_runs[(row.get("scenario", "unknown"), row["run"], row["detector"])].append(row)
        per_run = []
        for (scenario, run, detector), rows in sorted(ns3_runs.items()):
            delivered = sum(int(r["delivered_bytes"]) for r in rows)
            elapsed = max((float(r["duration_s"]) for r in rows), default=1e-9)
            originals = sum(int(r["original_packets"]) for r in rows)
            retrans = sum(int(r["retransmitted_packets"]) for r in rows)
            rto_files = sum(int(r["rto_triggered_files"]) for r in rows)
            rto_packets = sum(int(r["rto_retransmissions"]) for r in rows)
            requested = sum(int(r.get("files", "1")) for r in rows)
            metrics = {"aggregate_goodput_mbps": 8.0 * delivered / max(elapsed, 1e-9) / 1e6,
                       "retransmission_ratio_pct": 100 * retrans / max(originals, 1),
                       "rto_file_ratio_pct": 100 * rto_files / max(requested, 1),
                       "rto_packet_ratio_pct": 100 * rto_packets / max(originals, 1),
                       "rto_retransmission_share_pct": 100 * rto_packets / max(retrans, 1)}
            per_run.append({"scenario": scenario, "run": run, "detector": detector,
                            "clients": len(rows), **metrics, "data_kind": "NS3_SIMULATION"})
        with (args.out_dir / "ns3_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(per_run[0]))
            writer.writeheader()
            writer.writerows(per_run)
        if ns3_fcts:
            size_data: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
            for row in ns3_fcts:
                size_data[(row.get("scenario", "unknown"), row.get("condition", "baseline"),
                           row["variant"], row["file_bytes"])].append(row)
            with (args.out_dir / "ns3_file_fct_summary.csv").open("w", newline="", encoding="utf-8") as stream:
                fields = ["scenario", "condition", "detector", "file_bytes", "requests",
                          "mean_fct_s", "p50_fct_s", "mean_download_kib_s", "p50_download_kib_s",
                          "data_kind"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for (scenario, condition, detector, size), rows in sorted(size_data.items()):
                    fct_values = [float(row["fct_s"]) for row in rows]
                    download_values = [float(row["download_kib_s"]) for row in rows]
                    writer.writerow({"scenario": scenario, "condition": condition,
                                     "detector": detector, "file_bytes": size, "requests": len(rows),
                                     "mean_fct_s": statistics.mean(fct_values),
                                     "p50_fct_s": sorted(fct_values)[len(fct_values) // 2],
                                     "mean_download_kib_s": statistics.mean(download_values),
                                     "p50_download_kib_s": sorted(download_values)[len(download_values) // 2],
                                     "data_kind": "NS3_SIMULATION"})
    print(f"Wrote CSV result tables to {args.out_dir} ({len(flows)} flow rows, "
          f"{len(fcts)} file-request rows, {len(classifier_scores)} classifier groups, "
          f"{len(ns3_flows)} NS-3 flow rows)")


if __name__ == "__main__":
    main()
