from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .tree import DecisionTree, classification_metrics, fit_tree, stratified_split

ROOT = Path(__file__).resolve().parents[1]


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def read_capture(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"flow_id", "gamma", "alpha", "lambda", "label"}
    if rows and not required.issubset(rows[0]):
        raise ValueError(f"Capture file must contain columns: {', '.join(sorted(required))}")
    normalized = []
    for row in rows:
        normalized.append({
            "flow_id": row["flow_id"],
            "gamma": float(row["gamma"]),
            "alpha": float(row["alpha"]),
            "lambda": float(row["lambda"]),
            "label": int(row["label"]),
        })
    return normalized


def train_from_capture(
    capture_path: Path,
    model_json: Path,
    model_csv: Path,
    metrics_path: Path,
    *,
    seed: int = 20261030,
    max_depth: int = 4,
    test_fraction: float = 0.30,
) -> dict[str, Any]:
    rows = read_capture(capture_path)
    if not rows:
        raise ValueError(f"No packet samples found in {capture_path}")


    positive_flows = {r["flow_id"] for r in rows if r["label"] == 1}
    filtered = [r for r in rows if r["flow_id"] in positive_flows]
    if len({r["label"] for r in filtered}) < 2:
        raise ValueError("Training requires both loss and non-loss labels; capture more diverse flows")

    train, test = stratified_split(filtered, test_fraction, seed)
    tree, importance = fit_tree(train, max_depth=max_depth, min_samples_leaf=4)
    predicted = [tree.predict_one(row) for row in test]
    metrics = classification_metrics([int(r["label"]) for r in test], predicted)
    def label_counts(items: list[dict[str, Any]]) -> dict[str, int]:
        return {str(label): sum(int(row["label"]) == label for row in items) for label in (0, 1)}

    model_json.parent.mkdir(parents=True, exist_ok=True)
    model_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write_json(model_json)
    tree.write_preorder_csv(model_csv)
    report: dict[str, Any] = {
        "data_kind": "PACKET_SIMULATION_TRAINING",
        "capture_input": _portable_path(capture_path),
        "rows_before_flow_filter": len(rows),
        "rows_after_flow_filter": len(filtered),
        "label_counts_after_flow_filter": label_counts(filtered),
        "flows_before_filter": len({r["flow_id"] for r in rows}),
        "flows_after_filter": len(positive_flows),
        "train_rows": len(train), "test_rows": len(test),
        "train_label_counts": label_counts(train),
        "test_label_counts": label_counts(test),
        "split": "stratified 70/30",
        "max_depth": max_depth,
        "label_method": "retransmitted packet without observed D-SACK (server-side proxy)",
        "metrics": metrics,
        "feature_importance": importance,
        "model_json": _portable_path(model_json),
        "model_preorder_csv": _portable_path(model_csv),
        "training_update_interval_hours": 2,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
