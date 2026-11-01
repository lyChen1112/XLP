from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

FEATURES = ("gamma", "alpha", "lambda")
FEATURE_IDS = {name: index + 1 for index, name in enumerate(FEATURES)}


@dataclass
class TreeNode:
    feature: str | None = None
    threshold: float = 0.0
    left: int = -1
    right: int = -1
    label: int | None = None


class DecisionTree:
    """Small CART classifier with an array-encoded, iterative inference path."""

    def __init__(self, nodes: list[TreeNode], feature_names: Iterable[str] = FEATURES):
        if not nodes:
            raise ValueError("Decision tree must contain at least one node")
        self.nodes = nodes
        self.feature_names = tuple(feature_names)
        self._validate()

    def _validate(self) -> None:
        for i, node in enumerate(self.nodes):
            if node.label is not None:
                if node.label not in (0, 1):
                    raise ValueError(f"Invalid leaf label at node {i}")
                continue
            if node.feature not in self.feature_names:
                raise ValueError(f"Unknown feature at node {i}: {node.feature}")
            if not (0 <= node.left < len(self.nodes) and 0 <= node.right < len(self.nodes)):
                raise ValueError(f"Invalid child index at node {i}")

    def predict_one(self, features: dict[str, float]) -> int:
        index = 0
        while True:
            node = self.nodes[index]
            if node.label is not None:
                return node.label
            value = float(features.get(node.feature or "", 0.0))
            index = node.left if value <= node.threshold else node.right

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "feature_names": list(self.feature_names),
            "nodes": [
                {"feature": n.feature, "threshold": n.threshold,
                 "left": n.left, "right": n.right, "label": n.label}
                for n in self.nodes
            ],
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def write_preorder_csv(self, path: Path) -> None:
        """Export feature IDs and child indices for a compact online interpreter."""
        import csv

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("node", "kind", "feature_id", "threshold", "left", "right", "label"))
            for index, node in enumerate(self.nodes):
                if node.label is not None:
                    writer.writerow((index, "leaf", 0, "", -1, -1, node.label))
                else:
                    writer.writerow((index, "split", FEATURE_IDS[node.feature or "gamma"],
                                     f"{node.threshold:.10g}", node.left, node.right, ""))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DecisionTree":
        if value.get("schema_version") != 1:
            raise ValueError("Unsupported decision-tree schema")
        return cls([TreeNode(**node) for node in value["nodes"]], value["feature_names"])

    @classmethod
    def read_json(cls, path: Path) -> "DecisionTree":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def published_xlp_tree() -> DecisionTree:
    """Published XLP decision-tree structure; source mapping is in docs/implementation.md."""
    return DecisionTree([
        TreeNode("gamma", 2.4629, 1, 6),
        TreeNode("alpha", 4.0, 2, 3),
        TreeNode(label=0),
        TreeNode("lambda", 1.0, 4, 5),
        TreeNode(label=0),
        TreeNode(label=1),
        TreeNode("gamma", 3.8662, 7, 10),
        TreeNode("alpha", 15.0, 8, 9),
        TreeNode(label=0),
        TreeNode(label=1),
        TreeNode(label=1),
    ])


def _gini(labels: list[int], class_weight: dict[int, float]) -> float:
    if not labels:
        return 0.0
    weight0 = sum(class_weight.get(y, 1.0) for y in labels if y == 0)
    weight1 = sum(class_weight.get(y, 1.0) for y in labels if y == 1)
    total = weight0 + weight1
    if total <= 0:
        return 0.0
    p0, p1 = weight0 / total, weight1 / total
    return 1.0 - p0 * p0 - p1 * p1


def fit_tree(
    rows: list[dict[str, Any]],
    max_depth: int = 4,
    min_samples_leaf: int = 8,
    max_thresholds: int = 64,
    class_weight: dict[int, float] | None = None,
) -> tuple[DecisionTree, dict[str, float]]:
    """Fit a deterministic CART tree and return its normalized feature importance."""
    if not rows:
        raise ValueError("Training set is empty")
    weights = class_weight or {0: 1.0, 1: 1.0}
    y = [int(row["label"]) for row in rows]
    if len(set(y)) < 2:
        return DecisionTree([TreeNode(label=y[0])]), {name: 0.0 for name in FEATURES}

    nodes: list[TreeNode] = []
    importance = {name: 0.0 for name in FEATURES}

    def build(indices: list[int], depth: int) -> int:
        labels = [y[i] for i in indices]
        positive_weight = sum(weights.get(y[i], 1.0) for i in indices if y[i] == 1)
        negative_weight = sum(weights.get(y[i], 1.0) for i in indices if y[i] == 0)
        prediction = int(positive_weight > negative_weight)
        node_index = len(nodes)
        nodes.append(TreeNode(label=prediction))
        parent_impurity = _gini(labels, weights)
        if depth >= max_depth or len(indices) < 2 * min_samples_leaf or parent_impurity <= 1e-12:
            return node_index

        best: tuple[float, str, float, list[int], list[int]] | None = None
        n = len(indices)
        for feature in FEATURES:
            ordered = sorted((float(rows[i].get(feature, 0.0)), y[i], i) for i in indices)
            cuts = [j for j in range(min_samples_leaf, n - min_samples_leaf + 1)
                    if ordered[j - 1][0] < ordered[j][0]]
            if not cuts:
                continue
            if len(cuts) > max_thresholds:
                picked = {round(k * (len(cuts) - 1) / (max_thresholds - 1))
                          for k in range(max_thresholds)} if max_thresholds > 1 else {len(cuts) // 2}
                cuts = [cuts[j] for j in sorted(picked)]
            for cut in cuts:
                left_idx = [item[2] for item in ordered[:cut]]
                right_idx = [item[2] for item in ordered[cut:]]
                left_labels = [y[i] for i in left_idx]
                right_labels = [y[i] for i in right_idx]
                gain = parent_impurity - (
                    len(left_idx) / n * _gini(left_labels, weights)
                    + len(right_idx) / n * _gini(right_labels, weights)
                )
                threshold = (ordered[cut - 1][0] + ordered[cut][0]) / 2.0
                candidate = (gain, feature, threshold, left_idx, right_idx)
                if best is None or candidate[:3] > best[:3]:
                    best = candidate

        if best is None or best[0] <= 1e-10:
            return node_index
        gain, feature, threshold, left_idx, right_idx = best
        nodes[node_index] = TreeNode(feature=feature, threshold=threshold)
        importance[feature] += gain * len(indices)
        left_node = build(left_idx, depth + 1)
        right_node = build(right_idx, depth + 1)
        nodes[node_index].left = left_node
        nodes[node_index].right = right_node
        return node_index

    build(list(range(len(rows))), 0)
    total_importance = sum(importance.values())
    if total_importance:
        importance = {key: value / total_importance for key, value in importance.items()}
    return DecisionTree(nodes), importance


def stratified_split(rows: list[dict[str, Any]], test_fraction: float = 0.30,
                     seed: int = 20261030) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import random

    rng = random.Random(seed)
    groups: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in rows:
        groups[int(row["label"])].append(row)
    train, test = [], []
    for label in (0, 1):
        items = groups[label]
        rng.shuffle(items)
        cut = min(max(1, round(len(items) * test_fraction)), max(0, len(items) - 1)) if items else 0
        test.extend(items[:cut])
        train.extend(items[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def classification_metrics(actual: list[int], predicted: list[int]) -> dict[str, float | int]:
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

