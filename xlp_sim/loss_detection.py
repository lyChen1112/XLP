from __future__ import annotations

from dataclasses import dataclass

from .tree import DecisionTree, published_xlp_tree


@dataclass(frozen=True)
class DetectionFeatures:
    gamma: float
    alpha: float
    lambda_: float

    def as_dict(self) -> dict[str, float]:
        return {"gamma": self.gamma, "alpha": self.alpha, "lambda": self.lambda_}


class LossDetector:
    """FACK, RACK, or DT-based XLP decision logic."""

    def __init__(self, name: str, fack_threshold: int = 3,
                 rack_unit: float = 1.0, xlp_tree: DecisionTree | None = None):
        if name not in {"FACK", "RACK", "XLP"}:
            raise ValueError(f"Unsupported detector: {name}")
        self.name = name
        self.fack_threshold = fack_threshold
        self.rack_unit = rack_unit
        self.xlp_tree = xlp_tree or published_xlp_tree()

    def is_lost(self, *, seq: int, latest: int, higher_sacked: int,
                elapsed_s: float, latest_send_s: float | None,
                candidate_send_s: float,
                rack_window_s: float | None,
                min_rtt_s: float, srtt_s: float, features: DetectionFeatures) -> bool:
        if self.name == "FACK":
            return higher_sacked >= self.fack_threshold
        if self.name == "RACK":
            if latest <= seq or latest_send_s is None or latest_send_s <= candidate_send_s:
                return False
            threshold = max(0.001, rack_window_s if rack_window_s is not None
                            else min_rtt_s * self.rack_unit / 4.0)
            return elapsed_s >= threshold
        return bool(self.xlp_tree.predict_one(features.as_dict()))


def packet_label(was_retransmitted: bool, dsack_seen: bool) -> int:
    """Paper's sender-side approximation: retransmit + no D-SACK means lost."""
    return int(was_retransmitted and not dsack_seen)

