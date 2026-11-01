from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

from .loss_detection import DetectionFeatures, LossDetector, packet_label
from .tree import DecisionTree

MSS_BYTES = 1400


def _rand01(seed: int, seq: int, attempt: int, salt: int) -> float:
    """Stable counter-based random variate: the same packet sees the same path per algorithm."""
    x = (seed ^ (seq * 0x9E3779B1) ^ (attempt * 0x85EBCA77) ^ salt) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x / 4294967296.0


@dataclass
class PacketState:
    seq: int
    payload: int
    first_tx: float
    last_tx: float
    attempts: int = 1
    original_dropped: bool = False
    fast_retransmitted: bool = False
    rto_retransmitted: bool = False
    retransmitted_since_ack: bool = False
    dsack_seen: bool = False


@dataclass
class FlowResult:
    detector: str
    file_bytes: int
    files: int
    flow_id: str
    seed: int
    duration_s: float
    delivered_bytes: int
    original_packets: int
    retransmitted_packets: int
    rto_retransmissions: int
    rto_triggered_files: int
    file_fct_s: list[float] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    events_processed: int = 0
    max_rtt_sample_s: float = 0.0

    @property
    def goodput_mbps(self) -> float:
        return 8.0 * self.delivered_bytes / max(self.duration_s, 1e-12) / 1_000_000.0

    @property
    def download_kib_s(self) -> float:
        return self.delivered_bytes / max(self.duration_s, 1e-12) / 1024.0

    @property
    def retransmission_ratio_pct(self) -> float:
        return 100.0 * self.retransmitted_packets / max(self.original_packets, 1)

    @property
    def rto_file_ratio_pct(self) -> float:
        return 100.0 * self.rto_triggered_files / max(self.files, 1)

    @property
    def rto_packet_ratio_pct(self) -> float:
        return 100.0 * self.rto_retransmissions / max(self.original_packets, 1)

    @property
    def rto_retransmission_share_pct(self) -> float:
        return 100.0 * self.rto_retransmissions / max(self.retransmitted_packets, 1)


def simulate_flow(
    *,
    file_bytes: int,
    files: int,
    detector: str,
    loss_probability: float,
    bandwidth_mbps: float,
    rtt_ms: float,
    seed: int,
    flow_id: str = "0",
    mss_bytes: int = MSS_BYTES,
    fack_threshold: int = 3,
    rack_unit: float = 1.0,
    reorder_probability: float = 0.0,
    reorder_extra_ms: float = 12.0,
    rtt_jitter_ms: float = 0.0,
    ack_loss_probability: float | None = None,
    xlp_tree: DecisionTree | None = None,
    capture_samples: bool = False,
    max_events: int = 20_000_000,
) -> FlowResult:
    """Run a packet-level selective-ACK transport simulation over a lossy path.

    Network timing, serialization, packet/ACK loss, reordering, retransmission,
    congestion-window growth, RACK/FACK/XLP detection, and RTO backoff are all
    represented. This is an application-level transport model for experiments;
    the separate NS-3 scenario supplies the wireless topology.
    """
    if file_bytes <= 0 or files <= 0 or mss_bytes <= 0 or bandwidth_mbps <= 0:
        raise ValueError("file size, file count, MSS, and bandwidth must be positive")
    if not 0.0 <= loss_probability < 1.0 or not 0.0 <= reorder_probability <= 1.0:
        raise ValueError("loss and reorder probabilities must be in [0,1)")
    ack_loss_probability = loss_probability if ack_loss_probability is None else ack_loss_probability
    if not 0.0 <= ack_loss_probability < 1.0:
        raise ValueError("ACK loss probability must be in [0,1)")

    total_bytes = file_bytes * files
    total_packets = (total_bytes + mss_bytes - 1) // mss_bytes
    detector_obj = LossDetector(detector, fack_threshold, rack_unit, xlp_tree)
    rtt_s = max(0.001, rtt_ms / 1000.0)
    oneway_s = rtt_s / 2.0
    serialization_s = (mss_bytes + 60) * 8.0 / (bandwidth_mbps * 1_000_000.0)

    now = 0.0
    next_tx_time = 0.0
    next_seq = 0
    cumulative_ack = 0
    receiver_cumulative = 0
    receiver_latest = -1
    receiver_latest_tx = 0.0
    sender_latest = -1
    sender_latest_tx = 0.0
    sender_latest_rtt = rtt_s
    receiver_buffer: set[int] = set()
    outstanding: dict[int, PacketState] = {}
    history: dict[int, dict[str, Any]] = {}
    samples_by_seq: dict[int, dict[str, Any]] = {}
    rto_files: set[int] = set()
    event_heap: list[tuple[float, int, str, tuple[Any, ...]]] = []
    event_order = 0
    event_count = 0
    max_rtt_sample_s = 0.0
    delivered_bytes = 0
    original_packets = 0
    retransmitted_packets = 0
    rto_retransmissions = 0
    completed_file_fcts: list[float] = []
    current_file_start = 0.0
    cwnd = 10.0
    ssthresh = 1000.0
    recovery_point = -1
    in_fast_recovery = False
    srtt = rtt_s
    rttvar = rtt_s / 2.0
    min_rtt = rtt_s
    rack_reorder_window = max(0.001, min_rtt * rack_unit / 4.0)
    rack_fast_retransmitted: set[int] = set()
    rto_base = 1.0
    rto_backoff = 1.0
    timer_generation = 0
    timer_seq = -1
    timer_last_tx = -1.0

    def push(time_s: float, kind: str, *payload: Any) -> None:
        nonlocal event_order
        event_order += 1
        heapq.heappush(event_heap, (time_s, event_order, kind, payload))

    def payload_size(seq: int) -> int:
        offset = seq * mss_bytes
        return min(mss_bytes, total_bytes - offset)

    def schedule_data(seq: int, retransmission: bool, rto_triggered: bool) -> None:
        nonlocal next_tx_time, original_packets, retransmitted_packets, rto_retransmissions
        nonlocal timer_generation, timer_seq, timer_last_tx
        state = outstanding.get(seq)
        if state is None:
            return
        tx_time = max(now, next_tx_time)
        next_tx_time = tx_time + serialization_s
        attempt = state.attempts
        is_dropped = _rand01(seed, seq, attempt, 0xDADA1234) < loss_probability
        jitter = (_rand01(seed, seq, attempt, 0x13579BDF) * 2.0 - 1.0) * (rtt_jitter_ms / 1000.0)
        if _rand01(seed, seq, attempt, 0x2468ACE0) < reorder_probability:
            jitter += reorder_extra_ms / 1000.0
        arrival = max(tx_time + 0.0001, tx_time + oneway_s + jitter)
        history_row = None
        if capture_samples:
            history_row = history.setdefault(seq, {"attempts": 0, "original_dropped": False,
                                                   "dsack": False, "rto": 0, "fast": 0})
            history_row["attempts"] += 1
            if attempt == 1 and is_dropped:
                history_row["original_dropped"] = True
        if retransmission:
            retransmitted_packets += 1
            state.retransmitted_since_ack = True
            if rto_triggered:
                rto_retransmissions += 1
                if history_row is not None:
                    history_row["rto"] += 1
                file_index = min(files - 1, (seq * mss_bytes) // file_bytes)
                rto_files.add(file_index)
            else:
                if history_row is not None:
                    history_row["fast"] += 1
                if detector == "RACK":
                    rack_fast_retransmitted.add(seq)
        else:
            original_packets += 1
            state.first_tx = tx_time
        state.last_tx = tx_time
        state.attempts += int(retransmission)
        if not is_dropped:
            push(arrival, "data", seq, attempt, tx_time)
        if detector == "XLP" and not rto_triggered:
            probe_delay = max(0.001, srtt / 2.0)
            push(tx_time + probe_delay, "xlp_probe", seq, tx_time)
        if retransmission and seq == timer_seq:
            timer_generation += 1
            timer_last_tx = -1.0
        ensure_rto()

    def ensure_rto() -> None:
        nonlocal timer_generation, timer_seq, timer_last_tx
        if not outstanding:
            timer_seq = -1
            timer_last_tx = -1.0
            timer_generation += 1
            return
        oldest = min(outstanding)
        state = outstanding[oldest]
        if oldest == timer_seq and state.last_tx == timer_last_tx:
            return
        timer_seq = oldest
        timer_last_tx = state.last_tx
        timer_generation += 1
        deadline = state.last_tx + max(0.2, rto_base * rto_backoff)
        push(deadline, "rto", oldest, timer_generation)

    def fill_window() -> None:
        nonlocal next_seq
        limit = max(1, int(cwnd))
        sack_window_end = min(total_packets, cumulative_ack + 64)
        while next_seq < sack_window_end and len(outstanding) < limit:
            seq = next_seq
            next_seq += 1
            state = PacketState(seq, payload_size(seq), now, now)
            outstanding[seq] = state
            schedule_data(seq, False, False)

    def update_rtt(sample: float) -> None:
        nonlocal srtt, rttvar, min_rtt, rto_base, max_rtt_sample_s
        if sample <= 0:
            return
        max_rtt_sample_s = max(max_rtt_sample_s, sample)
        min_rtt = min(min_rtt, sample)
        rttvar = 0.75 * rttvar + 0.25 * abs(srtt - sample)
        srtt = 0.875 * srtt + 0.125 * sample
        rto_base = min(60.0, max(0.2, srtt + 4.0 * rttvar))

    fill_window()
    ensure_rto()

    while outstanding and event_heap:
        now, _, kind, args = heapq.heappop(event_heap)
        event_count += 1
        if event_count > max_events:
            raise RuntimeError(f"event limit exceeded for flow {flow_id}")

        if kind == "data":
            seq, attempt, tx_time = args
            duplicate = seq < receiver_cumulative or seq in receiver_buffer
            if duplicate:
                if seq in history and history[seq]["attempts"] > 1:
                    history[seq]["dsack"] = True
                if seq in outstanding:
                    outstanding[seq].dsack_seen = True
            else:
                receiver_buffer.add(seq)
                if seq >= receiver_latest:
                    receiver_latest = seq
                    receiver_latest_tx = tx_time
                while receiver_cumulative in receiver_buffer:
                    receiver_buffer.remove(receiver_cumulative)
                    receiver_cumulative += 1
            sacks = tuple(sorted(receiver_buffer)[:64])
            latest_tx = receiver_latest_tx
            ack_rtt = max(0.0, now - latest_tx)
            if _rand01(seed, seq, attempt, 0xA11CE001) >= ack_loss_probability:
                push(now + oneway_s, "ack", receiver_cumulative, sacks, receiver_latest,
                     latest_tx, ack_rtt, seq, duplicate)

        elif kind == "ack":
            ack_next, sacks, latest, latest_tx, latest_rtt, trigger_seq, dsack = args
            if detector == "RACK" and dsack and int(trigger_seq) in rack_fast_retransmitted:
                rack_reorder_window = min(srtt, rack_reorder_window + min_rtt * rack_unit / 4.0)
                rack_fast_retransmitted.discard(int(trigger_seq))
            latest_rtt = max(0.0, now - float(latest_tx))
            if int(latest) > sender_latest or (int(latest) == sender_latest and latest_tx >= sender_latest_tx):
                sender_latest = int(latest)
                sender_latest_tx = float(latest_tx)
                sender_latest_rtt = latest_rtt
            old_cum = cumulative_ack
            cumulative_ack = max(cumulative_ack, min(int(ack_next), total_packets))
            newly_acked: list[PacketState] = []
            newly_acked_seq: list[int] = []
            for seq in list(outstanding):
                if seq < cumulative_ack or seq in sacks:
                    state = outstanding.pop(seq)
                    newly_acked.append(state)
                    newly_acked_seq.append(seq)
                    delivered_bytes += state.payload
                    state.retransmitted_since_ack = False
                    if state.attempts == 1:
                        update_rtt(now - state.first_tx)
            if cumulative_ack > old_cum:
                rto_backoff = 1.0
                if in_fast_recovery and cumulative_ack > recovery_point:
                    cwnd = max(ssthresh, 2.0)
                    in_fast_recovery = False
            if newly_acked and not in_fast_recovery:
                for _ in newly_acked:
                    if cwnd < ssthresh:
                        cwnd += 1.0
                    else:
                        cwnd += 1.0 / max(cwnd, 1.0)

            contiguous_bytes = min(total_bytes, cumulative_ack * mss_bytes)
            while len(completed_file_fcts) < files and contiguous_bytes >= (len(completed_file_fcts) + 1) * file_bytes:
                completed_file_fcts.append(max(0.0, now - current_file_start))
                current_file_start = now
                cwnd = 10.0
                ssthresh = 1000.0
                in_fast_recovery = False

            if delivered_bytes >= total_bytes:
                break

            if latest >= 0 and outstanding:
                latest_state = outstanding.get(latest)
                latest_send = latest_state.last_tx if latest_state else latest_tx
                candidates: list[tuple[int, PacketState]] = []
                for seq, state in list(outstanding.items()):
                    if seq >= latest or state.retransmitted_since_ack or state.last_tx > now:
                        continue
                    features = DetectionFeatures(
                        gamma=(now - state.last_tx) / max(srtt, latest_rtt, 1e-6),
                        alpha=float(max(0, latest - seq)),
                        lambda_=rttvar * 1000.0,
                    )
                    sample_row = None
                    if capture_samples and seq not in samples_by_seq:
                        sample_row = {
                            "flow_id": flow_id, "seq": seq, **features.as_dict(),
                            "event_time_s": now, "latest_seq": latest,
                        }
                    sacked_higher = max(0, int(ack_next) - seq - 1)
                    sacked_higher += sum(1 for s in sacks if s > seq)
                    elapsed = now - state.last_tx
                    if detector_obj.is_lost(seq=seq, latest=latest,
                        higher_sacked=sacked_higher, elapsed_s=elapsed,
                        latest_send_s=latest_send, min_rtt_s=min_rtt, srtt_s=srtt,
                        candidate_send_s=state.last_tx,
                        rack_window_s=rack_reorder_window,
                        features=features):
                        if sample_row is not None:
                            sample_row["predicted_lost"] = 1
                        candidates.append((seq, state))
                    elif sample_row is not None:
                        sample_row["predicted_lost"] = 0
                    if sample_row is not None:
                        samples_by_seq[seq] = sample_row

                if candidates:
                    if not in_fast_recovery:
                        ssthresh = max(2.0, cwnd / 2.0)
                        cwnd = ssthresh
                        recovery_point = next_seq - 1
                        in_fast_recovery = True
                    for seq, _state in candidates:
                        schedule_data(seq, True, False)

            if not outstanding:
                if next_seq >= total_packets:
                    break
                fill_window()
                ensure_rto()
                continue
            ensure_rto()
            fill_window()
            ensure_rto()

        elif kind == "xlp_probe":
            seq, probe_send_time = args
            state = outstanding.get(seq)
            if state is None or state.last_tx != probe_send_time or state.retransmitted_since_ack:
                continue
            latest = max(sender_latest, -1)
            latest_rtt = sender_latest_rtt if sender_latest >= 0 else 0.0
            features = DetectionFeatures(
                gamma=(now - state.last_tx) / max(srtt, latest_rtt, 1e-6),
                alpha=float(max(0, latest - seq)),
                lambda_=rttvar * 1000.0,
            )
            if detector_obj.is_lost(
                seq=seq, latest=latest, higher_sacked=0,
                elapsed_s=now - state.last_tx, latest_send_s=sender_latest_tx,
                candidate_send_s=state.last_tx,
                rack_window_s=rack_reorder_window,
                min_rtt_s=min_rtt, srtt_s=srtt, features=features,
            ):
                if not in_fast_recovery:
                    ssthresh = max(2.0, cwnd / 2.0)
                    cwnd = ssthresh
                    recovery_point = next_seq - 1
                    in_fast_recovery = True
                schedule_data(seq, True, False)
            else:
                push(now + max(0.001, srtt / 2.0), "xlp_probe", seq, probe_send_time)

        elif kind == "rto":
            seq, generation = args
            if generation != timer_generation or seq not in outstanding or seq != min(outstanding):
                continue
            state = outstanding[seq]
            ssthresh = max(2.0, cwnd / 2.0)
            cwnd = 1.0
            in_fast_recovery = False
            rto_backoff = min(64.0, rto_backoff * 2.0)
            schedule_data(seq, True, True)
            ensure_rto()

    duration_s = now
    samples = []
    if capture_samples:
        for seq, sample in samples_by_seq.items():
            meta = history.get(seq, {})
            was_retransmitted = int(meta.get("attempts", 1)) > 1
            dsack_seen = bool(meta.get("dsack", False))
            sample.update({
                "attempts": meta.get("attempts", 1),
                "was_retransmitted": int(was_retransmitted),
                "dsack_seen": int(dsack_seen),
                "ground_truth_lost": int(meta.get("original_dropped", False)),
                "label": packet_label(was_retransmitted, dsack_seen),
                # Features stay at first observation; prediction records whether
                # the detector eventually made a fast-loss decision for the packet.
                "predicted_lost": int(meta.get("fast", 0) > 0),
            })
            samples.append(sample)

    return FlowResult(
        detector=detector, file_bytes=file_bytes, files=files, flow_id=flow_id, seed=seed,
        duration_s=duration_s, delivered_bytes=delivered_bytes,
        original_packets=original_packets, retransmitted_packets=retransmitted_packets,
        rto_retransmissions=rto_retransmissions, rto_triggered_files=len(rto_files),
        file_fct_s=completed_file_fcts, samples=samples, events_processed=event_count,
        max_rtt_sample_s=max_rtt_sample_s,
    )

