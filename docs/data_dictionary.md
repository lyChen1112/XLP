# Data dictionary

- `goodput_mbps`: acknowledged application payload divided by flow duration.
- `download_kib_s`: acknowledged payload per second in KiB/s.
- `mean_fct_s`, `p50_fct_s`: per-request completion times in that flow.
- `retransmission_ratio_pct`: retransmitted data packets divided by original data packets.
- `rto_file_ratio_pct`: files with one or more RTO-triggered retransmissions divided by requested files.
- `rto_packet_ratio_pct`: RTO-triggered retransmission packets divided by original data packets.
- `rto_retransmission_share_pct`: RTO-triggered retransmission packets divided by all retransmitted packets.
- `data_kind`: source identifier; Python outputs use `PACKET_SIMULATION`, NS-3 outputs use `NS3_SIMULATION`.
