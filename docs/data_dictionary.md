# Data dictionary

## Generated flow metrics

`data/raw/flow_metrics_<scenario>.csv` contains one row per simulated client/transport run.

- `goodput_mbps`: acknowledged application payload divided by flow duration.
- `download_kib_s`: acknowledged payload per second in KiB/s.
- `mean_fct_s`, `p50_fct_s`: per-request completion times in that flow.
- `retransmission_ratio_pct`: retransmitted data packets divided by original data packets.
- `rto_file_ratio_pct`: files with one or more RTO-triggered retransmissions divided by requested files.
- `rto_packet_ratio_pct`: RTO-triggered retransmission packets divided by original data packets.
- `rto_retransmission_share_pct`: RTO-triggered retransmission packets divided by all retransmitted packets.
- `data_kind`: source identifier; Python outputs use `PACKET_SIMULATION`, NS-3 outputs use `NS3_SIMULATION`.

`data/raw/file_fct_<scenario>.csv` has one row per completed request. Its `download_kib_s` is file bytes divided by FCT. `data/capture/*_samples.csv` contains first-observation feature values, the final retransmission/D-SACK proxy label, and whether the selected detector eventually marked the packet for fast retransmission. The label is a sender-side proxy, not receiver ground truth.

The `file_size_sweep` conditions are `request_100kb`, `request_500kb`, and `request_27mb`; RACK reordering conditions use `rack_window_<n>_16`, with `xlp_control` for the XLP comparison.

`results/file_size_sweep_summary.csv` aggregates mean/median FCT and download rate by request size and detector. 
