# Implementation notes

## NS-3 experiment

`ns3/scratch/xlp-wan-scenario.cc` models the topology: a wired server-to-AP connection, Wi-Fi AP, three mobile clients, random packet errors on the wired segment, and a 512 KiB AP queue. Client mobility uses a random walk in an approximately 450 m² square. The sender implements selective acknowledgements, a Reno-like congestion window, FACK/RACK/XLP loss decisions, retransmission, and RTO backoff. The workload parameters accept per-client file size and request count;.

The FACK threshold, several RACK timing parameters, the trained XLP model file, the loss direction, or the Wi-Fi PHY details. Defaults for these are recorded in `config.json`. Random loss is applied to server-to-AP data packets by default; ACK-path loss can be enabled in the Python model with `--ack-loss`. NS-3 code uses a reliable-UDP application transport so the three detection rules can be compared in a single simulation. It is not a Linux TCP implementation. The XLP sender checks the decision tree on ACKs and schedules repeated probes for outstanding packets when ACK feedback stops. 

## Python modules

- `transport.py` is an event-driven packet model with independent data and ACK loss, selective ACK state, reordering, fast retransmit, congestion-window response, RTT estimation and RTO backoff.
- `loss_detection.py` implements FACK's SACK-gap threshold, a RACK reordering window, and XLP decision-tree inference.
- `tree.py` supplies an iterative depth-limited CART classifier, a 70/30 stratified split, metrics, and pre-order model export.
- `training.py` filters simulated flows without positive loss labels and trains from server-side retransmission/D-SACK proxy labels, as described in the paper.
- `scripts/capture_training_data.py` creates packet samples from parameterized good/median/poor profiles. `scripts/label_samples.py` applies the retransmission/D-SACK proxy, and `scripts/train_model.py` trains and exports the model. `scripts/run_offline_cycle.py` runs those steps as a simulated two-hour update cycle. These are simulation inputs derived from profile averages.

Both simulation paths are packet simulations. The Python event model is intended for fast training/workload sweeps. The C++ scenario provides the NS-3 wireless topology. The NS-3 runner uses one client for loss-profile and reordering-window runs, and three for multi-client WAN and file-size runs; mixture profiles are sampled for each one-client profile run. The stop time defaults to 30,000 simulated seconds so the 100 × 10 MB multi-client workload can finish. It stops with an error if any transfer remains incomplete. The paths share the detector definitions and exported features, but their raw outputs are tagged separately by `data_kind`.

## File-size requests

The Python workload command produces 100 KB, 500 KB, and 27 MB downloads and records per-request FCT and application goodput. Those sizes are simulation workloads. 