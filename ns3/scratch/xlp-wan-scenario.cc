// Application-level loss-detection simulation for ns-3.46.1.
//
// The/ network (Wi-Fi, queueing, wired random loss, mobility) is simulated by ns-3;
// the transport window, retransmission, RTO, and loss-detection rules are here.
// It is not a drop-in Linux TCP implementation.

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace ns3;

namespace {

constexpr uint16_t kClientPort = 6000;
constexpr uint16_t kServerBasePort = 9000;
constexpr uint32_t kMssBytes = 1400;
constexpr uint32_t kAckMaskBits = 64;
uint32_t g_remainingSenders = 0;

class LossHeader : public Header {
public:
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("LossHeader")
        .SetParent<Header>()
        .AddConstructor<LossHeader>();
    return tid;
  }
  TypeId GetInstanceTypeId() const override { return GetTypeId(); }
  uint32_t GetSerializedSize() const override { return 26; }
  void Serialize(Buffer::Iterator i) const override {
    i.WriteU8(m_type);
    i.WriteHtonU32(m_flow);
    i.WriteHtonU32(m_seq);
    i.WriteHtonU32(m_ackNext);
    i.WriteHtonU32(m_latest);
    i.WriteHtonU32(static_cast<uint32_t>(m_sack & 0xffffffffULL));
    i.WriteHtonU32(static_cast<uint32_t>(m_sack >> 32));
    i.WriteU8(m_dsack ? 1 : 0);
  }
  uint32_t Deserialize(Buffer::Iterator i) override {
    m_type = i.ReadU8();
    m_flow = i.ReadNtohU32();
    m_seq = i.ReadNtohU32();
    m_ackNext = i.ReadNtohU32();
    m_latest = i.ReadNtohU32();
    const uint64_t lo = i.ReadNtohU32();
    const uint64_t hi = i.ReadNtohU32();
    m_sack = lo | (hi << 32);
    m_dsack = i.ReadU8() != 0;
    return GetSerializedSize();
  }
  void Print(std::ostream &os) const override {
    os << "type=" << unsigned(m_type) << " flow=" << m_flow << " seq=" << m_seq
       << " ackNext=" << m_ackNext << " latest=" << m_latest;
  }
  void SetData(uint32_t flow, uint32_t seq) {
    m_type = 0; m_flow = flow; m_seq = seq; m_dsack = false; m_sack = 0;
  }
  void SetAck(uint32_t flow, uint32_t ackNext, uint32_t latest, uint64_t sack,
              bool dsack, uint32_t duplicateSeq) {
    m_type = 1; m_flow = flow; m_ackNext = ackNext; m_latest = latest; m_sack = sack;
    m_dsack = dsack; m_seq = duplicateSeq;
  }
  uint8_t Type() const { return m_type; }
  uint32_t Flow() const { return m_flow; }
  uint32_t Seq() const { return m_seq; }
  uint32_t AckNext() const { return m_ackNext; }
  uint32_t Latest() const { return m_latest; }
  uint64_t Sack() const { return m_sack; }
  bool Dsack() const { return m_dsack; }

private:
  uint8_t m_type{0};
  uint32_t m_flow{0};
  uint32_t m_seq{0};
  uint32_t m_ackNext{0};
  uint32_t m_latest{0};
  uint64_t m_sack{0};
  bool m_dsack{false};
};

NS_OBJECT_ENSURE_REGISTERED(LossHeader);

struct PacketState {
  Time firstTx{Seconds(0)};
  Time lastTx{Seconds(0)};
  uint32_t payloadBytes{0};
  uint32_t attempts{0};
  bool sent{false};
  bool acked{false};
  bool fastLost{false};
  bool dsackSeen{false};
};

struct DecisionNode {
  int feature{0};
  double threshold{0.0};
  int left{-1};
  int right{-1};
  int label{-1};
};

struct TrainingSample {
  uint32_t seq{0};
  uint32_t latest{0};
  double gamma{0.0};
  double alpha{0.0};
  double lambda{0.0};
  double eventTime{0.0};
  int predicted{0};
};

std::vector<DecisionNode> LoadDecisionTree(const std::string &path) {
  std::vector<DecisionNode> nodes;
  if (path.empty()) return nodes;
  std::ifstream input(path);
  NS_ABORT_MSG_IF(!input.is_open(), "Cannot open XLP model CSV: " << path);
  std::string line;
  std::getline(input, line); // header
  while (std::getline(input, line)) {
    if (line.empty()) continue;
    std::stringstream parser(line);
    std::string cell;
    std::vector<std::string> cols;
    while (std::getline(parser, cell, ',')) cols.push_back(cell);
    if (!line.empty() && line.back() == ',') cols.emplace_back();
    NS_ABORT_MSG_IF(cols.size() < 7, "Invalid XLP model row: " << line);
    DecisionNode node;
    node.feature = std::stoi(cols[2]);
    node.threshold = cols[3].empty() ? 0.0 : std::stod(cols[3]);
    node.left = std::stoi(cols[4]);
    node.right = std::stoi(cols[5]);
    node.label = cols[6].empty() ? -1 : std::stoi(cols[6]);
    nodes.push_back(node);
  }
  NS_ABORT_MSG_IF(nodes.empty(), "XLP model contains no nodes: " << path);
  for (const auto &node : nodes) {
    if (node.label >= 0) continue;
    NS_ABORT_MSG_IF(node.feature < 1 || node.feature > 3 || node.left < 0 || node.right < 0 ||
                    static_cast<size_t>(node.left) >= nodes.size() ||
                    static_cast<size_t>(node.right) >= nodes.size(),
                    "Invalid child/feature index in XLP model: " << path);
  }
  return nodes;
}

class ReliableReceiver : public Application {
public:
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("ReliableReceiver")
        .SetParent<Application>()
        .AddConstructor<ReliableReceiver>();
    return tid;
  }
  void Setup(uint32_t flow, Ipv4Address server, uint16_t serverPort,
             uint64_t totalBytes, uint32_t mss) {
    m_flow = flow;
    m_server = InetSocketAddress(server, serverPort);
    m_totalBytes = totalBytes;
    m_mss = mss;
    m_totalPackets = static_cast<uint32_t>((totalBytes + mss - 1) / mss);
  }

private:
  void StartApplication() override {
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), kClientPort));
    m_socket->SetRecvCallback(MakeCallback(&ReliableReceiver::HandleRead, this));
  }
  void StopApplication() override {
    if (m_socket) {
      m_socket->Close();
      m_socket = nullptr;
    }
  }
  void HandleRead(Ptr<Socket> socket) {
    Address from;
    Ptr<Packet> packet;
    while ((packet = socket->RecvFrom(from))) {
      LossHeader h;
      if (packet->RemoveHeader(h) == 0 || h.Type() != 0 || h.Flow() != m_flow) continue;
      const uint32_t seq = h.Seq();
      bool dsack = false;
      if (seq >= m_next && seq < m_totalPackets) {
        const bool inserted = m_received.insert(seq).second;
        dsack = !inserted;
        if (inserted) {
          m_latest = std::max(m_latest, seq);
          while (m_received.erase(m_next) != 0) ++m_next;
        }
      } else if (seq < m_next) {
        dsack = true;
      }
      uint64_t sack = 0;
      for (uint32_t bit = 0; bit < kAckMaskBits; ++bit) {
        if (m_received.find(m_next + bit) != m_received.end()) sack |= (1ULL << bit);
      }
      LossHeader ack;
      ack.SetAck(m_flow, m_next, m_latest, sack, dsack, seq);
      Ptr<Packet> response = Create<Packet>();
      response->AddHeader(ack);
      m_socket->SendTo(response, 0, m_server);
    }
  }

  Ptr<Socket> m_socket;
  Address m_server;
  std::set<uint32_t> m_received;
  uint32_t m_flow{0}, m_mss{0}, m_totalPackets{0}, m_next{0}, m_latest{0};
  uint64_t m_totalBytes{0};
};
NS_OBJECT_ENSURE_REGISTERED(ReliableReceiver);

class ReliableSender : public Application {
public:
  static TypeId GetTypeId() {
    static TypeId tid = TypeId("ReliableSender")
        .SetParent<Application>()
        .AddConstructor<ReliableSender>();
    return tid;
  }
  void Setup(uint32_t flow, Ipv4Address client, uint16_t clientPort,
             uint16_t localPort, std::string variant, uint64_t totalBytes,
             uint64_t fileBytes, uint32_t filesPerClient, uint32_t mss,
             double accessMbps, uint32_t fackThreshold, double rackReorderFactor,
             double xlpVarianceScale, std::string fctCsv, std::string samplesCsv,
             std::vector<DecisionNode> xlpTree, bool captureSamples,
             uint64_t seed, double wiredLoss, double stopAt) {
    m_flow = flow;
    m_peer = InetSocketAddress(client, clientPort);
    m_localPort = localPort;
    m_variant = std::move(variant);
    m_totalBytes = totalBytes;
    m_fileBytes = fileBytes;
    m_filesPerClient = filesPerClient;
    m_mss = mss;
    m_rateBps = accessMbps * 1e6;
    m_fackThreshold = fackThreshold;
    m_rackReorderFactor = rackReorderFactor;
    m_xlpVarianceScale = xlpVarianceScale;
    m_fctCsv = std::move(fctCsv);
    m_samplesCsv = std::move(samplesCsv);
    m_xlpTree = std::move(xlpTree);
    m_captureSamples = captureSamples;
    m_seed = seed;
    m_wiredLoss = wiredLoss;
    m_stopAt = stopAt;
    m_totalPackets = static_cast<uint32_t>((totalBytes + mss - 1) / mss);
    m_state.resize(m_totalPackets);
    m_rtoByFile.assign(filesPerClient, false);
  }

  void WriteRow(std::ofstream &out) const {
    const double now = Simulator::Now().GetSeconds();
    const double end = m_done ? m_doneAt.GetSeconds() : std::min(now, m_stopAt);
    const double elapsed = std::max(1e-9, end - m_start.GetSeconds());
    const double delivered = static_cast<double>(m_ackedBytes);
    const double goodput = 8.0 * delivered / elapsed / 1e6;
    const double retransRatio = m_originalPackets ? 100.0 * m_retransPackets / m_originalPackets : 0.0;
    const double rtoPacketRatio = m_originalPackets ? 100.0 * m_rtoPackets / m_originalPackets : 0.0;
    const double rtoRetransmissionShare = m_retransPackets ? 100.0 * m_rtoPackets / m_retransPackets : 0.0;
    const uint64_t rtoFiles = std::count(m_rtoByFile.begin(), m_rtoByFile.end(), true);
    const double rtoRatio = m_filesPerClient ? 100.0 * rtoFiles / m_filesPerClient : 0.0;
    out << m_seed << ',' << m_flow << ',' << m_variant << ',' << m_wiredLoss << ','
        << m_start.GetSeconds() << ',' << now << ','
        << m_totalBytes << ',' << m_ackedBytes << ',' << elapsed << ',' << goodput << ','
        << m_originalPackets << ',' << m_retransPackets << ',' << m_rtoPackets << ','
        << retransRatio << ',' << rtoRatio << ',' << rtoPacketRatio << ','
        << rtoRetransmissionShare << ',' << rtoFiles << ',' << (m_done ? 1 : 0) << ','
        << MeanFileFct() << ',' << MedianFileFct() << '\n';
  }
  void WriteFileFcts(std::ofstream &out) const {
    for (size_t i = 0; i < m_fileFcts.size(); ++i) {
      const double fct = m_fileFcts[i];
      out << m_seed << ',' << m_flow << ',' << m_variant << ',' << m_fileBytes << ','
          << i + 1 << ',' << fct << ',' << (m_fileBytes / std::max(fct, 1e-12) / 1024.0) << '\n';
    }
  }
  void WriteSamples(std::ofstream &out) const {
    for (const auto &sample : m_samples) {
      const PacketState &packet = m_state[sample.seq];
      const bool retransmitted = packet.attempts > 1;
      const int label = retransmitted && !packet.dsackSeen ? 1 : 0;
      out << m_seed << ',' << m_flow << ',' << m_variant << ',' << sample.seq << ','
          << sample.latest << ',' << sample.gamma << ',' << sample.alpha << ',' << sample.lambda << ','
          << sample.eventTime << ',' << packet.attempts << ',' << (retransmitted ? 1 : 0) << ','
          << (packet.dsackSeen ? 1 : 0) << ',' << label << ',' << (packet.fastLost ? 1 : 0) << '\n';
    }
  }

private:
  void StartApplication() override {
    m_start = Simulator::Now();
    m_fileStart = m_start;
    m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
    m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_localPort));
    m_socket->SetRecvCallback(MakeCallback(&ReliableSender::HandleRead, this));
    SchedulePump(Seconds(0));
  }
  void StopApplication() override {
    m_stopped = true;
    if (m_pumpEvent.IsPending()) m_pumpEvent.Cancel();
    if (m_rtoEvent.IsPending()) m_rtoEvent.Cancel();
    if (m_socket) {
      m_socket->Close();
      m_socket = nullptr;
    }
  }
  uint32_t PayloadFor(uint32_t seq) const {
    const uint64_t offset = static_cast<uint64_t>(seq) * m_mss;
    return static_cast<uint32_t>(std::min<uint64_t>(m_mss, m_totalBytes - offset));
  }
  double MeanFileFct() const {
    if (m_fileFcts.empty()) return 0.0;
    double sum = 0.0;
    for (double value : m_fileFcts) sum += value;
    return sum / m_fileFcts.size();
  }
  double MedianFileFct() const {
    if (m_fileFcts.empty()) return 0.0;
    std::vector<double> values = m_fileFcts;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  }
  void SendWire(uint32_t seq, bool retransmission, bool rtoTriggered) {
    if (retransmission && m_rtoEvent.IsPending()) m_rtoEvent.Cancel();
    const Time now = Simulator::Now();
    const Time txAt = now < m_nextPace ? m_nextPace : now;
    const uint32_t wireBytes = m_state[seq].payloadBytes + LossHeader().GetSerializedSize() + 28;
    const double gap = wireBytes * 8.0 / m_rateBps;
    m_nextPace = txAt + Seconds(gap);
    Simulator::Schedule(txAt - now, &ReliableSender::TransmitNow, this,
                        seq, retransmission, rtoTriggered);
  }
  void TransmitNow(uint32_t seq, bool retransmission, bool rtoTriggered) {
    PacketState &state = m_state[seq];
    if (state.acked || m_stopped) return;
    LossHeader h;
    h.SetData(m_flow, seq);
    Ptr<Packet> p = Create<Packet>(state.payloadBytes);
    p->AddHeader(h);
    m_socket->SendTo(p, 0, m_peer);
    state.lastTx = Simulator::Now();
    if (state.attempts == 0) state.firstTx = state.lastTx;
    ++state.attempts;
    if (retransmission) ++m_retransPackets;
    if (rtoTriggered) {
      ++m_rtoPackets;
      const uint64_t fileIndex = std::min<uint64_t>(m_filesPerClient - 1,
          (static_cast<uint64_t>(seq) * m_mss) / m_fileBytes);
      m_rtoByFile[fileIndex] = true;
    }
    if (m_variant == "XLP" && !rtoTriggered) {
      const double probeDelay = std::max(0.001, (m_hasRtt ? m_srtt : 0.2) / 2.0);
      Simulator::Schedule(Seconds(probeDelay), &ReliableSender::ProbeLoss, this,
                          seq, state.lastTx);
    }
    ArmRto();
  }
  void SchedulePump(Time delay) {
    if (m_stopped || m_pumpEvent.IsPending()) return;
    m_pumpEvent = Simulator::Schedule(std::max(delay, Seconds(0)), &ReliableSender::Pump, this);
  }
  void Pump() {
    m_pumpEvent = EventId();
    if (m_stopped || m_nextSeq >= m_totalPackets) return;
    // The compact ACK carries a 64-packet selective-ACK bitmap. Keep the
    // flight within that representable receive window when a low sequence is
    // missing, so buffered packets cannot become invisible to the sender.
    if (m_nextSeq >= m_cumAck + kAckMaskBits) return;
    const uint32_t window = std::max<uint32_t>(1, static_cast<uint32_t>(std::floor(m_cwnd)));
    if (m_unacked.size() >= window) return;
    const Time now = Simulator::Now();
    if (now < m_nextPace) {
      SchedulePump(m_nextPace - now);
      return;
    }
    const uint32_t seq = m_nextSeq++;
    PacketState &state = m_state[seq];
    state.payloadBytes = PayloadFor(seq);
    state.sent = true;
    m_unacked.insert(seq);
    ++m_originalPackets;
    SendWire(seq, false, false);
    SchedulePump(m_nextPace - Simulator::Now());
  }
  void MarkAcked(uint32_t seq, std::vector<uint32_t> &newlyAcked) {
    if (seq >= m_totalPackets) return;
    PacketState &state = m_state[seq];
    if (!state.sent || state.acked) return;
    state.acked = true;
    m_unacked.erase(seq);
    m_ackedBeyond.insert(seq);
    m_ackedBytes += state.payloadBytes;
    newlyAcked.push_back(seq);
    if (state.attempts == 1) UpdateRtt((Simulator::Now() - state.firstTx).GetSeconds());
  }
  void HandleRead(Ptr<Socket> socket) {
    Address from;
    Ptr<Packet> packet;
    while ((packet = socket->RecvFrom(from))) {
      LossHeader h;
      if (packet->RemoveHeader(h) == 0 || h.Type() != 1 || h.Flow() != m_flow) continue;
      const uint32_t oldCum = m_cumAck;
      std::vector<uint32_t> newlyAcked;
      if (h.Dsack() && h.Seq() < m_totalPackets) {
        m_state[h.Seq()].dsackSeen = true;
        if (m_variant == "RACK" && m_rackFastRetransmitted.erase(h.Seq()) != 0 &&
            std::isfinite(m_minRtt)) {
          m_rackReorderWindow = std::min(m_srtt,
              m_rackReorderWindow + m_minRtt * m_rackReorderFactor);
        }
      }
      for (uint32_t seq = m_cumAck; seq < std::min(h.AckNext(), m_totalPackets); ++seq)
        MarkAcked(seq, newlyAcked);
      m_cumAck = std::max(m_cumAck, std::min(h.AckNext(), m_totalPackets));
      for (auto it = m_ackedBeyond.begin(); it != m_ackedBeyond.end() && *it < m_cumAck;)
        it = m_ackedBeyond.erase(it);
      for (uint32_t bit = 0; bit < kAckMaskBits; ++bit) {
        if ((h.Sack() >> bit) & 1ULL) MarkAcked(h.AckNext() + bit, newlyAcked);
      }
      if (m_cumAck > oldCum) m_rtoBackoff = 1.0;
      const uint64_t contiguousBytes = std::min<uint64_t>(m_totalBytes,
          static_cast<uint64_t>(m_cumAck) * m_mss);
      const uint32_t filesContiguouslyAcked = static_cast<uint32_t>(contiguousBytes / m_fileBytes);
      while (filesContiguouslyAcked > m_fileIndex) {
        m_fileFcts.push_back((Simulator::Now() - m_fileStart).GetSeconds());
        m_fileStart = Simulator::Now();
        ++m_fileIndex;
        m_cwnd = 10.0; // new 10 MB request: a fresh transfer's initial window
        m_ssthresh = 1000.0;
        m_fastRecovery = false;
      }
      if (m_fastRecovery && m_cumAck > m_recoveryPoint) {
        m_cwnd = std::max(m_ssthresh, 2.0);
        m_fastRecovery = false;
      }
      if (!newlyAcked.empty() && !m_fastRecovery) {
        for (size_t n = 0; n < newlyAcked.size(); ++n) {
          if (m_cwnd < m_ssthresh) m_cwnd += 1.0;
          else m_cwnd += 1.0 / std::max(1.0, m_cwnd);
        }
      }
      if (m_ackedBytes >= m_totalBytes && !m_done) {
        m_done = true;
        m_doneAt = Simulator::Now();
        if (g_remainingSenders > 0 && --g_remainingSenders == 0) Simulator::Stop();
      }
      DetectLoss(h.Latest());
      ArmRto();
      SchedulePump(Seconds(0));
    }
  }
  void UpdateRtt(double sample) {
    if (sample <= 0) return;
    m_minRtt = std::min(m_minRtt, sample);
    if (m_rackReorderWindow <= 0.0)
      m_rackReorderWindow = std::max(0.001, m_minRtt * m_rackReorderFactor);
    if (!m_hasRtt) {
      m_srtt = sample;
      m_rttvar = sample / 2.0;
      m_hasRtt = true;
    } else {
      m_rttvar = 0.75 * m_rttvar + 0.25 * std::abs(m_srtt - sample);
      m_srtt = 0.875 * m_srtt + 0.125 * sample;
    }
    m_baseRto = std::clamp(m_srtt + 4.0 * m_rttvar, 0.2, 60.0);
  }
  uint32_t CountHigherAcked(uint32_t seq) const {
    return static_cast<uint32_t>(std::distance(m_ackedBeyond.upper_bound(seq), m_ackedBeyond.end()));
  }
  bool XlpMarksLost(uint32_t seq, uint32_t latestAcked) const {
    const PacketState &p = m_state[seq];
    double ackRtt = 0.0;
    if (latestAcked < m_totalPackets && m_state[latestAcked].sent)
      ackRtt = (Simulator::Now() - m_state[latestAcked].lastTx).GetSeconds();
    const double smoothRtt = m_hasRtt ? m_srtt : 0.2;
    const double denom = std::max({smoothRtt, ackRtt, 1e-6});
    const double gamma = (Simulator::Now() - p.lastTx).GetSeconds() / denom;
    const double lambda = m_rttvar * m_xlpVarianceScale;
    const uint32_t alpha = latestAcked > seq ? latestAcked - seq : 0;
    if (!m_xlpTree.empty()) {
      int index = 0;
      for (size_t steps = 0; steps < m_xlpTree.size(); ++steps) {
        NS_ABORT_MSG_IF(index < 0 || static_cast<size_t>(index) >= m_xlpTree.size(),
                        "XLP tree traversal escaped node array");
        const DecisionNode &node = m_xlpTree[index];
        if (node.label >= 0) return node.label == 1;
        const double feature = node.feature == 1 ? gamma : (node.feature == 2 ? alpha : lambda);
        index = feature <= node.threshold ? node.left : node.right;
      }
      NS_ABORT_MSG("XLP tree traversal exceeded node count");
    }
    // Published XLP decision tree, with <= taking the left edge.
    if (gamma <= 2.4629) {
      if (alpha <= 4) return false;
      return lambda > 1.0;
    }
    if (gamma <= 3.8662) return alpha > 15;
    return true;
  }
  void ProbeLoss(uint32_t seq, Time sentAt) {
    if (m_variant != "XLP" || m_stopped || seq >= m_totalPackets) return;
    PacketState &state = m_state[seq];
    if (!state.sent || state.acked || state.fastLost || state.lastTx != sentAt) return;
    const double smoothRtt = m_hasRtt ? m_srtt : 0.2;
    double latestRtt = 0.0;
    if (m_latestAcked < m_totalPackets && m_state[m_latestAcked].sent) {
      latestRtt = (Simulator::Now() - m_state[m_latestAcked].lastTx).GetSeconds();
    }
    const double elapsed = (Simulator::Now() - state.lastTx).GetSeconds();
    const double gamma = elapsed / std::max({smoothRtt, latestRtt, 1e-6});
    const double lambda = m_rttvar * m_xlpVarianceScale;
    const bool lost = XlpMarksLost(seq, m_latestAcked);
    if (m_captureSamples && m_sampled.insert(seq).second) {
      m_samples.push_back({seq, m_latestAcked, gamma,
                           static_cast<double>(m_latestAcked > seq ? m_latestAcked - seq : 0),
                           lambda, Simulator::Now().GetSeconds(), lost ? 1 : 0});
    }
    if (lost) {
      if (!m_fastRecovery) {
        m_ssthresh = std::max(2.0, m_cwnd / 2.0);
        m_cwnd = m_ssthresh;
        m_recoveryPoint = m_nextSeq == 0 ? 0 : m_nextSeq - 1;
        m_fastRecovery = true;
      }
      state.fastLost = true;
      SendWire(seq, true, false);
      return;
    }
    const double nextProbe = std::max(0.001, smoothRtt / 2.0);
    Simulator::Schedule(Seconds(nextProbe), &ReliableSender::ProbeLoss, this, seq, sentAt);
  }
  void DetectLoss(uint32_t latestAcked) {
    m_latestAcked = latestAcked;
    if (m_unacked.empty()) return;
    std::vector<uint32_t> candidates;
    double latestSend = -std::numeric_limits<double>::infinity();
    if (latestAcked < m_totalPackets && m_state[latestAcked].sent)
      latestSend = m_state[latestAcked].lastTx.GetSeconds();
    const double reorderWindow = m_rackReorderWindow > 0.0 ? m_rackReorderWindow :
        std::max(0.001, std::isfinite(m_minRtt) ? m_rackReorderFactor * m_minRtt : 0.05);
    for (uint32_t seq : m_unacked) {
      const PacketState &p = m_state[seq];
      const uint32_t sackGap = CountHigherAcked(seq);
      double ackRtt = 0.0;
      if (latestAcked < m_totalPackets && m_state[latestAcked].sent)
        ackRtt = (Simulator::Now() - m_state[latestAcked].lastTx).GetSeconds();
      const double smoothRtt = m_hasRtt ? m_srtt : 0.2;
      const double gamma = (Simulator::Now() - p.lastTx).GetSeconds() /
          std::max({smoothRtt, ackRtt, 1e-6});
      const double alpha = latestAcked > seq ? latestAcked - seq : 0;
      const double lambda = m_rttvar * m_xlpVarianceScale;
      bool lost = false;
      if (m_variant == "FACK") {
        lost = sackGap >= m_fackThreshold;
      } else if (m_variant == "RACK") {
        lost = std::isfinite(latestSend) && p.lastTx.GetSeconds() < latestSend &&
               (Simulator::Now() - p.lastTx).GetSeconds() >= reorderWindow;
      } else {
        lost = XlpMarksLost(seq, latestAcked);
      }
      if (m_captureSamples && m_sampled.insert(seq).second) {
        m_samples.push_back({seq, latestAcked, gamma, alpha, lambda,
                             Simulator::Now().GetSeconds(), lost ? 1 : 0});
      }
      if (lost && !p.fastLost) candidates.push_back(seq);
    }
    if (candidates.empty()) return;
    if (!m_fastRecovery) {
      m_ssthresh = std::max(2.0, m_cwnd / 2.0);
      m_cwnd = m_ssthresh;
      m_recoveryPoint = m_nextSeq == 0 ? 0 : m_nextSeq - 1;
      m_fastRecovery = true;
    }
    for (uint32_t seq : candidates) {
      m_state[seq].fastLost = true;
      if (m_variant == "RACK") m_rackFastRetransmitted.insert(seq);
      SendWire(seq, true, false);
    }
  }
  void ArmRto() {
    if (m_rtoEvent.IsPending()) m_rtoEvent.Cancel();
    if (m_unacked.empty() || m_stopped) return;
    const uint32_t oldest = *m_unacked.begin();
    const double wait = std::max(0.001, m_baseRto * m_rtoBackoff -
        (Simulator::Now() - m_state[oldest].lastTx).GetSeconds());
    m_rtoEvent = Simulator::Schedule(Seconds(wait), &ReliableSender::Timeout, this, oldest);
  }
  void Timeout(uint32_t seq) {
    m_rtoEvent = EventId();
    if (m_stopped || seq >= m_totalPackets || m_state[seq].acked) {
      ArmRto();
      return;
    }
    m_ssthresh = std::max(2.0, m_cwnd / 2.0);
    m_cwnd = 1.0;
    m_fastRecovery = false;
    SendWire(seq, true, true);
    m_rtoBackoff = std::min(64.0, m_rtoBackoff * 2.0);
  }

  Ptr<Socket> m_socket;
  Address m_peer;
  std::vector<PacketState> m_state;
  std::set<uint32_t> m_unacked;
  std::set<uint32_t> m_ackedBeyond;
  std::set<uint32_t> m_rackFastRetransmitted;
  EventId m_pumpEvent, m_rtoEvent;
  Time m_start{Seconds(0)}, m_doneAt{Seconds(0)}, m_nextPace{Seconds(0)}, m_fileStart{Seconds(0)};
  std::string m_variant, m_fctCsv, m_samplesCsv;
  std::vector<DecisionNode> m_xlpTree;
  std::set<uint32_t> m_sampled;
  std::vector<TrainingSample> m_samples;
  std::vector<double> m_fileFcts;
  uint32_t m_flow{0}, m_localPort{0}, m_mss{0}, m_totalPackets{0};
  uint32_t m_nextSeq{0}, m_cumAck{0}, m_recoveryPoint{0};
  uint32_t m_latestAcked{0};
  uint64_t m_totalBytes{0}, m_ackedBytes{0}, m_originalPackets{0};
  uint64_t m_fileBytes{10000000};
  uint32_t m_filesPerClient{100};
  uint32_t m_fileIndex{0};
  std::vector<bool> m_rtoByFile;
  uint64_t m_retransPackets{0}, m_rtoPackets{0}, m_seed{0};
  double m_rateBps{10e6}, m_wiredLoss{0}, m_stopAt{1200};
  double m_rackReorderFactor{0.25}, m_xlpVarianceScale{1000.0};
  uint32_t m_fackThreshold{3};
  double m_cwnd{10}, m_ssthresh{1000};
  double m_srtt{0}, m_rttvar{0.1}, m_minRtt{std::numeric_limits<double>::infinity()};
  double m_baseRto{1.0}, m_rtoBackoff{1.0};
  double m_rackReorderWindow{0.0};
  bool m_hasRtt{false}, m_fastRecovery{false}, m_done{false}, m_stopped{false};
  bool m_captureSamples{false};
};
NS_OBJECT_ENSURE_REGISTERED(ReliableSender);

} // namespace

int main(int argc, char *argv[]) {
  uint64_t seed = 20261012;
  uint32_t clientsCount = 3;
  uint32_t filesPerClient = 100;
  uint64_t fileBytes = 10000000;
  uint32_t mss = kMssBytes;
  double accessMbps = 10.0;
  double wiredLoss = 0.07;
  double areaM2 = 450.0;
  double duration = 30000.0;
  double wiredDelayMs = 10.0;
  double rackReorderFactor = 0.25;
  double xlpVarianceScale = 1000.0;
  uint32_t fackThreshold = 3;
  std::string variant = "XLP";
  std::string csvPath = "run.csv";
  std::string fctCsvPath = "file_fct.csv";
  std::string samplesCsvPath;
  std::string xlpModelPath;
  bool captureSamples = false;
  CommandLine cmd(__FILE__);
  cmd.AddValue("seed", "RNG seed", seed);
  cmd.AddValue("clients", "Number of wireless clients", clientsCount);
  cmd.AddValue("filesPerClient", "File requests per client", filesPerClient);
  cmd.AddValue("fileBytes", "Bytes per requested file", fileBytes);
  cmd.AddValue("mss", "Application transport payload size", mss);
  cmd.AddValue("accessMbps", "Per-client sender pacing rate", accessMbps);
  cmd.AddValue("wiredLoss", "Wired packet error probability (0.02-0.12)", wiredLoss);
  cmd.AddValue("areaM2", "Client mobility area in square meters", areaM2);
  cmd.AddValue("duration", "Simulation duration in seconds", duration);
  cmd.AddValue("wiredDelayMs", "One-way server-AP propagation delay in milliseconds", wiredDelayMs);
  cmd.AddValue("fackThreshold", "Later SACKed packets needed to declare a hole lost", fackThreshold);
  cmd.AddValue("rackReorderFactor", "RACK reordering window as a fraction of minRTT", rackReorderFactor);
  cmd.AddValue("xlpVarianceScale", "Scale for RTT deviation feature used by the published tree", xlpVarianceScale);
  cmd.AddValue("variant", "Loss detector: XLP, RACK, or FACK", variant);
  cmd.AddValue("csv", "Per-client metrics CSV output", csvPath);
  cmd.AddValue("fctCsv", "Per-request FCT CSV output", fctCsvPath);
  cmd.AddValue("samplesCsv", "Packet features and proxy labels CSV output", samplesCsvPath);
  cmd.AddValue("captureSamples", "Record first-observation detector features", captureSamples);
  cmd.AddValue("xlpModel", "Optional pre-order model CSV exported by scripts/train_model.py", xlpModelPath);
  cmd.Parse(argc, argv);
  NS_ABORT_MSG_IF(clientsCount == 0, "At least one client is required");
  NS_ABORT_MSG_IF(wiredLoss < 0.0 || wiredLoss >= 1.0, "wiredLoss must be in [0,1)");
  NS_ABORT_MSG_IF(variant != "XLP" && variant != "RACK" && variant != "FACK", "Unknown variant");
  NS_ABORT_MSG_IF(mss == 0 || fileBytes == 0 || filesPerClient == 0, "Sizes/counts must be positive");
  NS_ABORT_MSG_IF(duration < 10.0, "duration must be >=10 seconds");
  NS_ABORT_MSG_IF(wiredDelayMs <= 0.0, "wiredDelayMs must be positive");
  NS_ABORT_MSG_IF(fackThreshold == 0 || rackReorderFactor < 0 || xlpVarianceScale <= 0,
                  "Detector tuning values are out of range");
  const std::vector<DecisionNode> xlpTree = LoadDecisionTree(xlpModelPath);
  RngSeedManager::SetSeed(seed);
  RngSeedManager::SetRun(1);

  const uint64_t totalBytes = fileBytes * filesPerClient;
  g_remainingSenders = clientsCount;
  const double side = std::sqrt(areaM2);
  NodeContainer server; server.Create(1);
  NodeContainer ap; ap.Create(1);
  NodeContainer clients; clients.Create(clientsCount);

  PointToPointHelper p2p;
  p2p.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
  p2p.SetChannelAttribute("Delay", TimeValue(MilliSeconds(wiredDelayMs)));
  NetDeviceContainer wired = p2p.Install(server.Get(0), ap.Get(0));
  // Apply the random error model to
  // the AP receive device (server -> AP data direction); ACKs return cleanly.
  Ptr<RateErrorModel> dataError = CreateObject<RateErrorModel>();
  dataError->SetAttribute("ErrorRate", DoubleValue(wiredLoss));
  dataError->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
  wired.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(dataError));

  Config::SetDefault("ns3::WifiMacQueue::MaxSize", StringValue("512KiB"));
  WifiHelper wifi;
  wifi.SetStandard(WIFI_STANDARD_80211g);
  wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
      "DataMode", StringValue("OfdmRate54Mbps"),
      "ControlMode", StringValue("OfdmRate24Mbps"));
  YansWifiChannelHelper channel = YansWifiChannelHelper::Default();
  YansWifiPhyHelper phy;
  phy.SetChannel(channel.Create());
  WifiMacHelper mac;
  const Ssid ssid("multi-client-wan-sim");
  mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid), "ActiveProbing", BooleanValue(false));
  NetDeviceContainer staDevices = wifi.Install(phy, mac, clients);
  mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(ssid));
  NetDeviceContainer apWifi = wifi.Install(phy, mac, ap);

  MobilityHelper randomMobility;
  randomMobility.SetPositionAllocator("ns3::RandomRectanglePositionAllocator",
      "X", StringValue("ns3::UniformRandomVariable[Min=0|Max=" + std::to_string(side) + "]"),
      "Y", StringValue("ns3::UniformRandomVariable[Min=0|Max=" + std::to_string(side) + "]"));
  randomMobility.SetMobilityModel("ns3::RandomWalk2dMobilityModel",
      "Bounds", RectangleValue(Rectangle(0, side, 0, side)),
      "Speed", StringValue("ns3::ConstantRandomVariable[Constant=1.0]"),
      "Distance", DoubleValue(5.0));
  randomMobility.Install(clients);
  MobilityHelper fixed;
  fixed.SetMobilityModel("ns3::ConstantPositionMobilityModel");
  fixed.Install(server);
  fixed.Install(ap);
  ap.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(side / 2.0, side / 2.0, 0));

  InternetStackHelper internet;
  internet.Install(server); internet.Install(ap); internet.Install(clients);
  Ipv4AddressHelper addr;
  addr.SetBase("10.0.0.0", "255.255.255.0");
  Ipv4InterfaceContainer wiredIf = addr.Assign(wired);
  addr.SetBase("10.0.1.0", "255.255.255.0");
  addr.Assign(apWifi);
  Ipv4InterfaceContainer staIf = addr.Assign(staDevices);
  Ipv4GlobalRoutingHelper::PopulateRoutingTables();

  std::vector<Ptr<ReliableSender>> senders;
  for (uint32_t i = 0; i < clientsCount; ++i) {
    const uint32_t flow = i + 1;
    Ptr<ReliableReceiver> receiver = CreateObject<ReliableReceiver>();
    receiver->Setup(flow, wiredIf.GetAddress(0), kServerBasePort + i, totalBytes, mss);
    clients.Get(i)->AddApplication(receiver);
    receiver->SetStartTime(Seconds(0.5));
    receiver->SetStopTime(Seconds(duration));

    Ptr<ReliableSender> sender = CreateObject<ReliableSender>();
    sender->Setup(flow, staIf.GetAddress(i), kClientPort, kServerBasePort + i,
                  variant, totalBytes, fileBytes, filesPerClient, mss, accessMbps,
                  fackThreshold, rackReorderFactor, xlpVarianceScale,
                  fctCsvPath, samplesCsvPath, xlpTree, captureSamples,
                  seed, wiredLoss, duration);
    server.Get(0)->AddApplication(sender);
    sender->SetStartTime(Seconds(1.0 + 0.2 * i));
    sender->SetStopTime(Seconds(duration));
    senders.push_back(sender);
  }

  Simulator::Stop(Seconds(duration));
  Simulator::Run();
  std::ofstream out(csvPath);
  NS_ABORT_MSG_IF(!out.is_open(), "Cannot open CSV output file: " << csvPath);
  out << "seed,flow_id,variant,wired_loss,start_s,sim_end_s,total_bytes,delivered_bytes,elapsed_s,goodput_mbps,"
         "original_packets,retransmitted_packets,rto_retransmissions,retransmission_ratio_pct,"
         "rto_ratio_pct,rto_packet_ratio_pct,rto_retransmission_share_pct,rto_triggered_files,"
         "completed,mean_file_fct_s,median_file_fct_s\n";
  for (const auto &sender : senders) sender->WriteRow(out);
  out.close();
  std::ofstream fctOut(fctCsvPath);
  NS_ABORT_MSG_IF(!fctOut.is_open(), "Cannot open FCT CSV output file: " << fctCsvPath);
  fctOut << "seed,flow_id,variant,file_bytes,file_index,fct_s,download_kib_s\n";
  for (const auto &sender : senders) sender->WriteFileFcts(fctOut);
  fctOut.close();
  if (captureSamples) {
    NS_ABORT_MSG_IF(samplesCsvPath.empty(), "captureSamples requires --samplesCsv");
    std::ofstream samplesOut(samplesCsvPath);
    NS_ABORT_MSG_IF(!samplesOut.is_open(), "Cannot open samples CSV output file: " << samplesCsvPath);
    samplesOut << "seed,flow_id,detector,seq,latest_seq,gamma,alpha,lambda,event_time_s,attempts,"
                  "was_retransmitted,dsack_seen,label,predicted_lost\n";
    for (const auto &sender : senders) sender->WriteSamples(samplesOut);
  }
  fctOut.close();
  Simulator::Destroy();
  return 0;
}
