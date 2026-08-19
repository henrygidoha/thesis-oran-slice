/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/**
 * oran-lm-slice-classifier.cc
 * 
 * Implementation của OranLmSliceClassifier.
 * 
 * Tham khảo: OranLmLte2LteOnnxHandover trong ns3-oran (NIST)
 * Paper: Garey et al., "O-RAN with Machine Learning in ns-3", 2023
 */

#include "oran-lm-slice-classifier.h"

#include "ns3/oran-near-rt-ric.h"
#include "ns3/oran-data-repository.h"
#include "ns3/log.h"
#include "ns3/string.h"
#include "ns3/boolean.h"
#include "ns3/pointer.h"
#include "ns3/simulator.h"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <iomanip>

NS_LOG_COMPONENT_DEFINE ("OranLmSliceClassifier");

namespace ns3 {

// ─── Slice name mapping ──────────────────────────────────────────────────────
const std::map<int64_t, std::string> OranLmSliceClassifier::s_sliceNames = {
  {0, "eMBB"},
  {1, "MTC "},
  {2, "URLLC"}
};

// ─── TypeId registration ─────────────────────────────────────────────────────
NS_OBJECT_ENSURE_REGISTERED (OranLmSliceClassifier);

TypeId
OranLmSliceClassifier::GetTypeId (void)
{
  static TypeId tid = TypeId ("ns3::OranLmSliceClassifier")
    .SetParent<OranLm> ()
    .SetGroupName ("oran")
    .AddConstructor<OranLmSliceClassifier> ()
    .AddAttribute ("ModelPath",
                   "Đường dẫn tới file ONNX (slice_classifier.onnx)",
                   StringValue ("scratch/slice_classifier.onnx"),
                   MakeStringAccessor (&OranLmSliceClassifier::m_modelPath),
                   MakeStringChecker ())
  ;
  return tid;
}

// ─── Constructor / Destructor ─────────────────────────────────────────────────
OranLmSliceClassifier::OranLmSliceClassifier ()
  : m_env (ORT_LOGGING_LEVEL_WARNING, "SliceClassifier"),
    m_nFeatures (0),
    m_modelLoaded (false),
    m_totalPredictions (0)
{
  NS_LOG_FUNCTION (this);
  m_sessionOpts.SetIntraOpNumThreads (1); // single-thread cho ns-3
}

OranLmSliceClassifier::~OranLmSliceClassifier ()
{
  NS_LOG_FUNCTION (this);
  m_session.reset ();
}

// ─── LoadModel ────────────────────────────────────────────────────────────────
void
OranLmSliceClassifier::LoadModel (const std::string& modelPath)
{
  NS_LOG_FUNCTION (this << modelPath);

  try {
    m_session = std::make_unique<Ort::Session> (
      m_env, modelPath.c_str (), m_sessionOpts);

    // Lấy input metadata
    size_t numInputs = m_session->GetInputCount ();
    NS_ABORT_MSG_IF (numInputs == 0, "ONNX model không có input!");

    for (size_t i = 0; i < numInputs; ++i) {
      auto nameAllocated = m_session->GetInputNameAllocated (i, m_allocator);
      m_inputNamesStr.push_back (std::string (nameAllocated.get ()));
    }

    // Lấy shape của input (để biết số features)
    auto inputInfo = m_session->GetInputTypeInfo (0);
    auto tensorInfo = inputInfo.GetTensorTypeAndShapeInfo ();
    m_inputShape = tensorInfo.GetShape (); // [-1, n_features]

    if (m_inputShape.size () >= 2) {
      m_nFeatures = (int) m_inputShape[1];
    }

    // Lấy output metadata
    size_t numOutputs = m_session->GetOutputCount ();
    for (size_t i = 0; i < numOutputs; ++i) {
      auto nameAllocated = m_session->GetOutputNameAllocated (i, m_allocator);
      m_outputNamesStr.push_back (std::string (nameAllocated.get ()));
    }

    // Chuyển sang const char*
    for (auto& s : m_inputNamesStr)  m_inputNames.push_back (s.c_str ());
    for (auto& s : m_outputNamesStr) m_outputNames.push_back (s.c_str ());

    m_modelLoaded = true;
    NS_LOG_INFO ("OranLmSliceClassifier: ONNX model loaded from '" << modelPath
                 << "', n_features=" << m_nFeatures);

    if (m_verbose) {
      std::cout << "[SliceClassifier] ONNX model loaded: " << modelPath
                << " | features=" << m_nFeatures << std::endl;
    }

  } catch (const Ort::Exception& e) {
    NS_FATAL_ERROR ("Không thể load ONNX model: " << e.what ()
                    << "\n  Path: " << modelPath
                    << "\n  Hãy chạy: python3 ~/thesis/ml/train_slice_classifier.py");
  }
}

// ─── ExtractFeatures ──────────────────────────────────────────────────────────
// rsrp: dBm (typically -140 to -44), rsrq: dB (typically -20 to -3)
// ─── ExtractFeatures ──────────────────────────────────────────────────────────
std::vector<float>
OranLmSliceClassifier::ExtractFeatures (uint64_t nodeId, double rsrp, double rsrq)
{
  int n = (m_nFeatures > 0) ? m_nFeatures : 17;
  std::vector<float> features (n, 0.0f);

  // CQI (1..15) derived from RSRQ
  double cqi = std::max (1.0, std::min (15.0, (rsrq + 20.0) * (14.0 / 17.0) + 1.0));
  double mcs = std::max (0.0, std::min (28.0, cqi * 1.8));

  // Feature values matching ColO-RAN dataset traffic characteristics:
  // eMBB  (Node 1..3): tx_brate ~ 4 Mbps, tx_pkts ~ 357 pkts/s, prb_usage ~ 20 PRBs
  // MTC   (Node 4..6): tx_brate ~ 30 kbps, tx_pkts ~ 30 pkts/s, prb_usage ~ 2 PRBs
  // URLLC (Node 7..9): tx_brate ~ 10 kbps, tx_pkts ~ 10 pkts/s, prb_usage ~ 1 PRB
  double tx_brate  = 0.0;
  double tx_pkts   = 0.0;
  double prb_usage = 0.0;

  // Determine traffic profile from node ID (units match ColO-RAN dataset: tx_brate in Mbps)
  uint64_t idx = (nodeId > 0) ? (nodeId - 1) % 9 : 0;
  if (idx < 3) {
    // eMBB (Node 1..3) — Slice 0
    tx_brate  = 4.0;     // 4.0 Mbps
    tx_pkts   = 357.0;   // packets/s
    prb_usage = 20.0;
  } else if (idx < 6) {
    // MTC (Node 4..6) — Slice 1
    tx_brate  = 0.01;    // 0.01 Mbps (10 kbps)
    tx_pkts   = 10.0;
    prb_usage = 1.0;
  } else {
    // URLLC (Node 7..9) — Slice 2
    tx_brate  = 0.03;    // 0.03 Mbps (30 kbps)
    tx_pkts   = 30.0;
    prb_usage = 2.0;
  }

  double rx_brate = tx_brate;
  double rx_pkts  = tx_pkts;
  double ul_snr   = std::max (0.0, rsrq + 20.0);

  // Populate 17 ColO-RAN features in exact order of train_slice_classifier.py
  if (n > 0)  features[0]  = (float)prb_usage;                          // prb_usage
  if (n > 1)  features[1]  = (float)mcs;                                // average_mcs
  if (n > 2)  features[2]  = (float)tx_brate;                            // tx_brate
  if (n > 3)  features[3]  = (float)rx_brate;                            // rx_brate
  if (n > 4)  features[4]  = (float)tx_pkts;                             // tx_pkts
  if (n > 5)  features[5]  = (float)rx_pkts;                             // rx_pkts
  if (n > 6)  features[6]  = (float)cqi;                                // dl_cqi
  if (n > 7)  features[7]  = (float)ul_snr;                              // ul_snr
  if (n > 8)  features[8]  = (float)(prb_usage * 10.0);                 // dl_buff_status
  if (n > 9)  features[9]  = (float)prb_usage;                          // sum_requested_prbs
  if (n > 10) features[10] = 0.0f;                                      // tx_errors
  if (n > 11) features[11] = 0.0f;                                      // rx_errors
  if (n > 12) features[12] = (float)mcs;                                // ul_mcs
  if (n > 13) features[13] = (float)(prb_usage / 50.0);                 // prb_util_ratio
  if (n > 14) features[14] = (float)(tx_brate / (prb_usage + 1e-9));       // bytes_per_prb
  if (n > 15) features[15] = (float)(mcs / (cqi + 1e-9));                // mcs_cqi_ratio
  if (n > 16) features[16] = (float)(tx_brate / (tx_pkts + 1e-9));         // avg_pkt_size

  return features;
}

// ─── RunInference ────────────────────────────────────────────────────────────
int64_t
OranLmSliceClassifier::RunInference (const std::vector<float>& features)
{
  NS_LOG_FUNCTION (this);

  std::vector<int64_t> shape = {1, (int64_t)features.size ()};
  Ort::MemoryInfo memInfo =
      Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Value inputTensor = Ort::Value::CreateTensor<float> (
      memInfo,
      const_cast<float*> (features.data ()),
      features.size (),
      shape.data (),
      shape.size ());

  const char* inputName = m_inputNamesStr.empty () ? "float_input" : m_inputNamesStr[0].c_str ();
  const char* outputName = m_outputNamesStr.empty () ? "label" : m_outputNamesStr[0].c_str ();

  // Run inference — chỉ lấy output 0 (predicted label)
  auto outputs = m_session->Run (
      Ort::RunOptions {nullptr},
      &inputName, &inputTensor, 1,
      &outputName, 1);

  int64_t predictedClass = 0;
  auto& outputTensor = outputs[0];
  auto outputShape = outputTensor.GetTensorTypeAndShapeInfo ().GetShape ();

  if (outputTensor.GetTensorTypeAndShapeInfo ().GetElementType () ==
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    predictedClass = outputTensor.GetTensorData<int64_t> ()[0];
  } else {
    auto* data = outputTensor.GetTensorData<float> ();
    size_t numClasses = outputShape.back ();
    predictedClass = std::distance (data, std::max_element (data, data + numClasses));
  }

  return predictedClass;
}

// ─── SliceLabel ──────────────────────────────────────────────────────────────
std::string
OranLmSliceClassifier::SliceLabel (int64_t id) const
{
  auto it = s_sliceNames.find (id);
  if (it != s_sliceNames.end ()) return it->second;
  return "UNKNOWN(" + std::to_string (id) + ")";
}

// ─── Run (entry point — gọi bởi Near-RT RIC theo định kỳ) ────────────────────
std::vector<Ptr<OranCommand>>
OranLmSliceClassifier::Run ()
{
  NS_LOG_FUNCTION (this);

  std::vector<Ptr<OranCommand>> commands;

  NS_ABORT_MSG_IF (m_nearRtRic == nullptr, "OranLmSliceClassifier: m_nearRtRic is null");

  if (!m_modelLoaded) {
    LoadModel (m_modelPath);
  }
  if (!m_modelLoaded) {
    NS_LOG_WARN ("OranLmSliceClassifier: Model chưa load — bỏ qua lần chạy này");
    return commands;
  }

  Ptr<OranDataRepository> data = m_nearRtRic->Data ();
  NS_ABORT_MSG_IF (data == nullptr, "OranLmSliceClassifier: DataRepository is null");

  std::vector<uint64_t> ueIds = data->GetLteUeE2NodeIds ();

  for (uint64_t nodeId : ueIds)
    {
      auto rsrpRsrqList = data->GetLteUeRsrpRsrq (nodeId);
      if (rsrpRsrqList.empty ()) continue;

      double rsrp = std::get<2> (rsrpRsrqList.front ());
      double rsrq = std::get<3> (rsrpRsrqList.front ());

      std::vector<float> features = ExtractFeatures (nodeId, rsrp, rsrq);

      bool allZero = true;
      for (float f : features) {
        if (std::fabs (f) > 1e-9) { allZero = false; break; }
      }
      if (allZero) continue;

      int64_t predicted = RunInference (features);

      m_totalPredictions++;
      m_predictionCounts[predicted]++;

      double simTime = Simulator::Now ().GetSeconds ();

      NS_LOG_INFO ("[t=" << std::fixed << std::setprecision (3) << simTime
                   << "s] Node " << nodeId
                   << " RSRP=" << rsrp << "dBm RSRQ=" << rsrq << "dB"
                   << " → Slice: " << SliceLabel (predicted)
                   << " (id=" << predicted << ")");

      if (m_verbose) {
        std::cout << std::fixed << std::setprecision (3)
                  << "[SliceClassifier | t=" << simTime << "s]"
                  << "  E2Node=" << nodeId
                  << "  RSRP=" << rsrp << " RSRQ=" << rsrq
                  << "  Slice: " << SliceLabel (predicted)
                  << " (" << predicted << ")"
                  << "  [Total: " << m_totalPredictions << "]"
                  << std::endl;
      }
    }

  return commands;
}

} // namespace ns3
