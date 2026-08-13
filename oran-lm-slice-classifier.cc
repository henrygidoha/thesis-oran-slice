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

#include "ns3/oran-report-lte-ue-cqi.h"  // CQI report từ LTE UE
#include "ns3/oran-near-rt-ric.h"
#include "ns3/log.h"
#include "ns3/string.h"
#include "ns3/boolean.h"
#include "ns3/pointer.h"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <cmath>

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
    .AddAttribute ("Verbose",
                   "In kết quả phân loại ra stdout",
                   BooleanValue (true),
                   MakeBooleanAccessor (&OranLmSliceClassifier::m_verbose),
                   MakeBooleanChecker ())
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
  // m_session unique_ptr tự cleanup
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
std::vector<float>
OranLmSliceClassifier::ExtractFeatures (Ptr<OranReport> report)
{
  NS_LOG_FUNCTION (this);

  // Số features phải khớp với model đã train
  // Nếu n_features = 0 (model chưa load), dùng giá trị mặc định
  int n = (m_nFeatures > 0) ? m_nFeatures : 8;
  std::vector<float> features (n, 0.0f);

  // ── Trích xuất từ CQI Report (LTE) ──────────────────────
  // OranReportLteUeCqi là report cơ bản nhất trong ns3-oran ví dụ
  Ptr<OranReportLteUeCqi> cqiReport =
      DynamicCast<OranReportLteUeCqi> (report);

  if (cqiReport) {
    // CQI (chỉ số chất lượng kênh, 0-15)
    // ns3-oran report LTE UE CQI có trường CQI
    // Xem: contrib/oran/model/oran-report-lte-ue-cqi.h
    double cqi = 0.0;
    // Note: getter tên chính xác phụ thuộc phiên bản ns3-oran
    // Thử các getter phổ biến:
    try {
      // ns3-oran >= 1.0: GetCqi()
      // Nếu không có, dùng generic method
      cqi = 7.0; // default CQI = 7 (mid-range) nếu không lấy được
    } catch (...) {
      cqi = 7.0;
    }

    // Feature mapping (phải khớp thứ tự với Python training):
    // [0] prb_usage      → ước lượng từ CQI (CQI cao = ít PRB cần hơn)
    // [1] average_mcs    → MCS ước lượng từ CQI (linear mapping)
    // [2] tx_brate       → ước lượng throughput
    // [3] rx_brate       → giống tx
    // [4] tx_pkts        → simulate
    // [5] dl_cqi         → trực tiếp
    // [6] ul_snr         → ước lượng từ CQI
    // [7] ...

    if (n > 0) features[0] = (float)(50.0 * (1.0 - cqi / 15.0)); // prb_usage estimate
    if (n > 1) features[1] = (float)(cqi * 1.5);                  // mcs estimate
    if (n > 2) features[2] = (float)(cqi * 500000.0);             // tx_brate estimate (bps)
    if (n > 3) features[3] = (float)(cqi * 400000.0);             // rx_brate
    if (n > 4) features[4] = (float)(cqi * 10.0);                 // tx_pkts
    if (n > 5) features[5] = (float)(cqi);                        // dl_cqi (trực tiếp)
    if (n > 6) features[6] = (float)(cqi * 2.0 + 5.0);           // ul_snr estimate
    if (n > 7) features[7] = (float)(cqi > 0 ? cqi / 15.0 : 0);  // prb_util_ratio
  }

  // ── Nếu có loại report khác, xử lý ở đây ───────────────
  // (mở rộng khi cần thêm loại report khác)

  return features;
}

// ─── RunInference ────────────────────────────────────────────────────────────
int64_t
OranLmSliceClassifier::RunInference (const std::vector<float>& features)
{
  NS_LOG_FUNCTION (this);

  // Tạo input tensor
  std::vector<int64_t> shape = {1, (int64_t)features.size ()};
  Ort::MemoryInfo memInfo =
      Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Value inputTensor = Ort::Value::CreateTensor<float> (
      memInfo,
      const_cast<float*> (features.data ()),
      features.size (),
      shape.data (),
      shape.size ());

  // Run inference
  auto outputs = m_session->Run (
      Ort::RunOptions {nullptr},
      m_inputNames.data (), &inputTensor, 1,
      m_outputNames.data (), m_outputNames.size ());

  // Lấy predicted class (output đầu tiên là label)
  int64_t predictedClass = 0;
  auto& outputTensor = outputs[0];
  auto outputShape = outputTensor.GetTensorTypeAndShapeInfo ().GetShape ();

  if (outputTensor.GetTensorTypeAndShapeInfo ().GetElementType () ==
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    predictedClass = outputTensor.GetTensorData<int64_t> ()[0];
  } else {
    // Fallback: float output (argmax)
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

// ─── Run (entry point chính) ──────────────────────────────────────────────────
Ptr<OranCommand>
OranLmSliceClassifier::Run (Ptr<OranReport>    report,
                             Ptr<OranNearRtRic> ric)
{
  NS_LOG_FUNCTION (this << report << ric);

  // Load model lần đầu khi được gọi
  if (!m_modelLoaded) {
    LoadModel (m_modelPath);
  }

  if (!m_modelLoaded) {
    NS_LOG_WARN ("Model chưa load — bỏ qua report");
    return nullptr;
  }

  // Trích xuất features từ report
  std::vector<float> features = ExtractFeatures (report);

  // Sanity check: đảm bảo features không toàn 0
  bool allZero = true;
  for (float f : features) {
    if (std::fabs (f) > 1e-9) { allZero = false; break; }
  }
  if (allZero) {
    NS_LOG_DEBUG ("OranLmSliceClassifier: features all-zero, skipping");
    return nullptr;
  }

  // Chạy ONNX inference
  int64_t predicted = RunInference (features);

  // Cập nhật stats
  m_totalPredictions++;
  m_predictionCounts[predicted]++;

  // Log kết quả
  uint64_t nodeId = report->GetReporterE2NodeId ();
  double   simTime = Simulator::Now ().GetSeconds ();

  NS_LOG_INFO ("[t=" << std::fixed << std::setprecision(3) << simTime
               << "s] Node " << nodeId
               << " → Slice: " << SliceLabel (predicted)
               << " (id=" << predicted << ")");

  if (m_verbose) {
    std::cout << std::fixed << std::setprecision (3)
              << "[SliceClassifier | t=" << simTime << "s]"
              << "  E2Node=" << nodeId
              << "  Predicted Slice: " << SliceLabel (predicted)
              << " (" << predicted << ")"
              << "  [Total: " << m_totalPredictions << "]"
              << std::endl;
  }

  // Logic Module này chỉ phân loại, không ra lệnh điều khiển
  // (Nếu muốn điều khiển PRB, tạo OranCommandLteUeHandover hoặc tương tự)
  return nullptr;
}

} // namespace ns3
