/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/**
 * oran-lm-slice-classifier.h
 * 
 * Custom Logic Module: ML-based Network Slice Classifier
 * Khóa luận: "A Machine Learning-based Network Slice Classification"
 * 
 * Kế thừa OranLm từ ns3-oran (NIST).
 * Nhận KPM report từ UE → gọi ONNX model → phân loại slice (eMBB/MTC/URLLC).
 * 
 * CÁCH DÙNG (trong scenario .cc):
 *   auto lm = CreateObject<OranLmSliceClassifier>();
 *   lm->SetAttribute("ModelPath",
 *       StringValue("scratch/slice_classifier.onnx"));
 *   lm->SetAttribute("Verbose", BooleanValue(true));
 *   ric->SetLogicModule(lm);
 */

#pragma once

#include "ns3/oran-lm.h"
#include "ns3/nstime.h"
#include "ns3/object.h"
#include "ns3/string.h"
#include "ns3/boolean.h"

#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <memory>
#include <map>

namespace ns3 {

/**
 * \brief Logic Module thực hiện phân loại slice mạng bằng ONNX model.
 *
 * Nhận OranReportLteUeCqi hoặc KPM report từ UE,
 * trích xuất features (PRB, MCS, CQI, throughput...),
 * chạy inference ONNX, in ra nhãn slice dự đoán.
 *
 * Slice labels: 0=eMBB, 1=MTC, 2=URLLC
 */
class OranLmSliceClassifier : public OranLm
{
public:
  /**
   * \brief Lấy TypeId của class.
   * \return TypeId object
   */
  static TypeId GetTypeId (void);

  /**
   * \brief Constructor mặc định.
   */
  OranLmSliceClassifier ();

  /**
   * \brief Destructor.
   */
  ~OranLmSliceClassifier () override;

protected:
  /**
   * \brief Hàm chính: nhận report từ RIC, trả về Command (hoặc nullptr).
   *
   * Đây là entry point của Logic Module, gọi mỗi khi RIC nhận được
   * một report mới từ E2 node.
   *
   * \param report  Report nhận từ UE/gNB
   * \param ric     Con trỏ tới Near-RT RIC
   * \return nullptr (LM này chỉ classify, không ra lệnh điều khiển)
   */
  Ptr<OranCommand> Run (
    Ptr<OranReport>   report,
    Ptr<OranNearRtRic> ric) override;

private:
  /**
   * \brief Load ONNX model từ file.
   * \param modelPath Đường dẫn tới file .onnx
   */
  void LoadModel (const std::string& modelPath);

  /**
   * \brief Trích xuất feature vector từ report.
   * \param report Report đầu vào
   * \return Vector<float> chứa feature values
   */
  std::vector<float> ExtractFeatures (Ptr<OranReport> report);

  /**
   * \brief Chạy ONNX inference với feature vector.
   * \param features Feature vector
   * \return Predicted slice ID (0/1/2)
   */
  int64_t RunInference (const std::vector<float>& features);

  /**
   * \brief Trả về tên slice từ ID.
   */
  std::string SliceLabel (int64_t id) const;

  // ─── ONNX Runtime objects ──────────────────────────────
  Ort::Env                             m_env;
  Ort::SessionOptions                  m_sessionOpts;
  std::unique_ptr<Ort::Session>        m_session;
  Ort::AllocatorWithDefaultOptions     m_allocator;

  std::vector<std::string>             m_inputNamesStr;
  std::vector<std::string>             m_outputNamesStr;
  std::vector<const char*>             m_inputNames;
  std::vector<const char*>             m_outputNames;

  std::vector<int64_t>                 m_inputShape;   // [1, n_features]
  int                                  m_nFeatures;

  // ─── Attributes (settable via SetAttribute) ────────────
  std::string m_modelPath;   // Path to .onnx file
  bool        m_verbose;     // Print predictions to stdout
  bool        m_modelLoaded; // Flag: model đã load thành công chưa

  // ─── Stats theo dõi ────────────────────────────────────
  uint64_t             m_totalPredictions;
  std::map<int64_t, uint64_t> m_predictionCounts;

  // ─── Slice mapping ──────────────────────────────────────
  static const std::map<int64_t, std::string> s_sliceNames;
};

} // namespace ns3
