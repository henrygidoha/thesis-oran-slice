/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/**
 * slice-classification-sim.cc
 * 
 * ns-3 Simulation: ML-based Network Slice Classification
 * Khóa luận: "A Machine Learning-based Network Slice Classification"
 * 
 * Kịch bản:
 *   - 1 eNB (LTE base station)
 *   - N UEs chia đều 3 loại traffic: eMBB, MTC, URLLC
 *   - O-RAN Near-RT RIC (ns3-oran) nhận KPM report từ UE
 *   - OranLmSliceClassifier gọi ONNX model → phân loại slice
 *   - Kết quả in ra stdout và log file
 * 
 * Build:
 *   cp ~/thesis/oran-lm-slice-classifier.{h,cc} contrib/oran/model/
 *   (thêm tên file vào contrib/oran/CMakeLists.txt)
 *   ./ns3 configure --enable-examples
 *   ./ns3 build
 * 
 * Chạy:
 *   ./ns3 run "slice-classification-sim --nUe=9 --simTime=30"
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/lte-module.h"
#include "ns3/applications-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/point-to-point-module.h"
#include <iomanip>

// ns3-oran modules
#include "ns3/oran-module.h"
// Custom Logic Module (phải copy vào contrib/oran/model/)
#include "ns3/oran-lm-slice-classifier.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("SliceClassificationSim");

// ─── Hàm tạo traffic eMBB (throughput cao, liên tục) ────────────────────────
void InstallEmbbTraffic (NodeContainer ues, Ipv4Address remoteAddr, uint16_t port)
{
  // UDP CBR: 4 Mbps, packet 1400 bytes ~ chuẩn eMBB ColO-RAN dataset
  double intervalSec = (1400.0 * 8.0) / 4e6; // 2.8ms
  
  UdpClientHelper udpClient (remoteAddr, port);
  udpClient.SetAttribute ("MaxPackets", UintegerValue (0));  // unlimited
  udpClient.SetAttribute ("Interval",   TimeValue (Seconds (intervalSec)));
  udpClient.SetAttribute ("PacketSize", UintegerValue (1400));
  
  ApplicationContainer apps = udpClient.Install (ues);
  apps.Start (Seconds (1.0));
  NS_LOG_INFO ("eMBB traffic: " << ues.GetN () << " UEs @ 4Mbps");
}

// ─── Hàm tạo traffic URLLC (gói nhỏ, độ trễ thấp) ──────────────────────────
void InstallUrllcTraffic (NodeContainer ues, Ipv4Address remoteAddr, uint16_t port)
{
  // Poisson: 10 pkt/s, 125 bytes ~ chuẩn URLLC ColO-RAN dataset
  UdpClientHelper udpClient (remoteAddr, port + 1);
  udpClient.SetAttribute ("MaxPackets", UintegerValue (0));
  udpClient.SetAttribute ("Interval",   TimeValue (MilliSeconds (100))); // 10pkt/s
  udpClient.SetAttribute ("PacketSize", UintegerValue (125));
  
  ApplicationContainer apps = udpClient.Install (ues);
  apps.Start (Seconds (1.0));
  NS_LOG_INFO ("URLLC traffic: " << ues.GetN () << " UEs @ 10pkt/s");
}

// ─── Hàm tạo traffic MTC (IoT, thưa thớt) ──────────────────────────────────
void InstallMtcTraffic (NodeContainer ues, Ipv4Address remoteAddr, uint16_t port)
{
  // Poisson: 30 pkt/s, 125 bytes ~ chuẩn MTC ColO-RAN dataset
  // (mô phỏng IoT: nhiều packet nhỏ hơn URLLC nhưng không cần delay nghiêm ngặt)
  UdpClientHelper udpClient (remoteAddr, port + 2);
  udpClient.SetAttribute ("MaxPackets", UintegerValue (0));
  udpClient.SetAttribute ("Interval",   TimeValue (MilliSeconds (33)));  // 30pkt/s
  udpClient.SetAttribute ("PacketSize", UintegerValue (125));
  
  ApplicationContainer apps = udpClient.Install (ues);
  apps.Start (Seconds (1.0));
  NS_LOG_INFO ("MTC traffic: " << ues.GetN () << " UEs @ 30pkt/s");
}

// ─── Main ────────────────────────────────────────────────────────────────────
int main (int argc, char *argv[])
{
  // ── Command-line arguments ──────────────────────────────
  uint32_t nUe          = 9;      // Tổng UE (chia đều 3 slice, default 3+3+3)
  double   simTime      = 30.0;   // Giây
  bool     verbose      = true;   // In kết quả phân loại
  std::string modelPath = "scratch/slice_classifier.onnx";
  std::string logFile   = "slice-classification-results.csv";

  CommandLine cmd (__FILE__);
  cmd.AddValue ("nUe",       "Tổng số UE (chia đều 3 loại slice)",      nUe);
  cmd.AddValue ("simTime",   "Thời gian mô phỏng (giây)",               simTime);
  cmd.AddValue ("verbose",   "In kết quả phân loại ra stdout",          verbose);
  cmd.AddValue ("modelPath", "Đường dẫn ONNX model",                    modelPath);
  cmd.AddValue ("logFile",   "File CSV lưu kết quả",                    logFile);
  cmd.Parse (argc, argv);

  // Đảm bảo nUe chia hết cho 3
  nUe = (nUe / 3) * 3;
  if (nUe == 0) nUe = 3;
  uint32_t nPerSlice = nUe / 3;

  // ── Logging ─────────────────────────────────────────────
  LogComponentEnable ("OranLmSliceClassifier", LOG_LEVEL_INFO);
  if (verbose) {
    LogComponentEnable ("SliceClassificationSim", LOG_LEVEL_INFO);
  }

  NS_LOG_INFO ("=== Slice Classification Simulation ===");
  NS_LOG_INFO ("Total UEs: " << nUe << " (eMBB=" << nPerSlice
               << " MTC=" << nPerSlice << " URLLC=" << nPerSlice << ")");
  NS_LOG_INFO ("Sim Time:  " << simTime << "s");
  NS_LOG_INFO ("Model:     " << modelPath);

  // ── LTE Helper + EPC ────────────────────────────────────
  Ptr<LteHelper>   lteHelper   = CreateObject<LteHelper> ();
  Ptr<PointToPointEpcHelper> epcHelper = CreateObject<PointToPointEpcHelper> ();
  lteHelper->SetEpcHelper (epcHelper);

  // Cấu hình LTE: 10MHz bandwidth = 50 PRB (giống ColO-RAN dataset)
  lteHelper->SetEnbDeviceAttribute ("DlBandwidth", UintegerValue (50));
  lteHelper->SetEnbDeviceAttribute ("UlBandwidth", UintegerValue (50));

  // Tắt HARQ nacking để simulation chạy nhẹ hơn
  Config::SetDefault ("ns3::LteSpectrumPhy::CtrlErrorModelEnabled", BooleanValue (false));
  Config::SetDefault ("ns3::LteSpectrumPhy::DataErrorModelEnabled", BooleanValue (false));

  // ── Tạo nodes ───────────────────────────────────────────
  Ptr<Node> pgw  = epcHelper->GetPgwNode ();
  
  NodeContainer enbNodes;   enbNodes.Create (1);        // 1 eNB (tương đương BS trong dataset)
  NodeContainer ueNodes;    ueNodes.Create (nUe);       // Tất cả UE
  NodeContainer remoteHost; remoteHost.Create (1);      // Traffic sink

  // ── Remote host (traffic sink) ─────────────────────────
  PointToPointHelper p2p;
  p2p.SetDeviceAttribute ("DataRate", DataRateValue (DataRate ("100Gb/s")));
  p2p.SetChannelAttribute ("Delay",   TimeValue (MilliSeconds (1)));

  // Internet stack cho remote host phải install TRƯỚC khi assign IP
  InternetStackHelper internet;
  internet.Install (remoteHost);

  NetDeviceContainer internetDevices = p2p.Install (pgw, remoteHost.Get (0));
  Ipv4AddressHelper ipv4h;
  ipv4h.SetBase ("1.0.0.0", "255.0.0.0");
  Ipv4InterfaceContainer internetIpIfaces = ipv4h.Assign (internetDevices);
  Ipv4Address remoteHostAddr = internetIpIfaces.GetAddress (1);

  // Routing
  Ipv4StaticRoutingHelper ipv4RoutingHelper;
  Ptr<Ipv4StaticRouting> remoteHostStaticRouting =
      ipv4RoutingHelper.GetStaticRouting (remoteHost.Get (0)->GetObject<Ipv4> ());
  remoteHostStaticRouting->AddNetworkRouteTo (Ipv4Address ("7.0.0.0"),
                                               Ipv4Mask ("255.0.0.0"), 1);

  // ── Mobility ────────────────────────────────────────────
  // eNB: cố định ở trung tâm
  MobilityHelper mobilityEnb;
  mobilityEnb.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
  mobilityEnb.Install (enbNodes);
  enbNodes.Get (0)->GetObject<MobilityModel> ()
      ->SetPosition (Vector (0.0, 0.0, 0.0));

  // UE: phân bố ngẫu nhiên trong vòng 50m (giống ColO-RAN "medium" scenario)
  MobilityHelper mobilityUe;
  mobilityUe.SetMobilityModel ("ns3::ConstantPositionMobilityModel");
  mobilityUe.SetPositionAllocator ("ns3::RandomDiscPositionAllocator",
                                    "X", DoubleValue (0.0),
                                    "Y", DoubleValue (0.0),
                                    "Rho", StringValue ("ns3::UniformRandomVariable[Min=0|Max=50]"));
  mobilityUe.Install (ueNodes);

  // ── Cài đặt LTE device ──────────────────────────────────
  NetDeviceContainer enbLteDevs = lteHelper->InstallEnbDevice (enbNodes);
  NetDeviceContainer ueLteDevs  = lteHelper->InstallUeDevice (ueNodes);

  // Internet stack cho UE
  internet.Install (ueNodes);
  Ipv4InterfaceContainer ueIpIfaces = epcHelper->AssignUeIpv4Address (ueLteDevs);

  // Attach tất cả UE vào eNB
  lteHelper->Attach (ueLteDevs, enbLteDevs.Get (0));

  // ── Phân chia UE theo slice ─────────────────────────────
  // Slice 0: eMBB   — UE 0..nPerSlice-1
  // Slice 1: MTC    — UE nPerSlice..2*nPerSlice-1
  // Slice 2: URLLC  — UE 2*nPerSlice..nUe-1
  NodeContainer embbUes, mtcUes, urllcUes;
  for (uint32_t i = 0; i < nUe; ++i) {
    if      (i < nPerSlice)            embbUes.Add  (ueNodes.Get (i));
    else if (i < 2 * nPerSlice)        mtcUes.Add   (ueNodes.Get (i));
    else                               urllcUes.Add (ueNodes.Get (i));
  }

  // ── Cài đặt traffic ─────────────────────────────────────
  uint16_t basePort = 8080;
  InstallEmbbTraffic  (embbUes,  remoteHostAddr, basePort);
  InstallUrllcTraffic (urllcUes, remoteHostAddr, basePort);
  InstallMtcTraffic   (mtcUes,   remoteHostAddr, basePort);

  // UDP server phía remote host (nhận tất cả traffic)
  for (uint16_t p = basePort; p <= basePort + 2; ++p) {
    UdpServerHelper server (p);
    ApplicationContainer serverApp = server.Install (remoteHost.Get (0));
    serverApp.Start (Seconds (0.0));
    serverApp.Stop  (Seconds (simTime + 1.0));
  }

  // ── O-RAN Near-RT RIC (ns3-oran) ────────────────────────
  NS_LOG_INFO (">>> Khởi tạo O-RAN Near-RT RIC...");

  // Xóa database file cũ nếu có (tránh lỗi SQLite append database)
  std::remove ("oran-slice-data.db");

  // Tạo Data Repository (lưu trữ reports)
  Ptr<OranDataRepository> dataRepo = CreateObject<OranDataRepositorySqlite> ();
  dataRepo->SetAttribute ("DatabaseFile", StringValue ("oran-slice-data.db"));

  // Tạo Logic Module — ONNX Slice Classifier
  Ptr<OranLmSliceClassifier> lm = CreateObject<OranLmSliceClassifier> ();
  lm->SetAttribute ("ModelPath", StringValue (modelPath));

  // Tạo Conflict Mitigation Module
  Ptr<OranCmm> cmm = CreateObject<OranCmmNoop> ();

  // Tạo Near-RT RIC E2 Terminator
  Ptr<OranNearRtRicE2Terminator> ricE2Terminator = CreateObject<OranNearRtRicE2Terminator> ();

  // Tạo Near-RT RIC
  Ptr<OranNearRtRic> ric = CreateObject<OranNearRtRic> ();

  // Link components together
  lm->SetAttribute ("NearRtRic", PointerValue (ric));
  cmm->SetAttribute ("NearRtRic", PointerValue (ric));
  ricE2Terminator->SetAttribute ("NearRtRic", PointerValue (ric));
  ricE2Terminator->SetAttribute ("DataRepository", PointerValue (dataRepo));

  ric->SetAttribute ("DataRepository", PointerValue (dataRepo));
  ric->SetAttribute ("DefaultLogicModule", PointerValue (lm));
  ric->SetAttribute ("ConflictMitigationModule", PointerValue (cmm));
  ric->SetAttribute ("E2Terminator", PointerValue (ricE2Terminator));
  ric->SetAttribute ("E2NodeInactivityThreshold", TimeValue (Seconds (2.0)));
  ric->SetAttribute ("LmQueryInterval", TimeValue (MilliSeconds (500)));

  // ── Tạo E2 Termination + Reporter cho mỗi UE ────────────
  NS_LOG_INFO (">>> Gắn E2 reporter cho " << nUe << " UEs...");
  
  for (uint32_t i = 0; i < nUe; ++i) {
    Ptr<Node> ue = ueNodes.Get (i);

    // E2 termination
    Ptr<OranE2NodeTerminatorLteUe> terminator =
        CreateObject<OranE2NodeTerminatorLteUe> ();
    terminator->SetAttribute ("NearRtRic",         PointerValue (ric));
    terminator->SetAttribute ("RegistrationIntervalRv",
        StringValue ("ns3::ConstantRandomVariable[Constant=1.0]"));
    terminator->SetAttribute ("SendIntervalRv",
        StringValue ("ns3::ConstantRandomVariable[Constant=0.5]")); // report mỗi 500ms

    // Location reporter
    Ptr<OranReporterLocation> locationReporter = CreateObject<OranReporterLocation> ();
    locationReporter->SetAttribute ("Terminator", PointerValue (terminator));

    // Cell Info reporter (bắt buộc để RIC nhận registration report từ UE)
    Ptr<OranReporterLteUeCellInfo> cellInfoReporter = CreateObject<OranReporterLteUeCellInfo> ();
    cellInfoReporter->SetAttribute ("Terminator", PointerValue (terminator));
    cellInfoReporter->SetAttribute ("Trigger",
        StringValue ("ns3::OranReportTriggerLteUeHandover[InitialReport=true]"));

    // Reporter RSRP/RSRQ
    Ptr<OranReporterLteUeRsrpRsrq> rsrpReporter = CreateObject<OranReporterLteUeRsrpRsrq> ();
    rsrpReporter->SetAttribute ("Terminator", PointerValue (terminator));

    // Connect trace from LTE UE PHY to reporter
    for (uint32_t devIdx = 0; devIdx < ue->GetNDevices (); devIdx++) {
      Ptr<LteUeNetDevice> ueDev = ue->GetDevice (devIdx)->GetObject<LteUeNetDevice> ();
      if (ueDev) {
        Ptr<LteUePhy> uePhy = ueDev->GetPhy ();
        uePhy->TraceConnectWithoutContext (
            "ReportUeMeasurements",
            MakeCallback (&ns3::OranReporterLteUeRsrpRsrq::ReportRsrpRsrq, rsrpReporter));
      }
    }

    terminator->AddReporter (locationReporter);
    terminator->AddReporter (cellInfoReporter);
    terminator->AddReporter (rsrpReporter);

    // Gắn terminator vào UE node và schedule Activate/Deactivate
    terminator->Attach (ue);
    Simulator::Schedule (Seconds (1.0),  &OranE2NodeTerminatorLteUe::Activate,   terminator);
    Simulator::Schedule (Seconds (simTime), &OranE2NodeTerminatorLteUe::Deactivate, terminator);
  }

  // ── Khởi động RIC ───────────────────────────────────────
  Simulator::Schedule (Seconds (1.0), &OranNearRtRic::Start, ric);
  Simulator::Schedule (Seconds (simTime - 0.1), &OranNearRtRic::Stop, ric);

  // ── Flow Monitor (thu thập thống kê throughput) ─────────
  FlowMonitorHelper flowmon;
  Ptr<FlowMonitor> monitor = flowmon.InstallAll ();

  // ── In cấu hình ground-truth slice ──────────────────────
  if (verbose) {
    std::cout << "\n=== GROUND TRUTH SLICE ASSIGNMENT ===" << std::endl;
    for (uint32_t i = 0; i < nUe; ++i) {
      std::string slice;
      if      (i < nPerSlice)     slice = "eMBB (0)";
      else if (i < 2 * nPerSlice) slice = "MTC  (1)";
      else                        slice = "URLLC(2)";
      std::cout << "  UE " << std::setw(2) << i << " → " << slice << std::endl;
    }
    std::cout << "======================================\n" << std::endl;
  }

  // ── Chạy simulation ─────────────────────────────────────
  std::cout << ">>> Bắt đầu simulation (" << simTime << "s)..." << std::endl;
  Simulator::Stop (Seconds (simTime + 1.0));
  Simulator::Run  ();

  // ── In thống kê cuối ────────────────────────────────────
  monitor->CheckForLostPackets ();
  Ptr<Ipv4FlowClassifier> classifier =
      DynamicCast<Ipv4FlowClassifier> (flowmon.GetClassifier ());
  FlowMonitor::FlowStatsContainer stats = monitor->GetFlowStats ();

  std::cout << "\n=== THROUGHPUT SUMMARY ===" << std::endl;
  double totalThroughput = 0;
  for (auto& stat : stats) {
    Ipv4FlowClassifier::FiveTuple t = classifier->FindFlow (stat.first);
    double throughputMbps = stat.second.rxBytes * 8.0 / simTime / 1e6;
    totalThroughput += throughputMbps;
    NS_LOG_DEBUG ("  Flow " << stat.first << ": "
                 << t.sourceAddress << " → " << t.destinationAddress
                 << " | Throughput=" << throughputMbps << " Mbps");
  }
  std::cout << "  Total throughput: " << std::fixed << std::setprecision(3)
            << totalThroughput << " Mbps" << std::endl;

  Simulator::Destroy ();

  std::cout << "\n>>> Simulation hoàn thành!" << std::endl;
  std::cout << ">>> Xem kết quả phân loại slice ở trên (output từ OranLmSliceClassifier)" << std::endl;
  std::cout << ">>> Database: oran-slice-data.db" << std::endl;

  return 0;
}
