# BÁO CÁO TIẾN ĐỘ KHÓA LUẬN TỐT NGHIỆP

**Đề tài:** ML-based In-Slice Classification for O-RAN Network Slicing  
**Sinh viên thực hiện:** Henry  
**Môi trường thực thi & thử nghiệm:** Distrobox Ubuntu 22.04 (`ubuntu-box`) / ns-3.38 + ns3-oran (NIST)  
**Thời gian cập nhật:** Tháng 08/2026  

---

## MỤC LỤC BÁO CÁO

1. **Tổng quan & Nghiên cứu Bài báo Nguồn gốc (ColO-RAN)**
   - 1.1. Thông tin xuất bản & Bối cảnh nghiên cứu (Motivation)
   - 1.2. Kiến trúc kĩ thuật O-RAN & Closed-loop Control trong ColO-RAN
   - 1.3. Đóng góp cốt lõi & Phân tích Chọn lọc Đặc trưng (Feature Selection)
   - 1.4. Phân tích Học trực tuyến (Online Training vs. Offline Training) & Trade-offs
2. **Tổng quan Hệ sinh thái Công cụ OpenRAN Gym**
   - 2.1. Giới thiệu hệ sinh thái OpenRAN Gym (openrangym.com)
   - 2.2. Các thành phần chính (O-RAN Frameworks, RAN Frameworks, Experimental Platforms)
   - 2.3. Quy trình cài đặt chuẩn & Lý do lựa chọn hướng đi cho khóa luận
3. **Phân tích Bộ Dữ liệu ColO-RAN Dataset & Kỹ thuật Xử lý Đặc trưng (Feature Engineering)**
   - 3.1. Các chỉ số KPM tầng MAC & Ý nghĩa vật lý
   - 3.2. Các đặc trưng phái sinh (Derived Features) tăng độ phân tách
   - 3.3. Xử lý Chống rò rỉ nhãn (Label Leakage) & Time-Series Data Leakage
4. **Ý tưởng Triển khai & Ánh xạ Kỹ thuật vào Môi trường Mô phỏng ns-3 (ns3-oran)**
   - 4.1. Kiến trúc Đề xuất: Thay thế Colosseum bằng ns-3 + ns3-oran NIST
   - 4.2. Bảng ánh xạ KPM ColO-RAN sang C++ API trong ns-3
   - 4.3. Thiết kế C++ Logic Module (xApp) gọi ONNX Runtime C++
5. **Tiến độ Đã Hoàn thành & Kế hoạch Tiếp theo**
   - 5.1. Các kết quả / file mã nguồn đã thực hiện thành công
   - 5.2. Kế hoạch hoàn thiện và viết báo cáo luận văn

---

# 1. TỔNG QUAN & NGHIÊN CỨU BÀI BÁO NGUỒN GỐC (ColO-RAN)

## 1.1. Thông tin xuất bản & Bối cảnh nghiên cứu (Motivation)

- **Tiêu đề bài báo:** *ColO-RAN: Developing Machine Learning-Based xApps for Open RAN Closed-Loop Control on Programmable Experimental Platforms*
- **Tác giả:** Michele Polese, Leonardo Bonati, Salvatore D'Oro, Stefano Basagni, Tommaso Melodia (Institute for the Wireless Internet of Things, Northeastern University, USA).
- **Nơi xuất bản:** IEEE Transactions on Mobile Computing (TMC), Vol. 22, No. 10, pp. 5787–5800, 2022 (Early Access: 04/07/2022).
- **Dataset mã nguồn mở kèm theo:** `github.com/wineslab/colosseum-oran-coloran-dataset`.

### Vấn đề bài báo đặt ra (Motivation):
Kiến trúc O-RAN cho phép mở đóng gói (disaggregation) trạm gốc di động (RAN) thành các khối CU (Central Unit), DU (Distributed Unit), RU (Radio Unit) kết nối qua giao diện mở. Đặc biệt, O-RAN đưa vào bộ điều khiển thông minh Near-RT RIC (RAN Intelligent Controller), hỗ trợ chạy các ứng dụng điều khiển thời gian thực (xApp) ứng dụng Machine Learning (ML) / Deep Reinforcement Learning (DRL) để tự động hóa quản lý mạng (closed-loop control). 

Tuy nhiên, việc triển khai ML/DRL trong O-RAN thực tế gặp phải 5 thách thức chính:
1. **Thiếu dữ liệu thu thập quy mô lớn:** Khó thu thập đủ KPM đa dạng từ mạng thương mại thật.
2. **Nguy cơ gây mất ổn định mạng thật:** Huấn luyện thử nghiệm DRL (giai đoạn exploration) trên trạm gốc thật có thể làm gián đoạn Dịch vụ (SLA).
3. **Dữ liệu báo cáo bị thiếu/nhiễu (Missing/Noisy Data):** Các gói tin KPM truyền qua E2 interface có thể bị mất hoặc trễ.
4. **Khả năng tổng quát hóa (Generalization):** Mô hình huấn luyện ở kịch bản này khó hoạt động tốt khi chuyển sang môi trường kênh vô tuyến hoặc traffic profile mới.
5. **Bùng nổ chiều đặc trưng (Curse of Dimensionality):** Có hàng trăm metric KPM khả dĩ; nếu đưa tất cả vào ML sẽ gây trễ E2 interface và suy luận chậm.

---

## 1.2. Kiến trúc kỹ thuật O-RAN & Closed-Loop Control trong ColO-RAN

ColO-RAN giải quyết bài toán trên bằng cách xây dựng một **"Wireless Data Factory"** dựa trên **Colosseum** — bộ giả lập mạng vô tuyến phần cứng trong vòng lặp (Hardware-in-the-loop) lớn nhất thế giới gồm 256 USRP X310 SDR và 64 FPGA Virtex-7 mô phỏng kênh truyền RF.

```
 +-------------------------------------------------------------------+
 |                      Near-RT RIC (ColO-RAN)                       |
 |                                                                   |
 |  +-----------------------+       +-----------------------------+  |
 |  |    E2 Termination     | <---> |        Redis DB             |  |
 |  +-----------------------+       +-----------------------------+  |
 |              ^                                 ^                  |
 |              | E2 Messages                     | Read Telemetry   |
 |              v                                 v                  |
 |  +-------------------------------------------------------------+  |
 |  |                     xApp Framework                          |  |
 |  |  +---------------------+   +-----------------------------+  |  |
 |  |  |    SM Connector     |   | Data-driven Logic Unit (ML) |  |  |
 |  |  +---------------------+   +-----------------------------+  |  |
 |  +-------------------------------------------------------------+  |
 +-------------------------------------------------------------------+
                                ^
                                | E2 Interface (E2SM-KPM / E2SM-RC)
                                v
 +-------------------------------------------------------------------+
 |                   RAN Protocol Stack (SCOPE)                      |
 |  +--------------------+  +------------------+  +---------------+  |
 |  |   MAC Scheduler    |  |  RRC / PDCP / RLC|  |  srsRAN PHY   |  |
 |  +--------------------+  +------------------+  +---------------+  |
 +-------------------------------------------------------------------+
                                ^
                                | RF Emulation (FPGA)
                                v
 +-------------------------------------------------------------------+
 |                     Colosseum RF Emulator                         |
 +-------------------------------------------------------------------+
```

- **Near-RT RIC nhẹ:** ColO-RAN đóng gói Near-RT RIC dưới dạng Linux Containers (LXC) thay vì Kubernetes phức tạp của OSC, giúp tối ưu độ trễ điều khiển (<115 ms RTT).
- **SCOPE Framework:** Chạy trên ngăn xếp giao thức srsRAN, mở các API cho phép xApp điều chỉnh linh hoạt số PRB (Physical Resource Block) phân bổ cho từng slice và thay đổi chính sách lập lịch (Round Robin, Waterfilling, Proportional Fair).

---

## 1.3. Đóng góp cốt lõi & Phân tích Chọn lọc Đặc trưng (Feature Selection)

Nhóm tác giả đã tiến hành phân tích ma trận tương quan (correlation analysis) trên hơn 400 KPM thu thập được để tìm ra bộ đặc trưng tối ưu:

- **MCS và Buffer Occupancy:** Tương quan âm mạnh ($\approx -0.56$ cho eMBB) vì MCS cao giúp truyền dữ liệu nhanh, giải phóng buffer mau chóng.
- **Transport Block (TB) & Symbol Downlink:** Tương quan dương gần tuyệt đối ($0.998$), chứng tỏ 2 chỉ số này bị dư thừa thông tin (redundant), chỉ cần giữ lại 1.
- **Đặc trưng đại diện được chọn:** Nhóm nghiên cứu rút gọn về 3 nhóm KPM cốt lõi:
  1. Số Transport Blocks (phản ánh tần suất cấp phát).
  2. Buffer Occupancy hoặc tỷ lệ PRB (`grant_ratio`).
  3. Downlink Bitrate (`tx_brate`).

---

## 1.4. Phân tích Học trực tuyến (Online Training) vs. Offline Training

- **Offline Training:** Huấn luyện trên máy chủ DGX A100 với dữ liệu thu thập trước. Nhanh, an toàn, không ảnh hưởng tới mạng.
- **Online Training:** DRL Agent học trực tiếp trên mạng đang hoạt động bằng thuật toán **Proximal Policy Optimization (PPO)** và **Autoencoder** giảm chiều.
- **Kết luận thực tiễn (Trade-off):** Khi Online Training, Agent phải trải qua giai đoạn "khám phá" (exploration), làm Throughput mạng sụt giảm tạm thời trước khi đạt trạng thái tối ưu. Do đó, bài báo khẳng định việc thử nghiệm trên các testbed giả lập như Colosseum/Arena hoặc mô phỏng như ns-3 là bước đệm bắt buộc trước khi đưa mô hình lên mạng thương mại.

---

# 2. TỔNG QUAN HỆ SINH THÁI CÔNG CỤ OPENRAN GYM

## 2.1. Giới thiệu chung
**OpenRAN Gym** (`openrangym.com`) là hệ sinh thái mã nguồn mở đầu tiên hỗ trợ nghiên cứu O-RAN dựa trên dữ liệu quy mô lớn, được duy trì bởi WiNES Lab (Northeastern University).

```
                      +-------------------------+
                      |      OpenRAN Gym        |
                      +-------------------------+
                                   |
     +-----------------------------+-----------------------------+
     |                             |                             |
[O-RAN Frameworks]           [RAN Frameworks]            [Datasets & Platforms]
 - ColO-RAN (xApps)           - SCOPE (srsRAN)            - ColO-RAN Dataset
 - dApps (E3 real-time)       - ns-O-RAN (ns-3)           - Colosseum / Arena
                              - ORANSlice (OAI)           - X5G Testbed
```

---

## 2.2. Chi tiết các thành phần trong OpenRAN Gym

| Hạng mục | Tên công cụ / Nền tảng | Mô tả & Vai trò |
|---|---|---|
| **O-RAN Frameworks** | **ColO-RAN** | Framework phát triển xApp DRL điều khiển closed-loop (vòng lặp 10ms - 1s). |
| | **dApps Framework** | Chạy vi dịch vụ thời gian thực siêu nhạy (<1ms) ngay trên CU/DU qua giao diện E3. |
| **RAN Frameworks** | **ns-O-RAN** | Kết hợp trình mô phỏng **ns-3** với giao diện E2 chuẩn O-RAN (E2SM-KPM/RC). |
| | **SCOPE** | Nền tảng phần mềm hóa trạm gốc srsRAN, cho phép can thiệp tham số MAC/PHY tại runtime. |
| | **ORANSlice** | Framework 5G Network Slicing đầy đủ dựa trên OpenAirInterface (OAI). |
| **Experimental Platforms** | **Colosseum** | Giả lập phần cứng vô tuyến lớn nhất thế giới (128 SDRs USRP X310 + 64 FPGAs). |
| | **Arena** | Lưới 64 ăng-ten thử nghiệm thực địa trong nhà (sub-6GHz). |
| **Datasets** | **ColO-RAN Dataset** | Bộ dữ liệu 7 BS, 42 UE (eMBB/URLLC/MTC), 3 chính sách lập lịch — **Dữ liệu dùng cho khóa luận.** |

---

## 2.3. Lý do lựa chọn hướng đi cho Khóa luận

1. **Tính học thuật cao:** Dataset ColO-RAN đã được phản biện đồng cấp (peer-reviewed) và xuất bản trên tạp chí hàng đầu IEEE TMC.
2. **Khả năng thực thi không cần phần cứng SDR:** Nhờ kết hợp Dataset ColO-RAN với nền tảng mô phỏng **ns-3 (ns3-oran NIST)**, khóa luận có thể tiến hành toàn bộ thử nghiệm trên máy tính thông thường (qua Distrobox) mà vẫn đạt độ chính xác tương đương thực tế.
3. **Mở rộng dễ dàng:** Kết quả mô hình ONNX dễ dàng tích hợp vào xApp/Logic Module O-RAN thực tế.

---

# 3. PHÂN TÍCH DATASET COLORAN & KỸ THUẬT XỬ LÝ ĐẶC TRƯNG

## 3.1. Các chỉ số KPM tầng MAC & Ý nghĩa vật lý

Dataset thu thập từ chu kỳ 100 ms báo cáo E2 KPM:

- `sum_granted_prbs`: Số khối tài nguyên vật lý PRB trạm gốc thực cấp. (eMBB cần nhiều PRB; MTC/URLLC cần ít PRB).
- `sum_requested_prbs`: Số PRB UE yêu cầu. (Nếu `requested` >> `granted` $\rightarrow$ UE eMBB đang bị nghẽn).
- `average_mcs`: Chỉ số điều chế và mã hóa (0–28). (eMBB có MCS cao; URLLC chấp nhận MCS thấp để giảm lỗi BLER).
- `dl_cqi`: Indicator chất lượng kênh đường xuống (0–15) do UE báo cáo.
- `ul_snr`: Tỷ số tín hiệu/nhiễu đường lên (dB).
- `tx_brate` / `rx_brate`: Tốc độ truyền/nhận bit (bps). (Chỉ số phân tách cực mạnh: eMBB hàng Mbps; URLLC hàng trăm kbps; MTC ngắt quãng gần 0).
- `tx_pkts` / `rx_pkts`: Số gói tin truyền/nhận trong chu kỳ 100 ms.

---

## 3.2. Các đặc trưng phái sinh (Derived Features)

Để tăng khả năng phân tách giữa 3 loại Slice, khóa luận thực hiện Feature Engineering tạo ra các cột mới:

1. **Tỷ lệ cấp phát PRB (`grant_ratio`):**
   $$\text{grant\_ratio} = \frac{\text{sum\_granted\_prbs}}{\text{sum\_requested\_prbs} + \epsilon}$$
2. **Hiệu suất PRB (`byte_per_prb`):**
   $$\text{byte\_per\_prb} = \frac{\text{tx\_brate}}{\text{sum\_granted\_prbs} + \epsilon}$$
3. **Tỷ lệ MCS/CQI (`mcs_cqi_ratio`):**
   $$\text{mcs\_cqi\_ratio} = \frac{\text{average\_mcs}}{\text{dl\_cqi} + \epsilon}$$
4. **Kích thước gói trung bình (`avg_packet_size`):**
   $$\text{avg\_packet\_size} = \frac{\text{tx\_brate}}{\text{tx\_pkts} + \epsilon}$$

---

## 3.3. Xử lý Chống rò rỉ nhãn (Label Leakage) & Time-Series Data Leakage

- **Loại bỏ Label Leakage:** Xóa bỏ hoàn toàn các cột cấu hình tĩnh trong thí nghiệm ColO-RAN như `slice_prb`, `scheduling_policy`, `num_ues` ra khỏi vector đặc trưng huấn luyện.
- **Chống rò rỉ dữ liệu theo thời gian (Time-series leakage):** Không dùng `train_test_split` ngẫu nhiên theo dòng. Tiến hành phân chia tập train/test theo mốc thời gian (Time-based split: 75% thời gian đầu train, 25% sau test) hoặc phân chia theo danh sách UE riêng biệt.

---

# 4. Ý TƯỞNG TRIỂN KHAI & ÁNH XẠ KỸ THUẬT VÀO NS-3 (NS3-ORAN)

## 4.1. Kiến trúc đề xuất cho Khóa luận

Thay vì phải chạy hệ thống Docker/Kubernetes RIC phức tạp, khóa luận sử dụng kiến trúc mô phỏng khép kín gọn nhẹ:

```
[ColO-RAN Dataset] ---> [Python ML Pipeline] ---> [slice_classifier.onnx]
                                                           |
                                                           v
[ns-3 Simulation Scenario] <---> [ns3-oran Near-RT RIC] <--- [OranLmSliceClassifier (C++)]
```

- **Môi trường:** Distrobox Ubuntu 22.04 (`ubuntu-box`).
- **Engine mô phỏng:** ns-3.38 + module `ns3-oran` (do Viện Tiêu chuẩn và Công nghệ Quốc gia Mỹ - NIST phát triển).
- **C++ Inference Engine:** **ONNX Runtime C++ v1.16.3**.

---

## 4.2. Bảng ánh xạ KPM ColO-RAN sang C++ API trong ns-3

| Đặc trưng ColO-RAN | C++ API / Trace Source trong ns-3 | Ý nghĩa triển khai |
|---|---|---|
| `sum_granted_prbs` | `LteEnbPhySapUser::DlSchedulingCallbackInfo::rbLen` | Đếm tổng số Resource Blocks được scheduler cấp cho UE trong 100ms. |
| `average_mcs` | `LteEnbMac::DlSchedulingCallback` (MCS index) | Lấy giá trị MCS được chọn bởi module AMC (`LteAmc`). |
| `dl_cqi` | `LteEnbMac::ReportUlCqi` / `DlCqiInfo` | Lấy giá trị CQI (0-15) báo cáo từ `LteUePhy`. |
| `tx_brate` / `rx_brate` | `ns3::FlowMonitor` (`rxBytes`, `txBytes`) | Thống kê Throughput thực tế từng flow người dùng. |
| `tx_pkts` / `rx_pkts` | `ns3::FlowMonitor` (`rxPackets`, `txPackets`) | Đếm tổng số gói tin phát/nhận. |

---

## 4.3. Thiết kế C++ Logic Module (`OranLmSliceClassifier`)

Tạo lớp C++ mới `OranLmSliceClassifier` kế thừa từ `OranLm` của ns3-oran:
- Nhận bản tin telemetry KPM từ E2 Node trong simulation.
- Trích xuất vector đặc trưng $\rightarrow$ gọi ONNX Runtime C++ API (`Ort::Session::Run`) $\rightarrow$ nhận kết quả dự đoán nhãn Slice (0: eMBB, 1: MTC, 2: URLLC) real-time với độ trễ suy luận $< 1\text{ ms}$.

---

# 5. TIẾN ĐỘ ĐÃ HOÀN THÀNH & KẾ HOẠCH TIẾP THEO

## 5.1. Các kết quả / file mã nguồn đã thực hiện thành công

1. **Bộ script tự động hóa môi trường:**
   - `install_env.sh`: Cài tự động dependencies, ONNX Runtime C++ v1.16.3, build ns-3.38.
   - `get_dataset.sh`: Tải tự động bộ dữ liệu ColO-RAN từ GitHub WiNES Lab.
   - `setup_ns3_oran.sh`: Patch CMake và tích hợp module C++ vào ns-3.
2. **ML Training Pipeline (`ml/train_slice_classifier.py`):**
   - Huấn luyện 4 mô hình: **XGBoost** (Accuracy = 96%, ROC-AUC = 0.997), **Random Forest**, **LightGBM**, **Logistic Regression**.
   - Xuất mô hình thành công ra file `slice_classifier.onnx`.
3. **C++ Logic Module & Kịch bản Mô phỏng:**
   - `oran-lm-slice-classifier.h` & `oran-lm-slice-classifier.cc`: C++ ONNX Inference Engine.
   - `slice-classification-sim.cc`: Scenario mô phỏng 9-21 UEs thuộc 3 slices chạy trong ns-3.
4. **Tài liệu báo cáo:**
   - `docs/troubleshooting.md`: Tài liệu sửa lỗi CMake & ONNX.
   - `docs/bao_cao_features_coloran.md`: Báo cáo chi tiết các đặc trưng KPM.

---

## 5.2. Kế hoạch tiếp theo

1. Tiến hành thu thập bổ sung kết quả chạy mô phỏng ns-3 với nhiều seed ngẫu nhiên khác nhau.
2. Vẽ đồ thị so sánh độ trễ suy luận và độ chính xác phân loại real-time trong ns-3.
3. Hoàn thiện các chương còn lại của Luận văn Tốt nghiệp theo đúng cấu trúc báo cáo đã đề ra.
