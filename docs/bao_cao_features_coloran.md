# NỘI DUNG BÁO CÁO — Features ColO-RAN & Ánh xạ sang ns-3

## (Phần dành để copy vào báo cáo khóa luận — không code, chỉ văn bản)

---

# 2. CÁC ĐẶC TRƯNG (FEATURES) TRONG DATASET COLORAN VÀ Ý NGHĨA VẬT LÝ

## 2.1. Nguồn gốc dữ liệu và cơ chế thu thập

Trong kiến trúc ColO-RAN, dữ liệu được thu thập theo cơ chế Key Performance Measurement (KPM) — tức là các chỉ số đo lường hiệu năng chính — được báo cáo định kỳ từ trạm gốc phần mềm hoá (softwarized base station chạy trên SCOPE/srsRAN) lên xApp thông qua giao diện E2 chuẩn của O-RAN. Chu kỳ báo cáo là mỗi 100 ms. Với kịch bản 7 trạm gốc và 42 người dùng chạy liên tục trong nhiều giờ trên Colosseum, tổng số bản ghi thu được lên đến hàng chục nghìn mẫu, đủ lớn để huấn luyện mô hình ML.

Điểm đặc biệt quan trọng về nhãn (label): trong ColO-RAN, nhãn slice (slice_id) không phải là thứ mà mô hình phải đoán từ điều kiện chưa biết — ngược lại, nhãn này là cấu hình cứng được thiết lập từ trước khi chạy thí nghiệm. Nghĩa là khi thiết kế kịch bản, người nghiên cứu đã quy định rằng UE 2, 5, 9, 12... thuộc slice 2 (URLLC), UE 3, 6, 10, 13... thuộc slice 0 (eMBB), UE 4, 7, 11, 14... thuộc slice 1 (MTC). Mỗi nhóm UE nhận một loại traffic khác nhau theo đúng tính chất của slice đó. Sau khi chạy thí nghiệm, từ mỗi UE thu ra một bộ KPM đo thực tế (throughput, PRB, MCS, CQI...) kèm theo nhãn slice đã biết từ trước. Bộ dữ liệu này chính xác là dataset để huấn luyện bài toán supervised classification: cho vào đặc trưng đo được, đoán ra UE đó thuộc slice nào.

## 2.2. Danh sách các đặc trưng và ý nghĩa vật lý chi tiết

Dataset ColO-RAN chứa các chỉ số KPM đo trực tiếp từ MAC layer (lớp điều khiển truy cập môi trường) của trạm gốc phần mềm hoá srsRAN. Cụ thể gồm các nhóm sau:

### 2.2.1. Nhóm đặc trưng về tài nguyên vô tuyến (Radio Resource)

**Số Physical Resource Block được cấp phát (sum_granted_prbs)**: Đây là tổng số PRB mà trạm gốc thực sự cấp cho UE trong khoảng thời gian đo. Trong hệ thống LTE/5G, toàn bộ băng thông được chia thành các khối tài nguyên vật lý (PRB), mỗi PRB gồm 12 subcarrier, rộng 180 kHz, kéo dài 0.5 ms. Trong kịch bản ColO-RAN với băng thông 10 MHz, tổng có 50 PRB. Con số này phản ánh mức độ tài nguyên thực tế được sử dụng, liên quan trực tiếp đến throughput và loại traffic. Slice eMBB (download lớn, liên tục) thường chiếm nhiều PRB hơn so với URLLC hay MTC.

**Số PRB được yêu cầu (sum_requested_prbs)**: Là tổng số PRB mà UE yêu cầu từ bộ lập lịch. Sự khác biệt giữa PRB yêu cầu và PRB được cấp phản ánh mức độ tắc nghẽn và hiệu quả lập lịch. Nếu sum_requested_prbs >> sum_granted_prbs, nghĩa là UE bị hạn chế tài nguyên (resource-limited), thường là dấu hiệu của slice eMBB đang tranh chấp tài nguyên.

### 2.2.2. Nhóm đặc trưng về chất lượng liên kết vô tuyến (Link Quality)

**Chỉ số điều chế và mã hoá (average_mcs — Modulation and Coding Scheme)**: MCS là con số từ 0 đến 28 (trong LTE), trong đó giá trị cao hơn nghĩa là trạm gốc dùng sơ đồ điều chế cao hơn (từ QPSK ở MCS thấp đến 64-QAM ở MCS cao) kết hợp với tỷ lệ mã hoá cao hơn, cho phép truyền nhiều bit hơn trên mỗi ký hiệu vô tuyến. MCS được trạm gốc chọn dựa trên chất lượng kênh đo được — kênh tốt thì dùng MCS cao, kênh xấu thì dùng MCS thấp. Ý nghĩa phân loại slice: slice eMBB thường được ưu tiên MCS cao để tối đa throughput, trong khi URLLC có thể chấp nhận MCS thấp hơn để đảm bảo độ tin cậy truyền (BLER thấp), còn MTC thường có MCS rất thấp do UE IoT ở xa hoặc giao tiếp thưa thớt.

**Chỉ số chất lượng kênh đường xuống (dl_cqi — Downlink Channel Quality Indicator)**: CQI là số nguyên từ 0 đến 15, được UE báo cáo lên trạm gốc để cho biết chất lượng kênh đường xuống (gNB → UE) theo quan sát của UE. CQI = 0 nghĩa là kênh quá kém, không thể giải mã được; CQI = 15 nghĩa là kênh xuất sắc. Trạm gốc dùng CQI để chọn MCS phù hợp — đây là vòng phản hồi cơ bản của Adaptive Modulation and Coding (AMC). Trong phân loại slice, CQI phản ánh vị trí UE, điều kiện môi trường, và cả loại UE: thiết bị IoT (MTC) thường có CQI thấp vì nằm xa hoặc bên trong tòa nhà, trong khi UE di động (eMBB) thường có CQI biến động nhiều hơn.

**Tỷ số tín hiệu trên nhiễu đường lên (ul_snr — Uplink Signal-to-Noise Ratio)**: SNR đo bằng dB, phản ánh chất lượng kênh đường lên (UE → gNB). Giá trị cao nghĩa là kênh tốt. SNR đường lên quan trọng vì nó ảnh hưởng tới quyết định lập lịch đường lên và MCS đường lên. Với UE loại MTC (IoT) thường truyền rất ít, ul_snr có thể không xuất hiện thường xuyên; với URLLC yêu cầu truyền tin cậy, ul_snr cần duy trì trên ngưỡng nhất định.

### 2.2.3. Nhóm đặc trưng về lưu lượng (Traffic)

**Tốc độ bit truyền đường xuống (tx_brate — Transmit Bitrate)**: Là tốc độ bit thực tế mà trạm gốc truyền cho UE, tính bằng bit/giây, đo trong khoảng thời gian một chu kỳ KPM. Đây là thước đo throughput trực tiếp và nhạy cảm nhất để phân biệt loại slice: slice eMBB có tx_brate rất cao (hàng Mbps), URLLC có tx_brate thấp nhưng đều (vài chục đến vài trăm kbps), MTC có tx_brate cực thấp và ngắt quãng (rải rác kbps, nhiều khoảng = 0).

**Tốc độ bit nhận đường lên (rx_brate — Receive Bitrate)**: Tương tự nhưng đo đường lên (UE truyền lên gNB). Tỷ lệ rx/tx có thể phản ánh loại ứng dụng: video streaming (tx cao, rx thấp), video call (cân bằng), IoT sensing (rx cao hơn tx vì upload dữ liệu cảm biến).

**Số gói tin truyền và nhận (tx_pkts, rx_pkts)**: Là số lượng gói tin trong khoảng thời gian đo. Kết hợp với tốc độ bit, hai chỉ số này cho phép tính kích thước gói tin trung bình. Slice URLLC đặc trưng bởi gói nhỏ (125 bytes), tần suất thấp nhưng đều đặn; MTC cũng gói nhỏ nhưng tần suất cao hơn (30 gói/giây theo kịch bản ColO-RAN); eMBB có gói lớn (thường 1000–1500 bytes) và liên tục.

**Số lỗi truyền đường xuống và đường lên (tx_errors, rx_errors)**: Đây là số lượng gói tin bị lỗi (cần HARQ retransmission) hoặc bị loại bỏ. Tỷ lệ lỗi cao có thể phản ánh kênh kém (liên quan CQI thấp) hoặc tắc nghẽn bộ đệm. Với slice URLLC, số lỗi đặc biệt quan trọng vì độ tin cậy là yêu cầu cốt lõi. Các chỉ số lỗi có thể phân biệt một UE đang gặp sự cố kênh vô tuyến (lỗi do nhiễu) với một UE bị tắc nghẽn hàng đợi (lỗi do bộ đệm đầy).

### 2.2.4. Nhãn (Label)

**Chỉ số slice (slice_id)**: Nhận giá trị 0 (eMBB), 1 (MTC), 2 (URLLC). Đây là biến phụ thuộc mà mô hình ML cần dự đoán. Nhãn này biết trước vì được cấu hình trong kịch bản thực nghiệm.

### 2.2.5. Các biến cấu hình (không dùng làm feature)

Dataset còn chứa các cột như slice_prb (số PRB tối đa được phân bổ cho mỗi slice theo chính sách), scheduling_policy (0=RR, 1=Waterfilling, 2=PF), num_ues (số UE trong slice). Các cột này là cấu hình tĩnh của thí nghiệm, không phải đặc trưng đo được từ hoạt động mạng — nếu đưa vào mô hình sẽ gây "rò rỉ nhãn" (label leakage): mô hình sẽ học thuộc lòng cấu hình thay vì học pattern thực sự từ hành vi traffic.

## 2.3. Các đặc trưng phái sinh (Derived Features) có ý nghĩa phân loại cao

Ngoài các KPM đo trực tiếp, các tác giả của repo SliceWise — và thực tế từ phân tích bài báo ColO-RAN — nhận ra rằng một số đặc trưng phái sinh (feature engineering) giúp mô hình phân biệt slice tốt hơn đáng kể:

**Tỷ lệ cấp phát PRB (grant_ratio)**: Tính bằng sum_granted_prbs chia cho sum_requested_prbs. Con số này nằm trong khoảng [0, 1]: nếu bằng 1 nghĩa là UE được đáp ứng đầy đủ, nếu nhỏ hơn 1 nghĩa là bị hạn chế. Slice eMBB thường có grant_ratio thấp hơn vì nhu cầu lớn, trong khi URLLC và MTC (nhu cầu nhỏ) thường được cấp đủ, grant_ratio xấp xỉ 1.

**Hiệu suất sử dụng PRB (prb_efficiency hoặc bytes_per_prb)**: Tính bằng tx_brate chia cho sum_granted_prbs. Đặc trưng này cho biết mỗi PRB được sử dụng hiệu quả thế nào. Slice eMBB với MCS cao tận dụng từng PRB để truyền nhiều bit hơn, nên bytes_per_prb cao. Slice URLLC có MCS thấp hơn (ưu tiên độ tin cậy), bytes_per_prb trung bình. MTC với gói nhỏ, truyền thưa thớt, bytes_per_prb thường rất thấp.

**Tỷ lệ MCS trên CQI (mcs_cqi_ratio hoặc mcs_sinr_ratio)**: Tính bằng average_mcs chia cho dl_cqi. Trong trường hợp lý tưởng, trạm gốc sẽ chọn MCS tương xứng với CQI báo cáo. Nếu tỷ lệ này bất thường (MCS thấp dù CQI cao, hoặc ngược lại), có thể phản ánh chính sách lập lịch đặc biệt của từng loại slice — ví dụ URLLC chủ động dùng MCS thấp hơn khả năng kênh cho phép để đảm bảo BLER thấp.

**Kích thước gói tin trung bình (avg_packet_size)**: Tính bằng tx_brate chia cho tx_pkts (chuẩn hóa theo thời gian). Đây là đặc trưng phân biệt rất mạnh: eMBB có gói lớn (truyền file, video), URLLC và MTC có gói nhỏ (điều khiển, cảm biến). Tuy nhiên, URLLC gửi ít gói (10/giây), còn MTC gửi nhiều hơn (30/giây) — kết hợp hai thông tin này cho phép phân biệt hai slice này với nhau.

## 2.4. Tại sao bộ đặc trưng này đủ để phân loại slice?

Nhìn vào bản chất vật lý của ba loại slice, chúng tạo ra "dấu vân tay" (fingerprint) rất khác nhau trên các KPM:

Slice eMBB (Enhanced Mobile Broadband) phục vụ các ứng dụng cần băng thông lớn như phát trực tiếp video, tải tệp. Đặc trưng nhận dạng: tx_brate rất cao và ổn định (hàng Mbps), sum_granted_prbs nhiều, average_mcs cao, tx_pkts cao và gói lớn. CQI thường ở mức trung bình đến cao vì thiết bị di động thường ở vị trí có kết nối tốt.

Slice URLLC (Ultra-Reliable Low-Latency Communications) phục vụ các ứng dụng như điều khiển công nghiệp, xe tự lái, phẫu thuật từ xa — yêu cầu độ trễ cực thấp (<1 ms) và xác suất lỗi gói cực nhỏ (<10^-5). Đặc trưng nhận dạng: tx_brate thấp nhưng đều đặn (không có khoảng bằng 0 dài), gói tin nhỏ (125 bytes trong kịch bản ColO-RAN), tần suất thấp (10 gói/giây), tx_errors rất thấp. MCS có thể thấp hơn CQI cho phép vì ưu tiên tin cậy hơn tốc độ.

Slice MTC/mMTC (Massive Machine-Type Communications) phục vụ thiết bị IoT số lượng lớn như cảm biến môi trường, đồng hồ thông minh. Đặc trưng nhận dạng: tx_brate gần như bằng 0 phần lớn thời gian (truyền thưa thớt), khi có truyền thì gói rất nhỏ, ul_snr thấp do thiết bị ở xa hoặc trong nhà, tần suất gói cao hơn URLLC nhưng mỗi lần truyền rất ít dữ liệu (30 gói/giây, 125 bytes/gói trong kịch bản ColO-RAN).

---

# 3. ÁNH XẠ ĐẶC TRƯNG COLORAN SANG MÔI TRƯỜNG MÔ PHỎNG NS-3

## 3.1. Sự tương đồng kiến trúc giữa srsRAN/Colosseum và ns-3

Cả hai đều mô hình hóa protocol stack mạng di động đầy đủ từ lớp vật lý (PHY) đến lớp mạng (Network), bao gồm MAC scheduler, HARQ, AMC (Adaptive Modulation and Coding), và các cơ chế feedback từ UE lên trạm gốc. ns-3 có module LTE (lte-module) và module mmWave cho 5G NR, cả hai đều mô hình hóa đầy đủ các chỉ số KPM tương đương với những gì ColO-RAN thu thập từ srsRAN thật.

Sự khác biệt cốt lõi là: srsRAN trên Colosseum chạy trên phần cứng SDR thật với kênh RF được giả lập bằng FPGA (hardware-in-the-loop), còn ns-3 là mô phỏng sự kiện rời rạc (discrete-event simulation) hoàn toàn bằng phần mềm. Trong ns-3, kênh truyền được mô hình hóa bằng các model toán học (Friis propagation, Log-Distance Path Loss, Jakes fading...) thay vì phần cứng FPGA. Điều này tạo ra sự đánh đổi: ns-3 chạy nhanh hơn thực tế và dễ tạo nhiều kịch bản đa dạng, nhưng model kênh có thể ít chân thực hơn.

## 3.2. Bảng ánh xạ từng đặc trưng ColO-RAN sang ns-3

Dưới đây là ánh xạ từng đặc trưng trong dataset ColO-RAN sang các cơ chế tương đương trong ns-3 LTE module:

**sum_granted_prbs → ns3::LteEnbPhySapUser::DlSchedulingCallbackInfo::rbLen / UlSchedulingCallbackInfo**

Trong ns-3, số PRB cấp phát được ghi lại trong callback của bộ lập lịch. Module LTE của ns-3 có bộ lập lịch mặc định là PF (Proportional Fair), nhưng cũng có RR (Round Robin) và MT (Maximum Throughput). Mỗi lần scheduler gọi callback, có thể lấy được số RB (Resource Block) đã cấp cho từng UE trong mỗi TTI (Transmission Time Interval, 1 ms). Cộng dồn theo chu kỳ 100 ms cho ra sum_granted_prbs tương đương.

**average_mcs → ns3::LteEnbMac::DlSchedulingCallback → MCS index**

Trong ns-3, MCS được chọn tự động bởi module AMC (Adaptive Modulation and Coding, class LteAmc) dựa trên CQI mà UE báo cáo. Mỗi lần scheduler ra quyết định, MCS index cho mỗi UE có thể đọc qua PhySap callback. Trung bình các giá trị MCS trong 100 ms cho ra average_mcs tương đương.

**dl_cqi → ns3::LteEnbMac::ReportUlCqi / DlCqiInfo**

ns-3 mô phỏng đầy đủ cơ chế CQI feedback: UE đo SINR đường xuống, lượng hóa thành CQI (0–15) theo bảng tiêu chuẩn 3GPP, và báo cáo định kỳ lên eNB. Class LteUePhy và LteFfMacScheduler trong ns-3 xử lý cơ chế này. Có thể khai thác thông qua phương thức GetTypeId hoặc trace callback trên LteEnbMac.

**ul_snr → ns3::LteEnbPhy::UlSinrReport**

Tương tự CQI nhưng cho đường lên: eNB đo SINR của tín hiệu từ UE truyền lên. ns-3 tính toán SINR dựa trên model công suất phát, path loss, và nhiễu giao thoa. Có thể lấy qua callback UlSinrReport hoặc tương đương trong LteEnbPhy.

**tx_brate, rx_brate → ns3::FlowMonitor hoặc PacketSink / PacketSource statistics**

Đây là đặc trưng dễ thu thập nhất trong ns-3. Module FlowMonitor của ns-3 cho phép theo dõi chính xác số byte truyền/nhận trong từng khoảng thời gian cho từng luồng (flow) riêng biệt. Throughput được tính bằng totalRxBytes nhân 8 chia cho khoảng thời gian đo. Hoặc cũng có thể dùng callback Rx trực tiếp trên ứng dụng UdpClient/PacketSink.

**tx_pkts, rx_pkts → ns3::FlowMonitor::FlowStats::txPackets / rxPackets**

Trực tiếp từ FlowMonitor, đây là số gói tin đã truyền và nhận trong từng khoảng thời gian đo.

**tx_errors, rx_errors → HARQ retransmission counter / BLER**

ns-3 LTE module có cơ chế HARQ (Hybrid Automatic Repeat Request) mô phỏng đầy đủ. Số lần retransmit và Block Error Rate (BLER) có thể được lấy qua LteSpectrumPhy callback hoặc thống kê PhyTxEnd/PhyRxDrop. Lưu ý: trong ns-3 có tùy chọn tắt error model (CtrlErrorModelEnabled, DataErrorModelEnabled = false) để simulation chạy nhẹ hơn, nhưng khi đó tx_errors và rx_errors sẽ luôn bằng 0 — cần bật error model nếu muốn đặc trưng này có ý nghĩa.

## 3.3. Kịch bản sinh dữ liệu trong ns-3 để tái hiện ColO-RAN

Để tái hiện điều kiện của ColO-RAN trong ns-3 và sinh ra dataset có thể dùng để huấn luyện mô hình phân loại slice, cần thiết lập kịch bản mô phỏng với các tham số sau:

**Băng thông và cấu hình RAN**: Sử dụng băng thông 10 MHz (tương đương 50 PRB trong LTE) để khớp với kịch bản ColO-RAN. Trong ns-3 LTE, tham số này được đặt qua DlBandwidth và UlBandwidth của LteEnbDevice.

**Topology mạng**: 1 đến 7 eNB, mỗi eNB phục vụ 6 UE (2 eMBB + 2 MTC + 2 URLLC), tổng cộng phỏng theo tỷ lệ của ColO-RAN (7 BS × 6 UE mỗi loại = 42 UE). Vị trí UE phân bố ngẫu nhiên trong vòng 50 m quanh eNB (giống kịch bản "rome_static_medium" của ColO-RAN).

**Mô hình kênh truyền**: Trong ns-3 dùng Log-Distance Path Loss model với các tham số phù hợp môi trường đô thị (exponent = 3.5, reference distance = 1 m). Kết hợp với Friis space propagation và shadowing nếu muốn thêm biến đổi ngẫu nhiên.

**Mô hình traffic — eMBB**: Sử dụng UdpClient với kích thước gói 1400 bytes và tốc độ 4 Mbps (giống ColO-RAN). Đây là Constant Bit Rate (CBR) — truyền liên tục, đều đặn.

**Mô hình traffic — URLLC**: Sử dụng UdpClient với kích thước gói 125 bytes và tần suất 10 gói/giây (interval = 100 ms). Traffic này nhỏ và đều đặn, mô phỏng ứng dụng điều khiển công nghiệp.

**Mô hình traffic — MTC**: Sử dụng UdpClient với kích thước gói 125 bytes và tần suất 30 gói/giây (interval = 33 ms), nhưng chỉ truyền trong các khoảng thời gian ngắn (On-Off pattern) để mô phỏng UE IoT gửi dữ liệu cảm biến định kỳ rồi nghỉ. Hoặc dùng mô hình Poisson arrival với lambda = 30 gói/giây.

**Bộ lập lịch**: Chạy cả 3 chính sách để tái hiện 3 thư mục sched0/sched1/sched2 của dataset ColO-RAN: lập lịch Round-Robin (RrFfMacScheduler trong ns-3), Proportional Fair (PfFfMacScheduler), và một biến thể gần Waterfilling.

**Thời gian mô phỏng**: Chạy ít nhất 60–300 giây với chu kỳ thu thập KPM là 100 ms. Mỗi chu kỳ thu 1 bản ghi/UE, với 42 UE × 300 giây ÷ 0.1 giây/chu kỳ = 126.000 bản ghi tối đa — đủ để huấn luyện.

**Nhiều seed ngẫu nhiên**: Chạy mỗi kịch bản với ít nhất 10–20 seed khác nhau để đa dạng hóa vị trí UE, pha fading, thứ tự gói tin — tăng tính tổng quát hóa của mô hình.

---

# 4. QUY TRÌNH THU THẬP VÀ XỬ LÝ DỮ LIỆU

## 4.1. Thu thập trong ns-3

Trong mỗi chu kỳ 100 ms của mô phỏng, một hàm callback được đăng ký với Simulator::Schedule ghi lại toàn bộ KPM của từng UE vào file CSV. Mỗi hàng trong CSV tương ứng với một cặp (UE_id, timestamp), chứa đầy đủ các đặc trưng đã liệt kê ở trên cùng với nhãn slice đã biết từ cấu hình kịch bản. Việc ghi nhãn hoàn toàn xác định (deterministic): UE 0, 3, 6... → slice 0 (eMBB); UE 1, 4, 7... → slice 1 (MTC); UE 2, 5, 8... → slice 2 (URLLC). Không có sự không chắc chắn về nhãn — đây là supervised learning hoàn toàn sạch.

## 4.2. Tiền xử lý và feature engineering

Sau khi có dữ liệu thô, thực hiện các bước tiền xử lý sau:

Bước đầu tiên là loại bỏ các cột gây label leakage như slice_id tĩnh trong cấu hình, scheduling_policy, số lượng UE cố định — những thông tin này không thể quan sát được khi triển khai mô hình trong thực tế.

Bước thứ hai là loại bỏ hoặc xử lý các giá trị NaN và ngoại lệ (outlier). Trong một số chu kỳ, UE có thể không truyền dữ liệu (rx_pkts = 0, tx_brate = 0) — đây là hành vi bình thường của MTC nhưng cũng có thể là UE offline. Cần phân biệt hai trường hợp này.

Bước thứ ba là chuẩn hóa (normalization) cho các đặc trưng có đơn vị lớn như tx_brate (hàng Mbps) và ul_snr (dB). Sử dụng StandardScaler (z-score) hoặc MinMaxScaler tùy theo yêu cầu của từng thuật toán ML.

Bước thứ tư là tính các đặc trưng phái sinh: grant_ratio, bytes_per_prb, mcs_cqi_ratio, avg_packet_size như đã mô tả trong mục 2.3.

## 4.3. Phân chia dữ liệu

Vì dữ liệu có tính chất chuỗi thời gian (time-series), cần chú ý đặc biệt khi phân chia train/test. Nếu phân chia ngẫu nhiên theo hàng (row-wise), các mẫu liên tiếp từ cùng một UE có thể rơi vào cả train và test — tạo ra "data leakage theo thời gian" vì hai mẫu liên tiếp có KPM gần như giống nhau. Cách phân chia đúng là tách theo khoảng thời gian (time-based split): các mẫu từ phút 0–75% dùng để train, phút 75–100% dùng để test. Hoặc tách theo UE: một số UE hoàn toàn không xuất hiện trong train. Cách này kiểm tra khả năng tổng quát hóa của mô hình sang UE mới.

---

# 5. CÁC THUẬT TOÁN ML SỬ DỤNG VÀ SO SÁNH

## 5.1. Lý do chọn bài toán phân loại (Classification)

Đây là bài toán phân loại đa lớp (multiclass classification) với 3 lớp (eMBB/MTC/URLLC). Input là vector đặc trưng KPM của một UE trong một chu kỳ 100 ms; output là nhãn slice được dự đoán. Đây không phải bài toán hồi quy (regression), vì mục tiêu là xác định danh tính loại slice, không tính một giá trị liên tục.

## 5.2. Các model được so sánh

**XGBoost (Extreme Gradient Boosting)**: Thuật toán ensemble học máy dựa trên gradient boosting, xây dựng một dãy cây quyết định, trong đó mỗi cây mới tập trung vào sửa lỗi của cây trước. XGBoost nổi tiếng với hiệu quả cao trên dữ liệu dạng bảng (tabular data), xử lý tốt giá trị thiếu, và có khả năng cho biết tầm quan trọng của từng đặc trưng (feature importance) — rất hữu ích để giải thích kết quả trong luận văn. Trong benchmark của SliceWise trên dataset ColO-RAN, XGBoost đạt Accuracy = 0.96, ROC-AUC = 0.997.

**Random Forest**: Thuật toán ensemble dựa trên bagging — xây dựng nhiều cây quyết định độc lập trên các mẫu con ngẫu nhiên của dữ liệu, sau đó lấy đa số phiếu. Ổn định hơn XGBoost (ít overfitting hơn), dễ giải thích, và cũng cung cấp feature importance. ROC-AUC đạt 0.994 trong benchmark.

**LightGBM (Light Gradient Boosting Machine)**: Biến thể của gradient boosting do Microsoft phát triển, nhanh hơn XGBoost 20x nhờ kỹ thuật Gradient-based One-Side Sampling (GOSS) và Exclusive Feature Bundling (EFB). Phù hợp khi dataset lớn hoặc cần inference nhanh cho xApp realtime.

**Logistic Regression**: Model tuyến tính đơn giản, dùng làm baseline. Nếu Logistic Regression đã đạt accuracy cao (như 0.964 trong benchmark), điều đó cho thấy bài toán phân loại slice này không quá phức tạp và các đặc trưng KPM đã đủ phân biệt tốt.

**Mạng neural nhỏ (MLP — Multilayer Perceptron)**: Một mạng neural với 2–3 lớp ẩn có thể nắm bắt quan hệ phi tuyến phức tạp hơn giữa các đặc trưng. Phù hợp để so sánh xem liệu feature interaction phức tạp có đóng góp gì thêm so với các tree-based model không.

## 5.3. Tiêu chí đánh giá

**Accuracy**: Tỷ lệ dự đoán đúng trên tổng số mẫu. Phù hợp khi dataset cân bằng (số mẫu mỗi lớp xấp xỉ nhau).

**Precision, Recall, F1-score theo từng lớp**: Đặc biệt quan trọng để đánh giá riêng khả năng nhận dạng từng loại slice. Ví dụ: recall thấp cho lớp URLLC nghĩa là mô hình hay bỏ sót UE thuộc URLLC — điều này nguy hiểm vì URLLC cần được ưu tiên về latency.

**ROC-AUC (Receiver Operating Characteristic — Area Under Curve)**: Đo khả năng phân biệt các lớp theo nhiều ngưỡng quyết định khác nhau. ROC-AUC = 1.0 là hoàn hảo, = 0.5 là random. Dùng macro-average OvR (One-vs-Rest) cho đa lớp.

**Confusion Matrix**: Ma trận nhầm lẫn cho thấy cụ thể mô hình hay nhầm lẫn giữa cặp lớp nào. Đặc biệt hữu ích để giải thích kết quả trong luận văn: ví dụ nếu mô hình hay nhầm URLLC thành eMBB, điều đó gợi ý rằng hai slice này có đặc trưng KPM gần nhau hơn so với MTC.

**5-fold Cross Validation**: Đánh giá tổng quát hóa của mô hình bằng cách chia dữ liệu thành 5 phần, lần lượt dùng 4 phần train và 1 phần validate. Kết quả là mean ± std accuracy/AUC — cách đánh giá đáng tin cậy hơn là chỉ một lần train/test.

## 5.4. Kết quả kỳ vọng từ benchmark

Dựa trên kết quả của SliceWise trên cùng bộ dataset ColO-RAN (sau khi đã loại bỏ label leakage):

Logistic Regression đạt ROC-AUC khoảng 0.964, cho thấy ngay cả model tuyến tính đơn giản cũng phân loại được slice khá tốt nhờ các đặc trưng KPM có tính phân tách cao.

Random Forest và Decision Tree đạt ROC-AUC khoảng 0.994, gần hoàn hảo — điều này hợp lý vì các đặc trưng như tx_brate và tx_pkts đã đủ để phân biệt eMBB (high tx_brate) với MTC và URLLC (low tx_brate).

XGBoost đạt ROC-AUC cao nhất là 0.997 với accuracy 0.96 — là lựa chọn tốt nhất để xuất sang ONNX và triển khai trong xApp/Logic Module.

---

# 6. KẾT LUẬN PHẦN KỸ THUẬT

Toàn bộ phân tích trên cho thấy: việc phân loại slice eMBB/MTC/URLLC từ các đặc trưng KPM thu thập ở tầng MAC là bài toán khả thi cao với các thuật toán ML truyền thống. Sự khác biệt về tính chất traffic giữa ba loại slice (throughput cao và liên tục vs. gói nhỏ thưa thớt vs. gói nhỏ đều đặn) đã tạo ra "fingerprint" đặc trưng rõ ràng trên các chỉ số tx_brate, tx_pkts, sum_granted_prbs, và average_mcs — đủ để một model XGBoost đạt độ chính xác trên 96%.

Điểm đóng góp của khóa luận này so với repo SliceWise gốc nằm ở hai điểm: (1) dữ liệu huấn luyện được sinh ra từ môi trường mô phỏng ns-3 tự thiết kế, thay vì chỉ dùng dataset có sẵn — cho phép kiểm soát hoàn toàn kịch bản và dễ dàng mở rộng sang các tình huống mới; (2) mô hình sau khi train được tích hợp vào ns3-oran (NIST) như một Logic Module thực thi suy luận trong vòng lặp closed-loop của O-RAN Near-RT RIC — thể hiện toàn bộ pipeline từ sinh dữ liệu đến triển khai thực tế.
