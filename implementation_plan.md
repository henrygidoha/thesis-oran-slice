# Khóa luận: A ML-based Network Slice Classification — Kế hoạch triển khai mô phỏng

## Mô tả tổng quan

Mục tiêu: Xây dựng hệ thống **phân loại slice mạng** (eMBB / URLLC / MTC) bằng ML, hoàn toàn trên mô phỏng phần mềm, không cần phần cứng SDR.

**Môi trường**: Distrobox Ubuntu 22.04 (`ubuntu-box`) — đã xác nhận chạy

---

## Kiến trúc đề xuất

```
ColO-RAN Dataset (Public, ~42 UE, 7 BS)   ←── Nguồn dữ liệu uy tín (TMC 2022)
        ↓
  Python ML Pipeline (offline training)
  - XGBoost / Random Forest / MLP
  - Feature engineering (prb, mcs, cqi, throughput...)
  - Export sang ONNX
        ↓
  ns3-oran (NIST) — mô phỏng closed-loop
  - ns-3 RAN simulation (LTE/5G scenario)
  - OranLm custom (Logic Module gọi ONNX)
  - In kết quả phân loại thời gian thực trong simulation
```

**Ưu điểm**: Không cần RIC container ngoài (như OSC RIC), không cần Docker phức tạp, chạy hoàn toàn trong distrobox.

---

## GIAI ĐOẠN 1 — Cài đặt môi trường (trong ubuntu-box)

### Bước 1: Vào distrobox ubuntu-box
```bash
distrobox enter ubuntu-box
```

### Bước 2: Cài dependencies ns-3 + Python ML
```bash
sudo apt update && sudo apt install -y \
    git cmake g++ ninja-build python3 python3-pip python3-dev \
    libsqlite3-dev libboost-all-dev libxml2-dev \
    libssl-dev libgtk-3-dev pkg-config \
    wget unzip

# Python ML
pip3 install numpy pandas scikit-learn xgboost lightgbm \
    matplotlib seaborn joblib onnx skl2onnx onnxruntime \
    jupyter notebook
```

### Bước 3: Cài ONNX Runtime C++ library (để ns3-oran gọi ONNX)
```bash
# ONNX Runtime v1.16.3 (tương thích Ubuntu 22.04, ns-3)
wget https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz
tar -xzf onnxruntime-linux-x64-1.16.3.tgz
sudo cp -r onnxruntime-linux-x64-1.16.3/include/* /usr/local/include/
sudo cp -r onnxruntime-linux-x64-1.16.3/lib/* /usr/local/lib/
sudo ldconfig
```

### Bước 4: Clone và build ns-3 + ns3-oran
```bash
mkdir -p ~/thesis && cd ~/thesis

# ns-3.38 (phiên bản ổn định, tương thích ns3-oran)
git clone https://gitlab.com/nsnam/ns-3-dev.git --branch ns-3.38 ns-3
cd ns-3

# Clone ns3-oran vào thư mục contrib
git clone https://github.com/usnistgov/ns3-oran.git contrib/oran

# Configure + build với ONNX
./ns3 configure --enable-examples --enable-tests \
    -DONNXRUNTIME_ROOT=/usr/local
./ns3 build -j$(nproc)

# Kiểm tra build thành công
./ns3 run "oran-lte-2-lte-onnx-handover --help" 2>&1 | head -5
```

---

## GIAI ĐOẠN 2 — Lấy dataset và train model ML

### Bước 5: Download ColO-RAN Dataset (public, peer-reviewed)
```bash
cd ~/thesis
git clone https://github.com/wineslab/colosseum-oran-coloran-dataset.git dataset
ls dataset/rome_static_medium/
# → sched0/, sched1/, sched2/   (3 chính sách lập lịch)
```

**Cấu trúc dataset** (đã xác nhận từ README):
- 7 Base Stations, 42 UEs
- 3 slice types: eMBB (slice 0), MTC (slice 1), URLLC (slice 2)  
- Traffic: eMBB=4Mbps CBR, MTC=30pkt/s Poisson, URLLC=10pkt/s Poisson
- 3 scheduling policies: Round-Robin / Waterfilling / PF

### Bước 6: Pipeline train ML (Python)

**File `~/thesis/ml/train_slice_classifier.py`**:
```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
import joblib, os, glob

# Load tất cả CSV từ 3 chính sách scheduling
dfs = []
for sched in ['sched0', 'sched1', 'sched2']:
    pattern = f"../dataset/rome_static_medium/{sched}/*.csv"
    for f in glob.glob(pattern):
        df = pd.read_csv(f)
        dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
print(f"Tổng mẫu: {len(data)}")
print(data.columns.tolist())

# --- Feature selection (loại bỏ các cột gây label leakage) ---
# KHÔNG dùng: imsi, rnti, slice_id, slice_prb tĩnh, scheduling_policy
FEATURES = ['prb_usage', 'average_mcs', 'tx_brate', 'rx_brate',
            'tx_pkts', 'rx_pkts', 'dl_cqi', 'ul_snr']
LABEL = 'slice_id'  # 0=eMBB, 1=MTC, 2=URLLC

# Feature engineering
data['grant_ratio']  = data['prb_usage'] / (data['prb_usage'].max() + 1e-9)
data['mcs_cqi_ratio'] = data['average_mcs'] / (data['dl_cqi'] + 1e-9)
data['byte_per_prb'] = data['tx_brate'] / (data['prb_usage'] + 1e-9)

FEATURES += ['grant_ratio', 'mcs_cqi_ratio', 'byte_per_prb']
X = data[FEATURES].fillna(0).astype(np.float32)
y = data[LABEL].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# --- Model 1: XGBoost ---
xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=6,
    use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_train, y_train)

# --- Model 2: Random Forest ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# --- Đánh giá ---
for name, model in [("XGBoost", xgb_model), ("RandomForest", rf_model)]:
    y_pred = model.predict(X_test)
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred,
        target_names=['eMBB', 'MTC', 'URLLC']))

# --- Export XGBoost sang ONNX (để dùng trong ns3-oran) ---
os.makedirs("models", exist_ok=True)
init_types = [('float_input', FloatTensorType([None, len(FEATURES)]))]
onnx_model = to_onnx(xgb_model, X_train[:1].values, initial_types=init_types)
with open("models/slice_classifier.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("\n[OK] Exported: models/slice_classifier.onnx")

# Lưu cả sklearn model để dùng trong Python xApp
joblib.dump(xgb_model, "models/slice_classifier.pkl")
joblib.dump(FEATURES, "models/feature_list.pkl")
```

```bash
cd ~/thesis && mkdir ml && cd ml
# Chạy training
python3 train_slice_classifier.py
```

---

## GIAI ĐOẠN 3 — Viết ns-3 simulation với OranLm slice classifier

### Bước 7: Tạo custom Logic Module gọi model ONNX

**File: `~/thesis/ns-3/contrib/oran/model/oran-lm-slice-classifier.h`**
```cpp
#pragma once
#include "oran-lm.h"
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>

namespace ns3 {

class OranLmSliceClassifier : public OranLm {
public:
  static TypeId GetTypeId(void);
  OranLmSliceClassifier();
  ~OranLmSliceClassifier() override;
  void LoadModel(const std::string& modelPath);
  
protected:
  Ptr<OranCommand> Run(
    Ptr<OranReport> report,
    Ptr<OranNearRtRic> ric) override;

private:
  std::string SliceLabel(int64_t id);
  Ort::Env m_env;
  Ort::Session* m_session;
  std::vector<const char*> m_inputNames;
  std::vector<const char*> m_outputNames;
  bool m_modelLoaded;
};

} // namespace ns3
```

### Bước 8: Scenario mô phỏng 3 loại UE traffic

**File: `~/thesis/ns-3/scratch/slice-classification-sim.cc`**
```cpp
// Mô phỏng: 3 nhóm UE (eMBB / URLLC / MTC) → RIC thu KPM → 
// Logic Module (ML) phân loại slice → log kết quả
#include "ns3/core-module.h"
#include "ns3/lte-module.h"
#include "ns3/oran-module.h"
// ... (xem file đầy đủ trong ~/thesis/scratch/)
```

---

## Cấu trúc thư mục cuối cùng

```
~/thesis/
├── dataset/               # ColO-RAN dataset (public)
│   └── rome_static_medium/
│       ├── sched0/        # CSV: Round-Robin
│       ├── sched1/        # CSV: Waterfilling  
│       └── sched2/        # CSV: Prop. Fair
├── ml/
│   ├── train_slice_classifier.py
│   ├── models/
│   │   ├── slice_classifier.onnx   ← dùng trong ns-3
│   │   └── slice_classifier.pkl    ← dùng trong Python xApp
│   └── evaluation/
│       ├── confusion_matrix.png
│       └── roc_curves.png
└── ns-3/
    ├── contrib/oran/      # ns3-oran (NIST)
    │   └── model/oran-lm-slice-classifier.{h,cc}   ← code mới
    └── scratch/
        └── slice-classification-sim.cc  ← kịch bản mô phỏng
```

---

## Kiểm tra (Verification Plan)

### Tự động
```bash
# Test build ns3-oran sẵn có
cd ~/thesis/ns-3
./ns3 run "oran-data-repository-example"

# Chạy simulation slice classification
./ns3 run "slice-classification-sim"
```

### Kết quả kỳ vọng
- Accuracy ≥ 0.92 (theo benchmark SliceWise/ColO-RAN)
- Simulation log: mỗi UE được gán nhãn slice đúng ≥ 90%
- Thời gian inference per UE < 1ms trong ns-3

---

## Câu hỏi mở cần bạn xác nhận

> [!IMPORTANT]
> **Câu hỏi 1**: Tên cột trong dataset ColO-RAN — cần bạn chạy `head -5` 1 file CSV để xác nhận tên chính xác (prb_usage, average_mcs... có thể khác tên tôi dùng ở trên).

> [!IMPORTANT]
> **Câu hỏi 2**: Bạn muốn **chỉ dùng dataset ColO-RAN có sẵn** (nhanh, uy tín) hay **muốn tự sinh thêm data bằng ns-3** (mất nhiều thời gian hơn nhưng đóng góp gốc nhiều hơn)?

> [!NOTE]
> **Lưu ý RAM**: ns-3 + ONNX cần ~4GB RAM khi chạy simulation. Ubuntu-box của bạn có đủ không?
