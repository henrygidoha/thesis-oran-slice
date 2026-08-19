# Hướng dẫn thực thi — Khóa luận ML Slice Classification

## Tổng quan file đã tạo

```
~/thesis/
├── install_env.sh            ← Script cài môi trường (chạy trong distrobox)
├── get_dataset.sh            ← Script tải ColO-RAN dataset
├── setup_ns3_oran.sh         ← Script tích hợp + build ns-3
├── oran-lm-slice-classifier.h   ← Logic Module header (ns3-oran)
├── oran-lm-slice-classifier.cc  ← Logic Module implementation
├── slice-classification-sim.cc  ← Kịch bản mô phỏng ns-3
├── ml/
│   └── train_slice_classifier.py  ← Python ML training pipeline
└── docs/
    └── troubleshooting.md    ← Xử lý lỗi thường gặp
```

---

## BƯỚC 1 — Tải dataset (chạy trên host, ngoài distrobox)

```bash
bash ~/thesis/get_dataset.sh
```

Tải `colosseum-oran-coloran-dataset` từ GitHub (WiNES Lab / Northeastern).
Kết quả: `~/thesis/dataset/rome_static_medium/sched0,sched1,sched2/*.csv`

---

## BƯỚC 2 — Cài môi trường (chạy trong distrobox ubuntu-box)

```bash
# Vào distrobox
distrobox enter ubuntu-box

# Chạy script cài đặt (lần đầu ~15-30 phút do clone ns-3 + build)
bash ~/thesis/install_env.sh
```

Script sẽ:
- Cài `g++, cmake, boost, libxml2...`
- Cài `xgboost, scikit-learn, onnxruntime, skl2onnx...` (Python)
- Download + cài **ONNX Runtime C++ v1.16.3**
- Clone **ns-3.38** + **ns3-oran (NIST)**
- Build ns-3 lần đầu

---

## BƯỚC 3 — Train ML model (trong distrobox)

```bash
# Vẫn ở trong distrobox ubuntu-box
python3 ~/thesis/ml/train_slice_classifier.py
```

Script sẽ:
1. Load CSV từ 3 thư mục `sched0/1/2` → gộp ~70k+ mẫu
2. Feature engineering (prb_usage, mcs, cqi, throughput + derived)
3. Train 4 model: **XGBoost, RandomForest, LightGBM, LogisticRegression**
4. In bảng so sánh Accuracy + ROC-AUC
5. Vẽ biểu đồ → `ml/evaluation/model_evaluation.png`
6. Export best model → `ml/models/slice_classifier.onnx`

> **Lưu ý**: Nếu tên cột CSV không khớp, xem log lỗi → chỉnh `CANDIDATE_FEATURES`  
> trong `train_slice_classifier.py`. Xem [troubleshooting.md](file:///home/henry/thesis/docs/troubleshooting.md)

---

## BƯỚC 4 — Tích hợp vào ns-3 và build (trong distrobox)

```bash
bash ~/thesis/setup_ns3_oran.sh
```

Script sẽ:
- Copy `oran-lm-slice-classifier.{h,cc}` → `ns-3/contrib/oran/model/`
- Patch `CMakeLists.txt` (thêm file mới vào danh sách build)
- Copy `slice-classification-sim.cc` → `ns-3/scratch/`
- Copy `slice_classifier.onnx` → `ns-3/scratch/`
- Build lại ns-3

---

## BƯỚC 5 — Chạy simulation (trong distrobox)

```bash
cd ~/thesis/ns-3

# Chạy cơ bản (9 UE: 3 eMBB + 3 MTC + 3 URLLC, 30 giây)
./ns3 run "slice-classification-sim --nUe=9 --simTime=30"

# Chạy với log chi tiết hơn
NS_LOG="OranLmSliceClassifier=info:SliceClassificationSim=info" \
./ns3 run "slice-classification-sim --nUe=9 --simTime=60"

# Tăng số UE để kiểm tra khả năng scale
./ns3 run "slice-classification-sim --nUe=21 --simTime=60"
```

**Output kỳ vọng:**
```
=== GROUND TRUTH SLICE ASSIGNMENT ===
  UE  0 → eMBB (0)
  UE  1 → eMBB (0)
  UE  2 → eMBB (0)
  UE  3 → MTC  (1)
  ...

[SliceClassifier | t=2.000s]  E2Node=0  Predicted Slice: eMBB (0)  [Total: 1]
[SliceClassifier | t=2.500s]  E2Node=1  Predicted Slice: eMBB (0)  [Total: 2]
[SliceClassifier | t=2.000s]  E2Node=3  Predicted Slice: MTC  (1)  [Total: 3]
...
```

---

## Kết quả cho báo cáo khóa luận

| Artifact | Đường dẫn |
|---|---|
| Biểu đồ so sánh model | [ml/evaluation/model_evaluation.png](file:///home/henry/thesis/ml/evaluation/model_evaluation.png) |
| Model metadata/kết quả | `ml/models/metadata.json` |
| ONNX model | `ml/models/slice_classifier.onnx` |
| Database mô phỏng | `ns-3/oran-slice-data.db` |

---

## Cấu trúc luận văn gợi ý

```
Chương 3: Methodology
  3.1. Dataset: ColO-RAN (trích dẫn Polese et al., TMC 2022)
  3.2. Feature Engineering (prb_usage, mcs, cqi, throughput...)
  3.3. Models: XGBoost (chính), RF, LightGBM (so sánh)
  3.4. O-RAN Architecture (ns3-oran NIST)

Chương 4: Results
  4.1. Bảng so sánh Accuracy / ROC-AUC (4 model)
  4.2. Confusion Matrix (best model)
  4.3. Feature Importance
  4.4. Simulation: kết quả phân loại real-time trong ns-3
```
