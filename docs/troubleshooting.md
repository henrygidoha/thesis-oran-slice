# Troubleshooting — Khóa luận ML Slice Classification

## Lỗi thường gặp và cách sửa

---

### 1. `ONNX Runtime không tìm thấy` khi configure ns-3

**Lỗi:**
```
Could NOT find ONNXRuntime (missing: ONNXRUNTIME_INCLUDE_DIR ONNXRUNTIME_LIBRARY)
```

**Sửa:**
```bash
# Kiểm tra đã cài chưa
ls /usr/local/include/onnxruntime_cxx_api.h
ls /usr/local/lib/libonnxruntime.so

# Nếu thiếu, cài lại:
wget https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz
tar -xzf onnxruntime-linux-x64-1.16.3.tgz -C $HOME/
sudo cp -r ~/onnxruntime-linux-x64-1.16.3/include/* /usr/local/include/
sudo cp -r ~/onnxruntime-linux-x64-1.16.3/lib/*     /usr/local/lib/
sudo ldconfig

# Configure lại ns-3 với đường dẫn rõ ràng
cd ~/thesis/ns-3
./ns3 configure --cmake-extra-defines="ONNXRUNTIME_ROOT=/usr/local"
```

---

### 2. `Dataset không tìm thấy` khi chạy training

**Lỗi:**
```
FileNotFoundError: Không tìm thấy dataset tại: .../rome_static_medium
```

**Sửa:**
```bash
bash ~/thesis/get_dataset.sh
```

---

### 3. Tên cột CSV không khớp với code Python

**Vấn đề:** Dataset ColO-RAN có thể dùng tên cột khác nhau tùy phiên bản.

**Kiểm tra tên cột thực tế:**
```bash
# Xem 5 dòng đầu của 1 CSV bất kỳ
head -2 ~/thesis/dataset/rome_static_medium/sched0/*.csv | head -5
```

**Sửa trong `train_slice_classifier.py`:**
Tìm `CANDIDATE_FEATURES` và điều chỉnh tên cột cho khớp với output của lệnh trên.

---

### 4. `OranLmSliceClassifier: Không thể load ONNX model`

**Nguyên nhân:** File `.onnx` chưa được copy hoặc sai đường dẫn.

**Sửa:**
```bash
# Train model trước
python3 ~/thesis/ml/train_slice_classifier.py

# Copy model vào scratch/
cp ~/thesis/ml/models/slice_classifier.onnx ~/thesis/ns-3/scratch/

# Chạy với đường dẫn rõ ràng
cd ~/thesis/ns-3
./ns3 run "slice-classification-sim --modelPath=scratch/slice_classifier.onnx"
```

---

### 5. Build ns-3 lỗi `undefined reference to OranLmSliceClassifier`

**Nguyên nhân:** `CMakeLists.txt` chưa thêm file mới.

**Sửa thủ công:**
```bash
nano ~/thesis/ns-3/contrib/oran/CMakeLists.txt
```
Tìm block `SOURCE_FILES` (hoặc `model/oran-lm.cc`) và thêm:
```cmake
model/oran-lm-slice-classifier.cc
```
Tìm block `HEADER_FILES` và thêm:
```cmake
model/oran-lm-slice-classifier.h
```

---

### 6. ns-3 build báo lỗi `#include "oran-lm-slice-classifier.h" not found`

**Sửa:**
Đảm bảo file `.h` nằm đúng vị trí:
```bash
ls ~/thesis/ns-3/contrib/oran/model/oran-lm-slice-classifier.h
# Nếu không có:
cp ~/thesis/oran-lm-slice-classifier.h ~/thesis/ns-3/contrib/oran/model/
```

---

### 7. Python `skl2onnx` lỗi với XGBoost

**Lỗi:**
```
TypeError: No converter for scikit-learn XGBClassifier
```

**Sửa:**
```bash
pip3 install --upgrade onnxmltools skl2onnx xgboost
# Hoặc dùng XGBoost native ONNX export:
```
```python
# Trong train_slice_classifier.py, thay phần export ONNX bằng:
xgb_model.save_model("models/slice_classifier.json")
# Rồi convert bằng onnxmltools:
import onnxmltools
from onnxmltools.convert import convert_xgboost
from onnxconverter_common.data_types import FloatTensorType
onnx_model = convert_xgboost(xgb_model, initial_types=[
    ('float_input', FloatTensorType([None, len(FINAL_FEATURES)]))])
```

---

### 8. Distrobox: lệnh `sudo` không hoạt động

**Giải pháp:**
```bash
# Trong distrobox ubuntu-box, sudo thường hoạt động mà không cần password
# Nếu vẫn lỗi, thêm user vào sudoers trong distrobox:
distrobox enter ubuntu-box -- sudo usermod -aG sudo $USER
```

---

## Kiểm tra nhanh môi trường

```bash
# Trong distrobox ubuntu-box
distrobox enter ubuntu-box

# 1. Python
python3 -c "import xgboost, sklearn, onnxruntime; print('OK')"

# 2. ONNX Runtime C++
ls /usr/local/lib/libonnxruntime.so && echo "ONNX C++ OK"

# 3. ns-3
cd ~/thesis/ns-3 && ./ns3 run "scratch/hello-simulator" 2>/dev/null && echo "ns-3 OK"

# 4. ns3-oran example
./ns3 run "oran-data-repository-example" && echo "ns3-oran OK"
```
