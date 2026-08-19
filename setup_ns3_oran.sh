#!/usr/bin/env bash
# ============================================================
# setup_ns3_oran.sh — Copy custom module vào ns-3 và build
# Chạy TRONG distrobox ubuntu-box SAU KHI install_env.sh đã hoàn thành:
#   distrobox enter ubuntu-box
#   bash ~/thesis/setup_ns3_oran.sh
# ============================================================
set -euo pipefail

THESIS_DIR="$HOME/thesis"
NS3_DIR="$THESIS_DIR/ns-3"
ORAN_MODEL_DIR="$NS3_DIR/contrib/oran/model"
NS3_SCRATCH_DIR="$NS3_DIR/scratch"

echo "============================================================"
echo "  Setup ns3-oran với Custom Slice Classifier"
echo "============================================================"

# Kiểm tra ns-3 đã clone chưa
if [ ! -d "$NS3_DIR" ]; then
    echo "[ERROR] ns-3 chưa được clone tại $NS3_DIR"
    echo "  Hãy chạy install_env.sh trước"
    exit 1
fi

if [ ! -d "$ORAN_MODEL_DIR" ]; then
    echo "[ERROR] ns3-oran chưa được clone tại $NS3_DIR/contrib/oran"
    echo "  Hãy chạy install_env.sh trước"
    exit 1
fi

# ─── Bước 1: Copy Logic Module vào contrib/oran/model/ ─────
echo ""
echo ">>> [1/4] Copy OranLmSliceClassifier & Patch API..."
cp "$THESIS_DIR/oran-lm-slice-classifier.h"  "$ORAN_MODEL_DIR/"
cp "$THESIS_DIR/oran-lm-slice-classifier.cc" "$ORAN_MODEL_DIR/"

# Patch 1: .IsPending() → .IsRunning() (renamed in ns-3.36)
sed -i 's/\.IsPending()/.IsRunning()/g' "$ORAN_MODEL_DIR"/*.cc

# Patch 2: MakeEnumAccessor<T> → MakeEnumAccessor (API break in ns-3.36)
sed -i 's/MakeEnumAccessor<[^>]*>/MakeEnumAccessor/g' \
    "$ORAN_MODEL_DIR/oran-near-rt-ric.cc" \
    "$NS3_DIR/contrib/oran/helper/oran-helper.cc"

# Patch 4: GetObject<OranReportTrigger>() → this (fixes unaggregated Object pointer query)
sed -i 's/GetObject<OranReportTrigger>()/this/g' \
    "$ORAN_MODEL_DIR/oran-report-trigger.cc"

# Patch 5: Remove SetAttribute("Trigger", PointerValue(nullptr)) which fails in ns-3.36
sed -i 's/m_reporter->SetAttribute("Trigger", PointerValue(nullptr));//g' \
    "$ORAN_MODEL_DIR/oran-report-trigger.cc"

echo "    [OK] Copied and patched $ORAN_MODEL_DIR"




# ─── Bước 2: Patch CMakeLists.txt của ns3-oran ─────────────
echo ""
echo ">>> [2/4] Patch CMakeLists.txt để thêm file mới..."
CMAKE_FILE="$NS3_DIR/contrib/oran/CMakeLists.txt"

# Kiểm tra xem đã patch chưa
if grep -q "oran-lm-slice-classifier" "$CMAKE_FILE" 2>/dev/null; then
    echo "    [SKIP] CMakeLists.txt đã được patch"
else
    # Thêm source files vào danh sách trong CMakeLists.txt
    # Tìm dòng chứa oran-lm-lte-2-lte-onnx-handover (file mẫu ONNX của NIST)
    # và thêm file mới sau đó
    if grep -q "oran-lm-lte-2-lte-onnx-handover.cc" "$CMAKE_FILE"; then
        sed -i 's/oran-lm-lte-2-lte-onnx-handover\.cc/oran-lm-lte-2-lte-onnx-handover.cc\n    model\/oran-lm-slice-classifier.cc/' "$CMAKE_FILE"
        echo "    [OK] Thêm .cc vào CMakeLists.txt"
    else
        # Fallback: tìm dòng cuối của SOURCE_FILES và thêm vào
        sed -i '/model\/oran-lm\.cc/a\    model\/oran-lm-slice-classifier.cc' "$CMAKE_FILE"
        echo "    [OK] Thêm .cc vào CMakeLists.txt (fallback)"
    fi

    # Thêm header file
    if grep -q "oran-lm-lte-2-lte-onnx-handover.h" "$CMAKE_FILE"; then
        sed -i 's/oran-lm-lte-2-lte-onnx-handover\.h/oran-lm-lte-2-lte-onnx-handover.h\n    model\/oran-lm-slice-classifier.h/' "$CMAKE_FILE"
        echo "    [OK] Thêm .h vào CMakeLists.txt"
    else
        sed -i '/model\/oran-lm\.h/a\    model\/oran-lm-slice-classifier.h' "$CMAKE_FILE"
        echo "    [OK] Thêm .h vào CMakeLists.txt (fallback)"
    fi

    echo "    [OK] CMakeLists.txt patched"
fi

# ─── Bước 3: Copy scenario vào scratch/ ────────────────────
echo ""
echo ">>> [3/4] Copy simulation scenario vào ns-3/scratch/..."
cp "$THESIS_DIR/slice-classification-sim.cc" "$NS3_SCRATCH_DIR/"
echo "    [OK] Copied to $NS3_SCRATCH_DIR/slice-classification-sim.cc"

# Copy ONNX model nếu đã train
if [ -f "$THESIS_DIR/ml/models/slice_classifier.onnx" ]; then
    cp "$THESIS_DIR/ml/models/slice_classifier.onnx" "$NS3_SCRATCH_DIR/"
    echo "    [OK] Copied ONNX model to scratch/"
else
    echo "    [WARN] ONNX model chưa có — hãy train trước:"
    echo "           python3 ~/thesis/ml/train_slice_classifier.py"
fi

# ─── Bước 4: Build lại ns-3 ────────────────────────────────
echo ""
echo ">>> [4/4] Build ns-3 với module mới..."
cd "$NS3_DIR"

./ns3 configure \
    --enable-examples \
    --enable-tests \
    -- -DONNXRUNTIME_ROOT=/usr/local \
    2>&1 | grep -E "(Enabled|Disabled|ONNX|oran|ERROR|WARNING)" | head -30

echo "  Building..."
if ./ns3 build -j$(nproc) 2>&1 | tail -10; then
    echo ""
    echo "============================================================"
    echo "  [DONE] Build thành công!"
    echo ""
    echo "  Để chạy simulation:"
    echo "  cd ~/thesis/ns-3"
    echo "  ./ns3 run \"slice-classification-sim --nUe=9 --simTime=30\""
    echo ""
    echo "  Để xem log chi tiết:"
    echo "  NS_LOG=\"OranLmSliceClassifier=info\" \\"
    echo "  ./ns3 run \"slice-classification-sim\""
    echo "============================================================"
else
    echo ""
    echo "[ERROR] Build thất bại!"
    echo "Kiểm tra lỗi ở trên và xem hướng dẫn sửa trong:"
    echo "  ~/thesis/docs/troubleshooting.md"
    exit 1
fi
