#!/usr/bin/env bash
# ============================================================
# get_dataset.sh — Tải ColO-RAN dataset (bắt buộc để train)
# Chạy bên ngoài distrobox (hoặc bên trong đều được):
#   bash ~/thesis/get_dataset.sh
# ============================================================
set -euo pipefail

THESIS_DIR="$HOME/thesis"
DATASET_DIR="$THESIS_DIR/dataset"

echo "============================================================"
echo "  Tải ColO-RAN Dataset (Northeastern University / WiNES Lab)"
echo "  Paper: Polese et al., IEEE TMC 2022"
echo "  License: GPL-3.0"
echo "============================================================"

if [ -d "$DATASET_DIR/rome_static_medium" ]; then
    echo "[SKIP] Dataset đã tồn tại tại $DATASET_DIR"
    echo "       Xóa thư mục nếu muốn tải lại: rm -rf $DATASET_DIR"
    exit 0
fi

echo ""
echo ">>> Cloning wineslab/colosseum-oran-coloran-dataset..."
echo "    (khoảng ~50-200MB tùy số lượng CSV)"
echo ""

git clone \
    https://github.com/wineslab/colosseum-oran-coloran-dataset.git \
    "$DATASET_DIR"

echo ""
echo "============================================================"
echo "  [DONE] Dataset đã tải về: $DATASET_DIR"
echo ""
echo "  Cấu trúc:"
find "$DATASET_DIR/rome_static_medium" -name "*.csv" | head -10 | \
    while read f; do echo "    $f"; done
echo ""
echo "  Bước tiếp theo:"
echo "    distrobox enter ubuntu-box"
echo "    bash ~/thesis/install_env.sh         # nếu chưa cài"
echo "    python3 ~/thesis/ml/train_slice_classifier.py"
echo "============================================================"
