#!/usr/bin/env bash
# ============================================================
# install_env.sh — Cài môi trường khóa luận Slice Classification
# Chạy TRONG distrobox ubuntu-box:
#   distrobox enter ubuntu-box
#   bash ~/thesis/install_env.sh
# ============================================================
set -euo pipefail

THESIS_DIR="$HOME/thesis"
NS3_VERSION="ns-3.36"
ONNX_VERSION="1.16.3"

echo "============================================================"
echo "  Slice Classification Thesis — Environment Setup"
echo "  Target: ubuntu-box (Ubuntu 22.04)"
echo "============================================================"

# ─── Bước 1: System packages ───────────────────────────────
echo ""
echo ">>> [1/6] Cài system packages..."
sudo apt-get update -qq
sudo apt-get install -y \
    git cmake g++ ninja-build python3 python3-pip python3-dev \
    libsqlite3-dev libboost-all-dev libxml2-dev libssl-dev \
    libgtk-3-dev pkg-config gir1.2-gtk-3.0 \
    wget unzip tar gawk \
    python3-numpy python3-scipy

echo "    [OK] System packages installed"

# ─── Bước 2: Python ML packages ────────────────────────────
echo ""
echo ">>> [2/6] Cài Python ML packages..."
pip3 install --quiet --upgrade pip
pip3 install --quiet \
    numpy pandas scikit-learn \
    xgboost lightgbm \
    matplotlib seaborn \
    joblib \
    onnx skl2onnx onnxruntime \
    jupyter notebook \
    tqdm

echo "    [OK] Python packages installed"

# ─── Bước 3: ONNX Runtime C++ library ─────────────────────
echo ""
echo ">>> [3/6] Cài ONNX Runtime C++ v${ONNX_VERSION}..."
ONNX_DIR="$HOME/onnxruntime-linux-x64-${ONNX_VERSION}"
ONNX_TAR="onnxruntime-linux-x64-${ONNX_VERSION}.tgz"

if [ ! -d "$ONNX_DIR" ]; then
    wget -q --show-progress \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/${ONNX_TAR}" \
        -O "/tmp/${ONNX_TAR}"
    tar -xzf "/tmp/${ONNX_TAR}" -C "$HOME/"
    rm "/tmp/${ONNX_TAR}"
fi

sudo cp -r "$ONNX_DIR/include/"* /usr/local/include/
sudo cp -r "$ONNX_DIR/lib/"*     /usr/local/lib/
sudo ldconfig
echo "    [OK] ONNX Runtime C++ installed to /usr/local"

# ─── Bước 4: Clone ns-3 ────────────────────────────────────
echo ""
echo ">>> [4/6] Clone ns-3 (${NS3_VERSION})..."
NS3_DIR="$THESIS_DIR/ns-3"

if [ ! -d "$NS3_DIR" ]; then
    git clone --quiet --depth 1 \
        https://gitlab.com/nsnam/ns-3-dev.git \
        --branch ${NS3_VERSION} \
        "$NS3_DIR"
    echo "    [OK] ns-3 cloned"
else
    echo "    [SKIP] ns-3 already exists at $NS3_DIR"
fi

# ─── Bước 5: Clone ns3-oran ────────────────────────────────
echo ""
echo ">>> [5/6] Clone ns3-oran (NIST)..."
ORAN_DIR="$NS3_DIR/contrib/oran"

if [ ! -d "$ORAN_DIR" ]; then
    git clone --quiet \
        https://github.com/usnistgov/ns3-oran.git \
        "$ORAN_DIR"
    echo "    [OK] ns3-oran cloned"
else
    echo "    [SKIP] ns3-oran already exists"
fi

# Patch API compatibility (IsPending -> IsRunning) for ns-3
echo "    [PATCH] Patching ns3-oran API compatibility..."
grep -l "IsPending" "$ORAN_DIR"/model/*.cc 2>/dev/null | xargs -r sed -i 's/\.IsPending()/\.IsRunning()/g' || true

# ─── Bước 6: Build ns-3 + ns3-oran + ONNX ─────────────────
echo ""
echo ">>> [6/6] Build ns-3 (có thể mất 5-15 phút)..."
cd "$NS3_DIR"

./ns3 configure \
    --enable-examples \
    --enable-tests \
    -- -DONNXRUNTIME_ROOT=/usr/local \
    2>&1 | tail -20

./ns3 build -j$(nproc) 2>&1 | tail -30

echo ""
echo "============================================================"
echo "  [DONE] Môi trường cài đặt thành công!"
echo ""
echo "  Bước tiếp theo:"
echo "  1. cd ~/thesis && python3 ml/train_slice_classifier.py"
echo "  2. cp ml/models/slice_classifier.onnx ns-3/scratch/"
echo "  3. cd ns-3 && ./ns3 run 'slice-classification-sim'"
echo "============================================================"
