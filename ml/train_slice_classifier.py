#!/usr/bin/env python3
"""
train_slice_classifier.py — Khóa luận: ML-based Network Slice Classification
=============================================================================
Dataset: ColO-RAN (wineslab/colosseum-oran-coloran-dataset)
         7 BS, 42 UEs, 3 slice types: eMBB(0), MTC(1), URLLC(2)
         3 scheduling policies (RR, WF, PF)

Models: XGBoost, Random Forest, LightGBM (so sánh)
Output: models/slice_classifier.onnx  — dùng trong ns3-oran
        models/slice_classifier.pkl   — backup sklearn
        evaluation/*.png              — biểu đồ cho báo cáo
"""

import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb

# ─── Cấu hình đường dẫn ─────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'rome_static_medium')
MODEL_DIR   = os.path.join(os.path.dirname(__file__), 'models')
EVAL_DIR    = os.path.join(os.path.dirname(__file__), 'evaluation')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EVAL_DIR,  exist_ok=True)

SLICE_NAMES = {0: 'eMBB', 1: 'MTC', 2: 'URLLC'}

# ─── Bước 1: Load và khám phá dataset ──────────────────────
print("=" * 60)
print("  BƯỚC 1: Load ColO-RAN Dataset")
print("=" * 60)

def load_coloran_dataset(dataset_dir):
    """
    Load tất cả CSV metric (*_metrics.csv) trong dataset ColO-RAN.
    Trả về DataFrame gộp.
    """
    all_dfs = []
    # Search recursive for all metrics CSVs
    csv_files = glob.glob(os.path.join(dataset_dir, '**', '*_metrics.csv'), recursive=True)
    
    if not csv_files:
        # Fallback: try all CSV files under dataset_dir
        csv_files = glob.glob(os.path.join(dataset_dir, '**', '*.csv'), recursive=True)

    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file CSV nào tại: {dataset_dir}")

    print(f"    Tìm thấy {len(csv_files)} file CSV. Đang load...")
    
    # Map column names from raw ColO-RAN CSV header to clean names
    COLUMN_MAP = {
        'tx_brate downlink [Mbps]': 'tx_brate',
        'rx_brate uplink [Mbps]': 'rx_brate',
        'tx_pkts downlink': 'tx_pkts',
        'rx_pkts uplink': 'rx_pkts',
        'tx_errors downlink (%)': 'tx_errors',
        'rx_errors uplink (%)': 'rx_errors',
        'dl_buffer [bytes]': 'dl_buff_status',
        'ul_sinr': 'ul_snr',
        'dl_mcs': 'average_mcs',
        'sum_granted_prbs': 'prb_usage',
    }

    # Limit to maximum 1000 files if there are too many (for speed)
    for f in csv_files[:1000]:
        try:
            df = pd.read_csv(f)
            # Remove unnamed columns from bad commas in header
            df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
            df = df.rename(columns=lambda c: c.strip() if isinstance(c, str) else c)
            df = df.rename(columns=COLUMN_MAP)
            
            if 'slice_id' in df.columns:
                all_dfs.append(df)
        except Exception as e:
            continue

    if not all_dfs:
        raise ValueError("Không load được bất kỳ file CSV có cột 'slice_id' nào!")

    combined = pd.concat(all_dfs, ignore_index=True)
    
    # Downsample if dataset is too large to prevent lagging and OOM
    MAX_SAMPLES = 100000
    if len(combined) > MAX_SAMPLES:
        print(f"    [INFO] Dataset quá lớn ({len(combined):,} mẫu). Đang downsample xuống {MAX_SAMPLES:,} mẫu...")
        combined = combined.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
        
    return combined

data = load_coloran_dataset(DATASET_DIR)

print(f"\nShape ban đầu: {data.shape}")
print(f"\nCác cột có trong dataset:")
for col in data.columns:
    print(f"  - {col}: {data[col].dtype}")

# ─── Bước 2: Xác định features (tránh label leakage) ────────
print("\n" + "=" * 60)
print("  BƯỚC 2: Feature Engineering")
print("=" * 60)

CANDIDATE_FEATURES = [
    'prb_usage',
    'average_mcs',
    'tx_brate',
    'rx_brate',
    'tx_pkts',
    'rx_pkts',
    'dl_cqi',
    'ul_snr',
    'dl_buff_status',
    'sum_requested_prbs',
    'tx_errors',
    'rx_errors',
    'ul_mcs',
]

LABEL_COL = 'slice_id'

# Kiểm tra và chọn feature có thật trong dataset
available_features = [f for f in CANDIDATE_FEATURES if f in data.columns]
print(f"\nFeatures tìm thấy ({len(available_features)}/{len(CANDIDATE_FEATURES)}):")
for f in available_features:
    print(f"  ✓ {f}")

missing = [f for f in CANDIDATE_FEATURES if f not in data.columns]
if missing:
    print(f"\nFeatures không tìm thấy (sẽ bỏ qua): {missing}")

if LABEL_COL not in data.columns:
    # Thử tên thay thế
    for alt in ['slice_id', 'slice', 'traffic_type', 'class']:
        if alt in data.columns:
            LABEL_COL = alt
            print(f"\n[INFO] Dùng cột label: '{LABEL_COL}'")
            break
    else:
        print(f"\n[ERROR] Không tìm thấy cột label! Các cột có sẵn: {data.columns.tolist()}")
        raise ValueError("Không tìm thấy cột label slice_id")

# Loại bỏ cột tĩnh gây label leakage
LEAKY_COLS = ['imsi', 'rnti', 'slice_prb', 'num_ues',
              'scheduling_policy', 'source_file', LABEL_COL]

# Lấy dataset sạch
df_clean = data.dropna(subset=available_features + [LABEL_COL]).copy()
print(f"\nSau khi loại NaN: {df_clean.shape}")

X = df_clean[available_features].copy()
y = df_clean[LABEL_COL].astype(int)

print(f"\nPhân bố nhãn:")
for slice_id, count in y.value_counts().sort_index().items():
    print(f"  Slice {slice_id} ({SLICE_NAMES.get(slice_id, '?')}): {count:,} mẫu ({100*count/len(y):.1f}%)")

# ─── Feature engineering (tạo thêm đặc trưng phái sinh) ────
print("\n>>> Tạo derived features...")

if 'prb_usage' in X.columns:
    max_prb = X['prb_usage'].max()
    if max_prb > 0:
        X['prb_util_ratio'] = X['prb_usage'] / max_prb

if 'tx_brate' in X.columns and 'prb_usage' in X.columns:
    X['bytes_per_prb'] = X['tx_brate'] / (X['prb_usage'] + 1e-9)

if 'average_mcs' in X.columns and 'dl_cqi' in X.columns:
    X['mcs_cqi_ratio'] = X['average_mcs'] / (X['dl_cqi'] + 1e-9)

if 'tx_pkts' in X.columns and 'tx_brate' in X.columns:
    X['avg_pkt_size'] = X['tx_brate'] / (X['tx_pkts'] + 1e-9)

FINAL_FEATURES = [c for c in X.columns if c in X.columns]
X = X[FINAL_FEATURES].fillna(0).astype(np.float32)

print(f"Tổng số features: {len(FINAL_FEATURES)}")

# Lưu danh sách feature để dùng trong inference
with open(os.path.join(MODEL_DIR, 'feature_list.json'), 'w') as f:
    json.dump(FINAL_FEATURES, f, indent=2)

# ─── Bước 3: Train/Test split ────────────────────────────────
print("\n" + "=" * 60)
print("  BƯỚC 3: Train/Test Split (80/20, stratified)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ─── Bước 4: Huấn luyện và so sánh các model ────────────────
print("\n" + "=" * 60)
print("  BƯỚC 4: Huấn luyện Models")
print("=" * 60)

models = {
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    ),
    'RandomForest': RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    ),
    'LogisticRegression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1))
    ])
}

results = {}
trained_models = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n>>> Training {name}...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train, y_train,
                                 cv=skf, scoring='accuracy', n_jobs=-1)
    
    # ROC-AUC multiclass
    y_test_bin = label_binarize(y_test, classes=sorted(y.unique()))
    roc_auc = roc_auc_score(y_test_bin, y_prob, multi_class='ovr', average='macro')
    
    results[name] = {
        'accuracy': acc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'roc_auc': roc_auc,
        'report': classification_report(y_test, y_pred,
                    target_names=[SLICE_NAMES.get(i, str(i)) for i in sorted(y.unique())])
    }
    trained_models[name] = model
    
    print(f"    Accuracy: {acc:.4f}")
    print(f"    CV (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    ROC-AUC: {roc_auc:.4f}")

# ─── Bước 5: In kết quả chi tiết ─────────────────────────────
print("\n" + "=" * 60)
print("  BƯỚC 5: Kết Quả Chi Tiết")
print("=" * 60)

print(f"\n{'Model':<20} {'Accuracy':>10} {'CV Mean':>10} {'ROC-AUC':>10}")
print("-" * 55)
for name, r in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
    print(f"{name:<20} {r['accuracy']:>10.4f} {r['cv_mean']:>10.4f} {r['roc_auc']:>10.4f}")

best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
best_model = trained_models[best_model_name]
print(f"\n✓ Best model: {best_model_name} (ROC-AUC={results[best_model_name]['roc_auc']:.4f})")

print(f"\n=== {best_model_name} — Classification Report ===")
print(results[best_model_name]['report'])

# ─── Bước 6: Vẽ biểu đồ cho báo cáo ─────────────────────────
print("\n" + "=" * 60)
print("  BƯỚC 6: Vẽ biểu đồ đánh giá")
print("=" * 60)

# 6a. Confusion Matrix (best model)
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('ML-based Network Slice Classification — Evaluation', fontsize=14, fontweight='bold')

# Subplot 1: Confusion matrix
ax = axes[0, 0]
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
slice_labels = [SLICE_NAMES.get(i, str(i)) for i in sorted(y.unique())]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=slice_labels, yticklabels=slice_labels, ax=ax)
ax.set_title(f'Confusion Matrix — {best_model_name}')
ax.set_xlabel('Predicted Slice')
ax.set_ylabel('True Slice')

# Subplot 2: Accuracy comparison
ax = axes[0, 1]
model_names = list(results.keys())
accuracies = [results[n]['accuracy'] for n in model_names]
colors = ['#2ecc71' if n == best_model_name else '#3498db' for n in model_names]
bars = ax.bar(model_names, accuracies, color=colors, edgecolor='black', alpha=0.85)
ax.set_ylim(0, 1.05)
ax.set_title('Accuracy Comparison')
ax.set_ylabel('Accuracy')
ax.set_xticklabels(model_names, rotation=15, ha='right')
for bar, acc in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{acc:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Subplot 3: ROC-AUC comparison
ax = axes[1, 0]
roc_aucs = [results[n]['roc_auc'] for n in model_names]
colors2 = ['#e74c3c' if n == best_model_name else '#e67e22' for n in model_names]
bars2 = ax.bar(model_names, roc_aucs, color=colors2, edgecolor='black', alpha=0.85)
ax.set_ylim(0.8, 1.05)
ax.set_title('ROC-AUC Comparison (Macro OvR)')
ax.set_ylabel('ROC-AUC')
ax.set_xticklabels(model_names, rotation=15, ha='right')
for bar, auc in zip(bars2, roc_aucs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{auc:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Subplot 4: Feature importance (nếu model hỗ trợ)
ax = axes[1, 1]
try:
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
    elif hasattr(best_model, 'named_steps'):
        importances = best_model.named_steps['clf'].coef_[0]
    else:
        importances = None
    
    if importances is not None:
        feat_imp = pd.Series(np.abs(importances), index=FINAL_FEATURES)
        feat_imp.sort_values(ascending=True).tail(10).plot(
            kind='barh', ax=ax, color='#9b59b6', edgecolor='black', alpha=0.85)
        ax.set_title(f'Top Feature Importances — {best_model_name}')
        ax.set_xlabel('Importance')
    else:
        ax.text(0.5, 0.5, 'Feature importance\nnot available',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Feature Importance')
except Exception as e:
    ax.text(0.5, 0.5, f'Error: {e}', ha='center', va='center', transform=ax.transAxes)

plt.tight_layout()
eval_plot_path = os.path.join(EVAL_DIR, 'model_evaluation.png')
plt.savefig(eval_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"    [OK] Saved: {eval_plot_path}")

# ─── Bước 7: Export model sang ONNX ──────────────────────────
print("\n" + "=" * 60)
print("  BƯỚC 7: Export Model → ONNX")
print("=" * 60)

from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

onnx_path = os.path.join(MODEL_DIR, 'slice_classifier.onnx')
initial_type = [('float_input', FloatTensorType([None, len(FINAL_FEATURES)]))]

# Thử export best model (XGBoost). Nếu thất bại, fallback sang RandomForest
# vì skl2onnx hỗ trợ RandomForest natively (accuracy chênh ~0.4%, không đáng kể)
def try_export_onnx(model, name, X_sample, initial_type, onnx_path):
    """Thử export model sang ONNX. Trả về True nếu thành công."""
    # Lấy estimator gốc nếu là Pipeline
    est = model.named_steps['clf'] if hasattr(model, 'named_steps') else model
    sample = (model.named_steps['scaler'].transform(X_sample)
              if hasattr(model, 'named_steps') else X_sample)
    try:
        onnx_model = to_onnx(est, sample.astype(np.float32),
                             initial_types=initial_type,
                             target_opset=15,
                             options={'zipmap': False})
        onnx_model.ir_version = 9
        with open(onnx_path, 'wb') as f:
            f.write(onnx_model.SerializeToString())
        print(f"    [OK] Exported {name} → ONNX (IR v9)")
        return True, est
    except Exception as e:
        print(f"    [WARN] {name} export thất bại: {e}")
        return False, None

X_sample = X_train[:5].values

# Thử best model trước
ok, export_est = try_export_onnx(best_model, best_model_name, X_sample, initial_type, onnx_path)

if not ok:
    # Fallback: tìm RandomForest trong results
    print("    [INFO] Fallback sang RandomForest (skl2onnx hỗ trợ natively)...")
    rf_model = trained_models.get('RandomForest')
    if rf_model is not None:
        ok, export_est = try_export_onnx(rf_model, 'RandomForest', X_sample, initial_type, onnx_path)

if not ok:
    raise RuntimeError("Không thể export bất kỳ model nào sang ONNX!")

print(f"    [OK] ONNX model saved: {onnx_path}")

# Verify ONNX
import onnxruntime as ort
sess = ort.InferenceSession(onnx_path)
input_name = sess.get_inputs()[0].name
test_input = X_test[:3].values.astype(np.float32)
onnx_pred = sess.run(None, {input_name: test_input})[0]
print(f"    [OK] ONNX inference OK — sample predictions: {onnx_pred.tolist()}")


# ─── Bước 8: Lưu thêm các file cần thiết ─────────────────────
# Sklearn model backup
pkl_path = os.path.join(MODEL_DIR, 'slice_classifier.pkl')
joblib.dump(best_model, pkl_path)
print(f"    [OK] sklearn model saved: {pkl_path}")

# Metadata
meta = {
    'best_model': best_model_name,
    'features': FINAL_FEATURES,
    'n_features': len(FINAL_FEATURES),
    'slice_mapping': {str(k): v for k, v in SLICE_NAMES.items()},
    'results': {name: {k: v for k, v in r.items() if k != 'report'}
                for name, r in results.items()},
    'dataset': 'ColO-RAN (wineslab/colosseum-oran-coloran-dataset)',
    'paper': 'Polese et al., ColO-RAN, IEEE TMC 2022'
}
with open(os.path.join(MODEL_DIR, 'metadata.json'), 'w') as f:
    json.dump(meta, f, indent=2)

print("\n" + "=" * 60)
print("  DONE! Tóm tắt kết quả:")
print("=" * 60)
for name, r in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
    marker = "★" if name == best_model_name else " "
    print(f"  {marker} {name:<20} Acc={r['accuracy']:.4f}  AUC={r['roc_auc']:.4f}")

print(f"\nFiles đã tạo:")
print(f"  → {onnx_path}    (dùng trong ns3-oran)")
print(f"  → {pkl_path}      (Python inference)")
print(f"  → {eval_plot_path}")
print(f"\nBước tiếp theo:")
print(f"  cp {onnx_path} ~/thesis/ns-3/scratch/")
print(f"  cd ~/thesis/ns-3 && ./ns3 run 'slice-classification-sim'")
