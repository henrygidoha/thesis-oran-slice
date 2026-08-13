# ML-based In-Slice Classification for O-RAN Network Slicing

This repository contains the source code, machine learning pipelines, C++ ONNX logic modules, ns-3 simulation scripts, and documentation for the thesis project on **ML-based In-Slice Classification in Open RAN (O-RAN)**.

---

## 📌 Project Overview

In 5G Open RAN architectures, telemetry key performance measurements (KPMs) are collected via E2 interfaces. This project implements a machine learning-driven Near-RT RIC Logic Module that classifies connected UEs into appropriate 5G Network Slices (**eMBB**, **MTC**, **URLLC**) in real time based on MAC-layer telemetry:

- **0: eMBB** (Enhanced Mobile Broadband)
- **1: MTC** (Massive Machine Type Communication)
- **2: URLLC** (Ultra-Reliable Low-Latency Communication)

The dataset and methodology are derived from the [ColO-RAN Dataset](https://github.com/wineslab/colosseum-oran-coloran-dataset) (IEEE TMC 2022 by WiNES Lab, Northeastern University).

---

## 📁 Repository Structure

```text
├── docs/
│   ├── bao_cao_tien_do_khoa_luan.md   # Thesis progress report
│   ├── bao_cao_features_coloran.md    # Detailed KPM feature breakdown & ns-3 mappings
│   └── troubleshooting.md            # CMake & ONNX build notes
├── ml/
│   ├── train_slice_classifier.py      # ML training pipeline (XGBoost, RF, LightGBM -> ONNX)
│   ├── models/                        # Saved model feature specifications
│   └── evaluation/                    # Generated evaluation charts & confusion matrices
├── oran-lm-slice-classifier.h         # C++ Logic Module header for ns3-oran (ONNX Runtime)
├── oran-lm-slice-classifier.cc        # C++ Logic Module implementation
├── slice-classification-sim.cc        # ns-3 scenario simulation script
├── install_env.sh                     # Environment setup script (ns-3.38 + ONNX Runtime 1.16.3)
├── get_dataset.sh                     # Automated script to fetch ColO-RAN dataset
└── setup_ns3_oran.sh                  # Patch & setup script linking C++ modules into ns-3
```

---

## 🚀 Quick Start Guide

### 1. Setup Environment
Run `install_env.sh` to install system dependencies, ONNX Runtime C++ v1.16.3, and build `ns-3.38`:
```bash
bash install_env.sh
```

### 2. Download Dataset
Fetch the ColO-RAN dataset:
```bash
bash get_dataset.sh
```

### 3. Train Machine Learning Models
Train XGBoost/RandomForest models and export the ONNX model:
```bash
python3 ml/train_slice_classifier.py
```

### 4. Run ns-3 Simulation
Link the C++ Logic Module into `ns-3` and run the simulation:
```bash
bash setup_ns3_oran.sh
```

---

## 📜 References & Acknowledgments
- **ColO-RAN Paper:** M. Polese et al., *"ColO-RAN: Developing Machine Learning-Based xApps for Open RAN Closed-Loop Control on Programmable Experimental Platforms"*, IEEE TMC 2022.
- **OpenRAN Gym:** [openrangym.com](https://openrangym.com/)
