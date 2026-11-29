# ImageTrace AI — Installation Guide

## Prerequisites
- **OS**: Windows 10/11 (or Linux with equivalent Python 3.9+ environment)
- **Python**: Python 3.9 with CUDA 12.6 PyTorch (`torch 2.8.0+cu126` recommended for RTX 3050 4 GB VRAM; CPU fallback supported)
- **Node.js**: Node.js 20+ / 24+ and npm

## 1. Backend & ML Environment Setup

From the repository root (`MTM111/`), run the automated Windows setup script or install manually:

```powershell
.\scripts\setup_windows.ps1
```

Or manually:

```powershell
py -3.9 -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
```

Verify CUDA & package installation:

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

## 2. Frontend Setup

From `MTM111/frontend/`:

```powershell
npm install
npm run build
```

## 3. Dataset Preparation & Model Training (Reproducible Pipeline)

```powershell
.\.venv\Scripts\python.exe scripts\download_datasets.py --only all --div2k-count 60 --shards 2
.\.venv\Scripts\python.exe src\imagetrace\training\train_restoration.py --epochs 20 --batch-size 8 --version 1.0.0
.\.venv\Scripts\python.exe src\imagetrace\training\train_classifier.py --backbone resnet18 --epochs 10 --batch-size 16 --version 1.0.0
.\.venv\Scripts\python.exe src\imagetrace\training\train_localization.py --epochs 15 --batch-size 8 --version 1.0.0
.\.venv\Scripts\python.exe scripts\build_retrieval_index.py
```

## 4. Launch Application

```powershell
.\scripts\run_all.ps1
```
Then open `http://localhost:5173`.
