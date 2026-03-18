# GPU Setup Guide for Blind Assistance System

To enable NVIDIA GPU acceleration (CUDA), follow these steps to ensure the correct PyTorch version is installed.

### 1. Uninstall Existing PyTorch
Remove any existing CPU-only or incompatible versions:
```powershell
pip uninstall torch torchvision torchaudio -y
```

### 2. Install CUDA-Enabled PyTorch
Choose the command that matches your system's CUDA version (most modern systems are 12.x).

#### For CUDA 12.x (Recommended):
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### For CUDA 11.x:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 3. Verify Installation
Run the system to see the diagnostic output:
```powershell
python app.py
```
You should see:
```text
------------------------------
Torch Version: 2.x.x+cu121
CUDA Available: True
CUDA Version: 12.1
Using GPU: NVIDIA GeForce ...
------------------------------
```
