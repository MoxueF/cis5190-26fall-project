# CIS 5190 Final Project

Project A: Image2GPS — predict latitude and longitude from campus photos.

## Setup

Use Python 3.12. Run from the repository root; reuse `.venv` if it already exists.

**1. Create and activate the environment**

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. Install all dependencies**

`requirements.txt` includes NumPy, pandas, SciPy, Matplotlib, scikit-learn, Pillow, PyTorch, torchvision, and ipykernel (notebook support).

Choose one command below; each installs the complete dependency list.

```bash
# Windows / Linux: NVIDIA GPU with a CUDA 12.8-compatible driver
python -m pip install -r requirements.txt torch==2.9.1+cu128 torchvision==0.24.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128

# Windows / Linux: CPU only
python -m pip install -r requirements.txt torch==2.9.1+cpu torchvision==0.24.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

# macOS
python -m pip install -r requirements.txt
```

## Verify

```bash
python -m pip check
python -c "import numpy, pandas, scipy, matplotlib, sklearn, PIL, torch, torchvision, ipykernel; print('All imports passed')"
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

CUDA is for NVIDIA GPUs; MPS is for supported Macs. CPU use requires neither.
In VS Code, select this repository's `.venv` interpreter. Do not commit `.venv`.
