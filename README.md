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

## Joint training

Run all commands from the repo root.

1. **Add the images** — Put each contributor's original images under `data/kaede/`, `data/joanne/`, and `data/kevine/`.
2. **Prepare `data/train.csv`** — List one row per original image:

   ```csv
   contributor,image_path,image_type,latitude,longitude
   ```

   `image_path` is relative to `data/`, and `image_type` should be either `panorama` or `photo`.

3. **Download pretrained weights** — Save the [SALAD v1.0.0 weights](https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt) to `checkpoints/dino_salad.ckpt`.
4. **Start training**:

   ```bash
   python scripts/train.py
   ```

During training, each panorama is split into 48 views on the fly, while each phone photo is used as a single view. Weights are balanced so every original image counts equally. The DINOv2 + SALAD backbone stays frozen—only the GPS prediction head is trained—and the final model is saved to `outputs/joint/model.pth`.

## Data tools

- `tools/panorama_split.py`: Saves perspective views from a panorama as JPEGs so you can visually check them.
- `tools/extract_phone_gps.py`: Reads GPS coordinates from phone photo metadata.
