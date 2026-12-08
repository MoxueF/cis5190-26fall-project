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

## 518px hybrid submission

The best submission averaged **12.068 m** on `img_val` (120 images, 74.13 s
of inference). Its input is a 224 × 224 RGB image. The model upsamples it
to 518 × 518 and uses the native 37 × 37 DINOv2 patch grid. SALAD produces
one 8,448-dimensional descriptor per view.

The reference bank contains 84 panoramas with 48 views each and 499 phone
photos. Each source contributes its best cosine match once. The model
averages two coordinate estimates with equal weight. One uses the strongest
40 m neighborhood among the top 20 matches. The other uses the five most
similar photos. Both use similarity-weighted coordinates.

### Prepare the submission manifest

Run the commands from the repository root. Place the [published dataset](https://huggingface.co/datasets/luoluobuli/CIS5190-final)
under `data/`, keeping the image paths relative to `data/train.csv`.

The 607-row release includes 24 phone photos added after the submission.
The scripts read **every row** in the supplied manifest. To reproduce the
submitted reference bank, keep the first **583 data rows** in their original
order. This command works in PowerShell and Bash and leaves `train.csv` intact.

```bash
python -c "import pandas as pd; pd.read_csv('data/train.csv', dtype=str, nrows=583).to_csv('data/train_583.csv', index=False)"
python -m tools.check_manifest data/train_583.csv
```

Expect 84 panoramas and 499 phone photos, giving 4,531 reference views.
The full 607-row manifest produces 4,555 views and is incompatible with the
original 4,531-view checkpoint. Use the same manifest throughout each run.

### Build the 518px submission

Choose one of the following paths. Both write `submission/model.pth`.
Submit it together with `submission/model.py` and `submission/preprocess.py`.

**A. Fine-tune from pretrained SALAD weights**

Save the [pretrained weights](https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt)
as `checkpoints/dino_salad.ckpt`. Preparation caches about 3.5 GiB of features
at 224 px. Fine-tuning updates the last DINOv2 block, final normalization
and SALAD for two epochs. Validation is off by default.

```bash
python -m scripts.finetune --prepare --manifest data/train_583.csv
python -m scripts.finetune --manifest data/train_583.csv
python -m scripts.build_submission --manifest data/train_583.csv --checkpoint outputs/final/model.pth
```

**B. Reuse the original fine-tuned checkpoint**

If you already have the matching `outputs/contrastive_48/model.pth`, skip
preparation and fine-tuning. Specify its path explicitly because the builder
defaults to `outputs/final/model.pth`.

```bash
python -m scripts.build_submission --manifest data/train_583.csv --checkpoint outputs/contrastive_48/model.pth
```

### Optional local validation

This example selects 50 sources with seed 5190 and evaluates the 224 px
KRR model. The submitted model uses 518 px hybrid voting.

```bash
python -m scripts.finetune --prepare --manifest data/train_583.csv --out outputs/tuning --validation-sources 50
python -m scripts.finetune --manifest data/train_583.csv --out outputs/tuning --validation-sources 50
python -m scripts.validation --manifest data/train_583.csv --run-dir outputs/tuning
```

Selected phone photos are held out entirely. For each selected panorama,
one of 24 views becomes the validation query. The 15 views at least 90°
away in yaw remain eligible for training. The script then samples half of
all eligible training views across sources. Metrics are saved to
`outputs/tuning/validation_results.json`.

Run `python -m unittest discover -s tests` to check the code. The original
224px KRR baseline remains available through `scripts/train.py`.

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
- `tools/check_manifest.py`: Verifies that the images and metadata in the manifest match the dataset. Run it with `python -m tools.check_manifest .\data\train.csv`.
