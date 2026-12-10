# Setup on Windows + RTX 50-series

Tested 2026-12-10 on an RTX 5060 Laptop (8 GB, compute capability 12.0), Windows 11, CUDA toolkit 13.2, Visual Studio 2026 (v18) Build Tools.

## Requirements
- NVIDIA driver + CUDA toolkit **13.x** (`nvcc` on PATH). Its major version must match the PyTorch build (cu130).
- Visual Studio Build Tools with C++. If yours is not version 18, edit the path in `run_bigus.bat`.
- `uv` (https://docs.astral.sh/uv/)

## Install (from the repo root)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\run_bigus.bat tools\smoke_test_kernel.py     # compiles the CUDA kernel (~2 min first time, cached after)
```
Expected: `[CUDA] ✓ Kernel compiled successfully`, `forward ok`, `backward ok`.

## Our changes to BIGUS (`git diff 2c715d6 -- bigus/`)
1. `bigus/cuda/gaussian_splatting_wrapper.py`
   - Auto-detects the GPU architecture instead of the hard-coded sm_70 (V100). Override with `set BIGUS_CUDA_ARCH=86`.
   - On Windows, adds `-Xcompiler /Zc:preprocessor` (CUDA 13 + MSVC refuses to compile without it).
2. `bigus/trainer/trainer.py`: no densification on the final epoch. Before this, a 30-epoch run added ~16k untrained Gaussians right before the final evaluation, and PSNR dropped from 33.7 to 16.6 dB. The paper's 250-epoch schedule never hits this, but short laptop runs do.

## MVAA Task-2 TEE → BIGUS dataset
`tools/tee_to_bigus.py` resamples a TEE volume to isotropic 0.5 mm (1 px = 0.5 mm, since BIGUS renders in pixel units). It then cuts slices with exact poses and writes `images/`, `labels/` (leaflet classes 0/1/2), `poses.txt`, `mask.png` and `meta.json`.
- `--sweep rotational` (default): the plane rotates 0–180° about a vertical axis, like a multiplane TEE probe.
- `--sweep parallel`: evenly spaced parallel planes.

## First result
Case 065, 180 rotational slices, random 80/20 split, 60 epochs, 262k initial Gaussians, 4 min 44 s on the laptop:

| split | PSNR | SSIM |
|---|---|---|
| train (144) | 38.14 | 0.987 |
| eval (36) | 35.17 | 0.967 |

BFS (speckle score) = 0.932.

Caveat: each held-out slice is only about 1° from a training slice, so this is an easy setting. The real experiment is the sparse-view study (train on 8/16/32 slices).

## BIGUS sample datasets (BITE / TUS)
`gdown` gets HTTP 401 from the authors' Google Drive. Download them in a browser from the link in `bigus/README.md` and unzip under `data/`. Then run, for example, `.\run_bigus.bat bigus\main.py --mode train --data_dir data/BITE --epochs 200`.
