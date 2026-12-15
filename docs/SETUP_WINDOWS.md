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
3. New options for the sparse-view study (`bigus/arguments/__init__.py`, `bigus/utils/dataset.py`, `bigus/trainer/trainer.py`):
   - `--split even --n_train_views N`: train on N evenly spaced slices (file order) and evaluate on all the others. The default `--split random` is the original 80/20 split.
   - `--steps_per_epoch S`: cycle the shuffled training slices to S steps per epoch, so runs with few slices get the same number of updates and the same epoch-based learning-rate/densification schedule. The default 0 is the original one pass per epoch.

## Sparse-view study
```powershell
.\run_bigus.bat tools\sparse_view_sweep.py --data_dir data/TEE_065_rot --views 6 12 18 36 90 --epochs 60
```
For each N it trains BIGUS on N evenly spaced slices and then scores the held-out slices (PSNR in the fan mask, SSIM, and BFS pooled over held-out slices only) with BIGUS's own metric code. It scores two non-learned baselines on the same slices (`tools/angular_baseline.py`: angle-weighted blend of the two nearest training views, and nearest view). Results go to `output/sparse_<dataset>/`: `results.csv`, `compare_NXXX.png` and `sparse_view_curves.png`. Existing checkpoints are reused unless you pass `--retrain`. Extra BIGUS flags are passed through. About 5 min per N on the laptop.

## Data
Unzip the MVAA challenge data **outside the repo** (it is large and not redistributable), e.g.
```powershell
Expand-Archive ..\MVAA_Data.zip -DestinationPath ..\MVAA_Data
```
Below and in the README, `<mvaa>` means `..\MVAA_Data\reference_data`. The TEE volumes are in `<mvaa>\t2_tee\train\` (`train_XXX-US.nii.gz` + `train_XXX-label.nii.gz`), for example:
```powershell
.venv\Scripts\python.exe tools\tee_to_bigus.py --us ..\MVAA_Data\reference_data\t2_tee\train\train_065-US.nii.gz --label ..\MVAA_Data\reference_data\t2_tee\train\train_065-label.nii.gz --out data\TEE_065_rot --vis
``` Generated slice datasets go to `data\` and training runs to `output\`; both are git-ignored.

## MVAA Task-2 TEE → BIGUS dataset
`tools/tee_to_bigus.py` resamples a TEE volume to isotropic 0.5 mm (1 px = 0.5 mm, since BIGUS renders in pixel units). It then cuts slices with exact poses and writes `images/`, `labels/` (leaflet classes 0/1/2), `poses.txt`, `mask.png` and `meta.json`.
- `--sweep rotational` (default): the plane rotates 0–180° about a vertical axis, like a multiplane TEE probe.
- `--sweep parallel`: evenly spaced parallel planes.
- `--vis`: also save `labels_vis/`, color overlays of the leaflet labels (class 1 red, class 2 green). The raw `labels/` PNGs store class numbers 0/1/2, so they look black in an image viewer.

## EchoXFlow data for the 4D heartbeat (Exp 5-6)
The EchoXFlow tooling needs Python 3.13 or newer, so it gets its own folder and environment next to this repo. Run from the parent folder of the repo:
```powershell
git clone https://github.com/Ahus-AIM/EchoXFlow.git
uv venv --python 3.13 EchoXFlow\.venv
uv pip install --python EchoXFlow\.venv\Scripts\python.exe -e .\EchoXFlow scipy
mkdir EchoXFlow_data
curl.exe -L -o EchoXFlow_data\croissant.json https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/resolve/main/croissant.json
curl.exe -L -o EchoXFlow_data\exam_8d864b48907a4e1c.tar https://huggingface.co/datasets/Ahus-AIM/EchoXFlow/resolve/main/exams/exam_8d864b48907a4e1c.tar
tar -xf EchoXFlow_data\exam_8d864b48907a4e1c.tar -C EchoXFlow_data
```
This is the 705 MB index plus one 320 MB exam (we used tooling version 1.1.0, commit `e0af26a`). Then run the four commands at the end of Exp 6 in [experiment.md](experiment.md). For Exp 7, download and extract `exam_15c32cdd27634da1.tar` (volume `recording_546db2ff863f3d6a`, `--es 14`) and `exam_c383e57200b6d5a0.tar` (volume `recording_10a6bfbe326a9f8e`, `--es 13`) the same way, and change `--volume_id`, the output folders and `--es` in those commands. Data license: CC BY-NC-SA 4.0.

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
