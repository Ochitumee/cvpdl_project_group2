# BIGUS: Beam Integrated Gaussian Scattering for Continuous Ultrasound View Synthesis

Reference implementation of **BIGUS** *(MICCAI 2026)*, our state-of-the-art
approach to 3D ultrasound novel-view synthesis. From a recorded probe sweep,
BIGUS reconstructs a continuous 3D Gaussian field that re-renders from any
probe pose, powered by a custom CUDA rasterizer with full analytical forward
and backward built for the modality.

This README walks you end-to-end, from a fresh checkout to reproducing the paper results.

| Section | What you'll find |
|---|---|
| [Setup](#setup) | install the env (conda or pip) |
| [Datasets](#datasets) | download the two sample datasets (BITE, TUS) |
| [Training](#training) | train BIGUS on a dataset |
| [Evaluation](#evaluation) | evaluate a saved checkpoint |
| [Outputs](#outputs) | the layout of files BIGUS writes per run |
| [Metrics](#metrics) | PSNR, SSIM, and BFS |
| [Experiments](#experiments) | per-row recipes for Table 3 (BITE) and Table 4 (TUS) |
| [Project structure](#project-structure) | codebase tour |
| [CUDA targets](#cuda-targets) | retargeting the kernel to your GPU |
| [Citation](#citation) | bibtex |
| [License](#license) | MIT |

## Setup

**Common to both paths:**

- Python ≥ 3.9
- NVIDIA GPU with driver
- A CUDA toolkit ≥ 11.8 reachable at JIT compile time (`nvcc` on `PATH`,
  headers available), matching your torch's CUDA version
- A compatible C++ compiler (`gcc` / `g++`)

**Conda (recommended):**

```bash
conda env create -f environment.yml
conda activate bigus
```

Bundles `pytorch-cuda`, `cuda-nvcc`, `cuda-toolkit`, and `ninja`. The
kernel JIT-compiles on first use (≈1–2 min).

**Pip:**

```bash
pip install -r requirements.txt
```

Use a CUDA-matching torch wheel from <https://pytorch.org/get-started/locally/>.

## Datasets

Two sample datasets are provided:

- **BITE**: brain tumour intra-operative ultrasound
- **TUS**: TUS-REC2024

| Dataset | Frames | Resolution | Archive |
|---|---:|---:|---:|
| BITE | 475 | 640×480 | 31 MB |
| TUS  | 458 | 640×480 | 49 MB |

Each archive unpacks to a single folder under `data/` containing:

- `images/`: the slice frames
- `poses.txt`: one row per slice (id followed by a row-major 4×4 probe-to-world matrix)
- `mask.png`: grayscale anatomy mask (pixels > 128 mark anatomy)

To set them up:

**Either** open <https://drive.google.com/drive/folders/1332VPa3UAJzef1VU7FqP0cQ3zswtnPfi>,
download both archives, and extract them under `data/`.

**Or** run:

```bash
pip install gdown

mkdir -p data
gdown 15duAN33YPwCUAQ6CZ2gQuQ2udIBYSYsG -O BITE.zip
gdown 19KC-V9RRY_dgrzX4OOm6suSd0WAm4Zxn -O TUS.zip
unzip -q BITE.zip -d data/
unzip -q TUS.zip  -d data/
```

## Training

```bash
python main.py --mode train --data_dir path/to/dataset
```

Key defaults (full list: `python main.py --help`):

| Knob | Default |
|---|---|
| `--epochs` | 250 |
| `--init_pcd_size` | 2 097 152 (= 2²¹) |
| `--enable_densification` | on |
| `--lambda_dssim` / `--lambda_freq` | 0.2 / 0.2 |
| `--elevation_sigma` | 0.5 (mm) |
| `--seed` | 13 |

Resume from a checkpoint:

```bash
python main.py --mode train --data_dir path/to/dataset \
    --load_checkpoint --checkpoint_path output/.../model_epoch_NNN.pth
```

Every boolean flag has a `--no-` counterpart (e.g. `--no-enable_densification`).

## Evaluation

```bash
python main.py --mode eval \
    --data_dir path/to/dataset \
    --eval_model_path output/.../model_epoch_NNN.pth
```

Runs the same final-evaluation pipeline used at end-of-training on the saved checkpoint.

<small>_Render-time hyperparameters are restored from the checkpoint automatically; you don't need to re-pass training-time CLI overrides._</small>

## Outputs

Each training run writes into `output/<run_name>/`:

```
output/<run_name>/
├── init_pcd.ply                                 # seed cloud
├── training_log.txt                             # config + per-epoch timing + final metrics
├── model_epoch_NNN.pth                          # every 25 epochs + final
└── final_evaluation/
    ├── frames/0000_psnr27.62_ssim0.6881.png    # GT | Rendered | |Diff| triptych
    ├── per_slice_metrics.csv                    # fid, split, psnr, ssim
    ├── summary.txt                              # Overall / Train / Eval aggregates + BFS
    └── final_rendering.mp4                      # triptychs stitched into a video
```

## Metrics

Implemented in `trainer/metrics.py`.

* **PSNR**: mask-aware peak signal-to-noise ratio (dB).
* **SSIM**: structural similarity over an 11×11 Gaussian window.
* **BFS**: Backscattering Fidelity Score in [0, 1]:

  ```
  BFS = 0.4·mean_sim + 0.4·exp(−5·W₁) + 0.2·rayleigh_conf
  ```

  Per-patch SCR (σ/μ) over 32×32 patches at stride 16, mean < 0.05
  patches dropped. Rayleigh constant √((4 − π)/π) ≈ 0.5227. SCR is
  pooled across all rendered slices into a single per-run BFS.

## Experiments

Reproduction recipes for **Table 3** on **BITE** and **Table 4** on **TUS**. This curated subset exercises every component of the pipeline; the same flags compose to extend any recipe to the other dataset or to combinations beyond these rows.

Each metric cell shows the paper-reported value with a `± noise` band calibrated from our reproduction runs on a single Tesla V100. The band covers the run-to-run FP-nondeterminism of atomic accumulation in the CUDA kernel; same-hardware runs should land inside it.

Per-run output is written to `output/<run_name>/final_evaluation/summary.txt`.  
<small>_`<run_name>` defaults to `<dataset>_<timestamp>`; pass `--run_name <name>` to override._</small>

### Table 3: capacity and loss ablation (BITE)

Append each row's flags to the base command:

```bash
python main.py --mode train --data_dir data/BITE --epochs 200 [ROW FLAGS]
```

| Row | DSSIM+FFL | Dens | #GS  | Row flags                                                                              | PSNR ↑       | SSIM ↑          | BFS ↑           |
| :-: | :-------: | :--: | :--: | :------------------------------------------------------------------------------------- | :----------- | :-------------- | :-------------- |
|  1  |     –     |  –   | 100K | `--init_pcd_size 100000 --no-enable_densification --lambda_dssim 0 --lambda_freq 0`    | 30.27 ± 0.05 | 0.9285 ± 0.0010 | 0.8744 ± 0.0200 |
|  2  |     –     |  –   |  2M  | `--init_pcd_size 2097152 --no-enable_densification --lambda_dssim 0 --lambda_freq 0`   | 33.82 ± 0.05 | 0.9571 ± 0.0010 | 0.9084 ± 0.0200 |
|  3  |     ✓     |  –   |  2M  | `--init_pcd_size 2097152 --no-enable_densification`                                    | 34.28 ± 0.05 | 0.9626 ± 0.0010 | 0.9166 ± 0.0200 |
|  4  |     –     |  ✓   |  2M  | `--init_pcd_size 2097152 --lambda_dssim 0 --lambda_freq 0`                             | 34.39 ± 0.10 | 0.9606 ± 0.0020 | 0.9122 ± 0.0200 |
|  5  |     ✓     |  ✓   |  2M  | `--init_pcd_size 2097152`                                                              | 35.02 ± 0.10 | 0.9661 ± 0.0020 | 0.9202 ± 0.0200 |

### Table 4: signed reflectivity and elevation thickness ablation (TUS)

Append each row's flags to the base command:

```bash
python main.py --mode train --data_dir data/TUS --epochs 250 --init_pcd_size 524288 \
    --reflectivity_lr 0.05 --reflectivity_clamp_max 100 [ROW FLAGS]
```

| Row | Signed *r* | Elevation integration | Row flags                                                 | PSNR ↑ | SSIM ↑ | BFS ↑  |
| :-: | :--------: | :-------------------: | :-------------------------------------------------------- | :----- | :----- | :----- |
|  1  |     –      |          –            | `--reflectivity_clamp_min 0 --elevation_sigma 0.0001`     | 29.47  | 0.8138 | 0.6539 |
|  2  |     ✓      |          –            | `--reflectivity_clamp_min -100 --elevation_sigma 0.0001`  | 29.91  | 0.8248 | 0.6754 |
|  3  |     –      |          ✓            | `--reflectivity_clamp_min 0`                              | 28.67  | 0.7999 | 0.6704 |
|  4  |     ✓      |          ✓            | `--reflectivity_clamp_min -100`                           | 34.14  | 0.9057 | 0.8501 |

### Going beyond the subset

These nine cells (5 BITE + 4 TUS) demonstrate the workflow end-to-end.

To extend beyond them, append any other flag from `python main.py --help` to the same base commands. A few common knobs:

- `--data_dir data/BITE` or `--data_dir data/TUS`: mirror a recipe on the other dataset
- `--epochs`: change the training budget
- `--reflectivity_clamp_min`, `--elevation_sigma`: compose with the existing toggles for further ablations

## Project structure

```
main.py                          # entry point (train / eval)
arguments/__init__.py            # CLI knobs (single source of truth)
trainer/
  trainer.py                     # orchestration loop
  losses.py                      # L1 + DSSIM + Spectral / FFL
  metrics.py                     # PSNR, SSIM, BFS
  evaluation.py                  # post-training triptychs, CSV, summary, MP4
  reporting.py                   # training_log.txt writer
utils/
  gaussian_model.py              # GaussianModel: params, EA-D, optimizer
  renderer.py                    # per-slice render + checkpoint I/O
  initialization.py              # Harris-sampled point cloud + cross-slice dedup
  dataset.py                     # create_slices, jitter, shuffle, GT mean
  slice.py                       # Slice: image + pose + W2P
  data_io.py                     # pose / mask / PLY / checkpoint I/O
  viz.py                         # GT-vs-render side-by-side debug
cuda/
  gaussian_splatting.cu          # Signed BIG-R two-phase kernel (fwd + bwd)
  gaussian_splatting_wrapper.py  # PyTorch autograd bridge + JIT loader
```

## CUDA targets

The kernel is built for **sm_70** (Tesla V100) by default. Retarget by
editing `_get_cuda_module` in `cuda/gaussian_splatting_wrapper.py`:

```python
extra_cuda_cflags=[
    '-O3',
    '-arch=sm_80',     # A100. sm_75 = T4/2080; sm_86 = 3090;
    '--use_fast_math', # sm_89 = L40/4090; sm_90 = H100.
    '--expt-relaxed-constexpr',
],
```

## Citation

```bibtex
@inproceedings{abdelaziz2026bigus,
  title     = {BIGUS: Beam Integrated Gaussian Scattering for
               Continuous Ultrasound View Synthesis},
  author    = {Abdelaziz, Youssif and Ismail, Malak and
               Mourad, Nada and Badran, Mohamed and Torki, Marwan},
  booktitle = {Proceedings of the International Conference on Medical
               Image Computing and Computer-Assisted Intervention (MICCAI)},
  year      = {2026},
}
```

## License

MIT. See [`LICENSE`](LICENSE). Copyright © 2026 Youssif Abdelaziz, Malak
Ismail, Nada Mourad, Mohamed Badran, Marwan Torki (Applied Innovation
Center, MCIT / Alexandria University).
