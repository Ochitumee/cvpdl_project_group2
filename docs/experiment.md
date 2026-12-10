# Experiment log

A running record of what we did, why, and what came out. Source material for the slides and the report.
How to install and run everything: [SETUP_WINDOWS.md](SETUP_WINDOWS.md). Project options and plan: [brainstorm.md](brainstorm.md).

**Conventions.** Add new entries at the bottom, with date, goal, settings, results and takeaways. Use real numbers from `output/<run>/final_evaluation/summary.txt`. Copy figures worth keeping into `docs/figures/`, because `output/` is not in git.

---

## Project in one paragraph
During mitral-valve surgery, doctors look at the heart with **TEE** (transesophageal echocardiography, an ultrasound probe in the esophagus), usually a few **2D slices** at a time. We ask: **from only a few 2D ultrasound slices, can we rebuild the 3D scene, render any slice we didn't acquire, and locate the valve leaflets in 3D?**
We build on **BIGUS** (MICCAI 2026), a 3D Gaussian Splatting method made for ultrasound that keeps the speckle texture realistic. We apply it to real 3D TEE volumes with leaflet labels from the **MVAA** MICCAI 2026 challenge, Task 2.

## Timeline
| Date | Step | Outcome |
|---|---|---|
| 2026-12-10 | Surveyed candidate papers (GDKVM, EchoXFlow, BIGUS, Echo4DIR, EchoPOSE) and the MVAA data | Chose BIGUS as the main paper: real code, 3DGS, fits the 5-day deadline. Echo4DIR and EchoPOSE have no public code. |
| 2026-12-10 | Got BIGUS running on an RTX 5060 laptop under Windows | 2 code fixes needed (§2) |
| 2026-12-10 | Built the TEE → BIGUS converter | 3D TEE volume → posed 2D slices + leaflet label slices (§3) |
| 2026-12-10 | Exp 1–3 on case 065 | Found and fixed a last-epoch densification bug. Held-out 35.2 dB PSNR (§4) |
| 2026-12-10 | Added `--vis` label overlays to the converter | Leaflet labels can be inspected and shown on slides |

---

## 1. Data: MVAA Task 2 (3D TEE)
- **Source:** MICCAI 2026 Mitral Valve Multimodal Anatomical Analysis Challenge (MVAA), `MVAA_Data.zip` → `reference_data/t2_tee/`.
- **Size:** 105 labeled training volumes (`train_XXX-US.nii.gz` + `train_XXX-label.nii.gz`) and 20 unlabeled validation volumes.
- **Labels:** 0 = background, 1 and 2 = the two mitral leaflets (probably anterior and posterior, not yet confirmed from challenge docs).
- **Example (case 065):** 240×176×208 voxels, spacing 0.50 × 0.77 × 0.38 mm. Intensities 0–255. Outside the ultrasound pyramid the value is 0.
- **Open:** confirm the challenge's terms of use for a course project (Codabench page).

## 2. Running BIGUS on our hardware
**Hardware:** RTX 5060 Laptop GPU (8 GB, compute capability 12.0), Windows 11, CUDA 13.2, PyTorch 2.14 (cu130), Python 3.12.

| Problem | Cause | Fix |
|---|---|---|
| Kernel built for the wrong GPU | `cuda/gaussian_splatting_wrapper.py` hard-codes `-arch=sm_70` (V100) | Detect the architecture from `torch.cuda.get_device_capability()`; env override `BIGUS_CUDA_ARCH` |
| Compile error `C1189 ... traditional preprocessor` | CUDA 13's CCCL headers need MSVC's standard preprocessor | Add `-Xcompiler /Zc:preprocessor` on Windows |
| Google Drive sample data (BITE/TUS) gives HTTP 401 via gdown | Download limit or permissions on the authors' Drive | Not needed yet; download manually if we want to reproduce the paper's tables |

- **Kernel smoke test** (`tools/smoke_test_kernel.py`, 20k random Gaussians, 640×480): forward + backward OK. First compile about 130 s, cached afterwards.

## 3. TEE volume → BIGUS slice dataset (`tools/tee_to_bigus.py`)
BIGUS learns from **2D slices with known 3D poses** (originally a tracked freehand probe). The TEE data is a 3D volume instead, so we **cut slices with exact, known poses**. This gives perfect ground truth for any slice we hold out.

- **Resampling:** to isotropic 0.5 mm. BIGUS renders in pixel units, so 1 px = 1 world unit = 0.5 mm.
- **Rotational sweep (default):** the image plane rotates 0–180° about a vertical axis through the volume centre. This mimics how a multiplane TEE probe rotates its imaging plane. Width = inscribed diameter, so every plane stays inside the volume.
- **Parallel sweep:** evenly spaced parallel planes, like a linear sweep.
- **Outputs:** `images/` (grayscale), `labels/` (0/1/2), `poses.txt` (4×4 probe-to-world), `mask.png` (pixels with data in ≥5% of slices), `meta.json`, and optionally `labels_vis/` (color overlays).
- **Case 065, rotational, n = 180:** 156×271 px slices (1° apart). Mask covers 89.5% of the image. 164 of 180 slices contain leaflet pixels; in the other 16 the plane misses the valve.

![slices and labels](figures/tee065_slices_and_labels.png)
*Top: slices at 0°, 45°, 90°, 135°. Bottom: leaflet labels (scaled to be visible).*

![label overlay](figures/tee065_label_overlay.png)
*`--vis` overlays at 0°, 90°, 135°: class 1 red, class 2 green.*

## 4. Experiments

All runs use case 065, the rotational sweep with 180 slices, BIGUS's random 80/20 split (seed 13 → 144 train / 36 held-out), 262,144 initial Gaussians, and default loss (L1 + 0.2·DSSIM + 0.2·FFL) and densification settings. Metrics are mask-aware PSNR, SSIM and BFS (Backscatter Fidelity Score, BIGUS's speckle-realism score, 0–1).

| # | Run (`output/…`) | Epochs | Code | Gaussians (init → final) | Train PSNR / SSIM | **Held-out PSNR / SSIM** | BFS | Train time |
|---|---|---|---|---|---|---|---|---|
| 1 | `tee065_rot_smoke` | 30 | original | 262k → 279k | 16.61 / 0.787 | **16.38 / 0.767** | 0.649 | 1 min 34 s |
| 2 | `tee065_rot_e60` | 60 | fixed | 262k → 315k | 38.14 / 0.987 | **35.17 / 0.967** | 0.932 | 2 min 56 s |
| 3 | `repo_check_e30` | 30 | fixed | 262k → 265k | 34.44 / 0.973 | **32.67 / 0.958** | 0.929 | 1 min 36 s |

Total wall time including the final rendering and video: about 3.5 min (30 epochs) and 4.7 min (60 epochs). Runs 1–2 were made in the original BIGUS clone; run 3 in this repo, to check the move.

### Exp 1: first run, and a bug in BIGUS
- **What we saw:** during training, PSNR at epoch 30 was **33.7 dB**, but the final evaluation of the *same training slices* gave **16.6 dB**.
- **Cause:** BIGUS densifies (adds new Gaussians) every 10 epochs from epoch 15. With 30 epochs, densification fired **after the last training step**, so about 16k brand-new, untrained Gaussians were in the model when the final evaluation rendered. The paper's 250-epoch schedule stops densifying at epoch 90, so it never hits this; short runs do.
- **Fix:** `trainer/trainer.py` skips densification on the final epoch.
- **Check (Exp 3, same 30 epochs):** 16.38 → **32.67 dB** held-out, BFS 0.649 → 0.929.

| Before fix (Exp 1, slice 49, held out): 16.60 dB | After fix (Exp 3, slice 49): 32.44 dB |
|---|---|
| ![bug](figures/bug_last_epoch_densify_e30.png) | ![fixed](figures/fix_last_epoch_densify_e30.png) |

### Exp 2: 60 epochs
- Training PSNR by epoch: 19.7 (10) → 28.7 (20) → 33.8 (30) → 36.1 (40) → 36.8 (50) → 37.5 (60). It is still rising, so longer training should help.
- Held-out: **35.17 dB / SSIM 0.967 / BFS 0.932**. Worst held-out slice: 30.66 dB (slice 1, below). Slice 49 reaches 35.57 dB. These numbers are in the same range as the paper's own BITE results (≈34–35 dB).

![worst held-out slice](figures/e60_worst_eval_slice.png)
*Worst held-out slice of Exp 2: ground truth | rendered | absolute difference.*

**Takeaways so far**
1. BIGUS works on cardiac 3D TEE data, not just the datasets in the paper, and trains in a few minutes on an 8 GB laptop GPU.
2. **Caveat:** with 180 slices over 180°, every held-out slice is about 1° from a training slice, so these results are an *easy* setting (dense views). They show the pipeline works, not that sparse-view reconstruction works.

---

## 5. Next experiments (planned)
- [ ] **Sparse-view study:** train on N = 8 / 16 / 32 / 64 evenly spaced angles, evaluate on all the others. Plot PSNR/SSIM/BFS against N. Needs a custom train/eval split instead of the random 80/20.
- [ ] **Baseline for sparse views:** classic interpolation between the nearest training slices, so we have a non-learned reference.
- [ ] **Our innovation: semantic Gaussians.** Add a per-Gaussian leaflet-class value and render label maps. Then compute 3D leaflet Dice against the MVAA label volume.
- [ ] More cases than 065 (e.g. 5–10 volumes) for mean ± std.
- [ ] (Optional) Reproduce a BIGUS paper row on BITE after downloading it manually.

## 6. Housekeeping
- **The MVAA data must live somewhere durable.** Unzip `MVAA_Data.zip` to e.g. `final_project/MVAA_Data/`, outside the repo. Exps 1–3 read case 065 from a temporary folder.
- `output/` and `data/` are git-ignored. Keep figures for slides in `docs/figures/`.
