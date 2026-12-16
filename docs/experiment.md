# Experiment log

A running record of what we did, why, and what came out. Source material for the slides and the report.
How to install and run everything: [SETUP_WINDOWS.md](SETUP_WINDOWS.md). Project options and plan: [brainstorm.md](brainstorm.md).

**Conventions.** Add new entries at the bottom, with date, goal, settings, results and takeaways. Use real numbers from `output/<run>/final_evaluation/summary.txt`. Copy figures worth keeping into `docs/figures/`, because `output/` is not in git.

---

## Project in one paragraph
During mitral-valve surgery, doctors look at the heart with **TEE** (transesophageal echocardiography, an ultrasound probe in the esophagus), usually a few **2D slices** at a time. We ask: **from only a few 2D ultrasound slices, can we rebuild the 3D scene, render any slice we didn't acquire, and locate the valve leaflets in 3D?**
We build on **BIGUS** (MICCAI 2026), a 3D Gaussian Splatting method made for ultrasound that keeps the speckle texture realistic. We apply it to real 3D TEE volumes with leaflet labels from the **MVAA** MICCAI 2026 challenge, Task 2.
We then extend it to **4D**: a beating left ventricle from the **EchoXFlow** 3D+time dataset (Exp 5-6).

## Timeline
| Date | Step | Outcome |
|---|---|---|
| 2026-12-10 | Surveyed candidate papers (GDKVM, EchoXFlow, BIGUS, Echo4DIR, EchoPOSE) and the MVAA data | Chose BIGUS as the main paper: real code, 3DGS, fits the 5-day deadline. Echo4DIR and EchoPOSE have no public code. |
| 2026-12-10 | Got BIGUS running on an RTX 5060 laptop under Windows | 2 code fixes needed (§2) |
| 2026-12-10 | Built the TEE → BIGUS converter | 3D TEE volume → posed 2D slices + leaflet label slices (§3) |
| 2026-12-10 | Exp 1–3 on case 065 | Found and fixed a last-epoch densification bug. Held-out 35.2 dB PSNR (§4) |
| 2026-12-10 | Added `--vis` label overlays to the converter | Leaflet labels can be inspected and shown on slides |
| 2026-12-10 | Exp 4: sparse-view study (N = 6…90 views) vs non-learned baselines | The angular blend beats BIGUS in PSNR/SSIM at every N; BIGUS wins on speckle realism (BFS) from N = 18 on (§4, Exp 4) |
| 2026-12-13 | Exp 5: 4D feasibility check on EchoXFlow | 26 aligned 3D frames of one heartbeat with LV mesh, EF 56%; BIGUS fits a frame (33.3 dB) (§4, Exp 5) |
| 2026-12-15 | Exp 6: 4D BIGUS on a full heartbeat | Beating 3D chamber video; warm start +2 dB at equal steps; volume error 4.7 ml vs 7.3 ml for linear timing (§4, Exp 6) |
| 2026-12-15 | Exp 7: two new patients, settings frozen | Works on all 3; overall volume error about equal to linear timing (3.9 vs 4.2, 5.2 vs 5.3 ml): better while filling, late at the start of the squeeze (§4, Exp 7) |
| 2026-12-15 | Exp 8: 33 patients, tuned on 12, tested once on 21 | Volume error 3.95% of stroke volume vs 6.30% (typical heartbeat) and 7.44% (straight line); better in 18 and 19 of 21 (§4, Exp 8) |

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

### Exp 4: sparse-view study (2026-12-10)
**Question:** how many 2D slices does BIGUS need, and does a 3D Gaussian model beat simply interpolating between the slices we have?

**Setup**
- **Data:** case 065, rotational sweep of 180 slices over 180° (`data/TEE_065_rot`, regenerated from `MVAA_Data/`).
- **Training views:** N ∈ {6, 12, 18, 36, 90}, evenly spaced (30°, 15°, 10°, 5°, 2° apart). Every other slice is held out (174 … 90 slices).
- **Fair comparison:** every N gets **60 epochs × 144 steps** (`--steps_per_epoch 144`, i.e. the same updates as Exp 2) and the **same initial Gaussian budget** of 262k (`--perframe_points = 262144 / N`).
- **Metrics:** held-out slices only. PSNR (in the fan mask) and SSIM are averaged per slice; BFS is pooled over held-out slices. All use BIGUS's metric code.
- **Baselines** (`tools/angular_baseline.py`, no learning): *angular blend* mixes the same pixel from the two nearest training angles, weighted by angle; *nearest view* copies the closest training slice. Both exploit that every plane of a rotational sweep contains the rotation axis.
- **Code:** `bigus` options `--split even --n_train_views N --steps_per_epoch S`, sweep script `tools/sparse_view_sweep.py`. Raw numbers: [figures/sparse_results_065.csv](figures/sparse_results_065.csv). About 4.5 min training per N.

**Results (held-out slices)**

| N views | spacing | BIGUS PSNR / SSIM / BFS | Angular blend PSNR / SSIM / BFS | Nearest view PSNR / SSIM / BFS |
|---|---|---|---|---|
| 6 | 30° | 15.29 / 0.589 / 0.589 | **21.68 / 0.701** / 0.815 | 20.60 / 0.702 / 0.924 |
| 12 | 15° | 20.30 / 0.728 / 0.805 | **25.47 / 0.812** / 0.858 | 23.99 / 0.797 / 0.927 |
| 18 | 10° | 23.49 / 0.802 / 0.883 | **28.03 / 0.868** / 0.875 | 26.12 / 0.847 / 0.931 |
| 36 | 5° | 29.73 / 0.900 / 0.928 | **32.84 / 0.938** / 0.906 | 29.89 / 0.919 / 0.933 |
| 90 | 2° | 36.83 / 0.975 / 0.929 | **40.17 / 0.983** / 0.926 | 32.50 / 0.954 / 0.935 |

![sparse-view curves](figures/sparse_view_curves_065.png)

| N = 12 (15° apart) | N = 36 (5° apart) |
|---|---|
| ![N12](figures/sparse_compare_065_N012.png) | ![N36](figures/sparse_compare_065_N036.png) |

*Held-out slice farthest from any training view: ground truth | BIGUS | angular blend | nearest view.*

**Findings**
1. **All methods improve steadily with more views.** BIGUS gains the most: +21.5 dB from 6 to 90 views, against +18.5 dB for the blend.
2. **In this setting, the angular blend beats BIGUS in PSNR/SSIM at every N** (by 3.1–6.4 dB). This is a strong baseline here, because the rotational sweep is ideal for it: every plane shares the rotation axis, so each pixel has two real measurements on the same circle.
3. **BIGUS keeps realistic speckle.** From N = 18 on, its BFS is higher than the blend's (0.928 vs 0.906 at N = 36). The blend averages two images, so it looks smooth and blurry, which PSNR rewards. Nearest view has the best BFS trivially, because it shows a real (but wrong-angle) image.
4. **Where BIGUS fails:** at the outer edge of the slice (far from the axis), where neighboring training planes are farthest apart, it shows grainy noise. With very few views (N = 6) it does not have enough data to fit the 3D field (15.3 dB).
5. **Limits of this test:** only one case, 60 epochs (the paper uses 250), and held-out planes from the *same* rotational family, which favors the 2D baselines.

**What it means for the project.** A 2D blend can only produce planes of the same sweep family. A 3D model can render **any** plane, e.g. a perpendicular cut or an oblique plane a surgeon might want. The fair test of 3D reconstruction is therefore: train on the sparse rotational sweep, then **evaluate on planes outside the sweep**, compared against a 3D interpolation baseline (scatter the training slices into a volume, interpolate, reslice).

### Exp 5: can we go 4D (3D + time)? Feasibility check (2026-12-13)
**Why:** MVAA TEE volumes are single snapshots (all 125 checked), so a beating heart needs other data. EchoXFlow has 3D recordings over time.

**Data:** EchoXFlow `exam_8d864b48907a4e1c` (320 MB). Volume `recording_5dfce0e6687b9ef4`: 85 full 3D frames (44 x 60 x 600 beams/samples, 34 per second, about 3 heartbeats, no stitching). Linked recording `recording_f686a2429b11016a`: left-ventricle (LV) surface mesh for 26 frames. The mesh comes from the scanner's LV auto-volume tool (metadata: `LVAutoVolume`), so it is a software reference, not a manual expert drawing.

**Conversion:** `tools/echoxflow_to_volumes.py` -> 26 volumes of 154 x 225 x 154 voxels at 0.8 mm, one heartbeat (0.74 s), plus LV masks.

**Checks**
- Time: the 26 mesh frames match volume frames 55-80 (third heartbeat) with 0.00 ms error.
- Orientation: brightness just outside the mesh minus inside (wall minus blood, mean of 5 frames) is 34.1 for the used orientation, against 19.0 / 26.3 / 14.3 for flip z / flip x / 180 degree rotation.
- Time shift: the same contrast peaks at zero shift (32.9) and falls to 21-22 at +/-8 frames.
- LV volume 173 -> 76 ml, ejection fraction (EF) 55.7%. Voxelised masks match the mesh volume within 0.05%.

![alignment](figures/echo4d_alignment_check.png)

**BIGUS on the first frame** (N = 36 views, 30 epochs x 144 steps, 144 held-out slices):

| | PSNR | SSIM | BFS |
|---|---|---|---|
| BIGUS | 33.27 | 0.967 | 0.969 |
| Angular blend | **36.99** | **0.979** | 0.950 |
| Nearest view | 34.01 | 0.967 | **0.971** |

Training took 5 min 20 s (10.7 s per epoch; Exp 2 ran at 2.9 s per epoch on case 065, the laptop was on battery with the GPU capped at 24 W, which probably explains the difference). At this rate 26 frames from scratch need about 2.3 hours.

**Conclusion:** 4D is feasible. The blend still wins on PSNR, so the contribution has to be the 3D+t model itself: temporal warm start, and an LV shape and EF predicted from sparse slices. The mesh in the preview figure is the reference, **not our output**.

### Exp 6: 4D BIGUS, a beating heart (2026-12-13 to 12-15)
**Goal:** extend BIGUS from a frozen 3D scene to a heartbeat (3D + time), and turn the output into something readable: a beating 3D chamber and its blood volume.

**Data:** the Exp 5 heartbeat (one patient, 26 frames, 0.74 s). Per frame: 36 slices for training (every 5 degrees), the other 144 for testing.

**What we added to BIGUS**
1. **Temporal warm start** (`tools/train_4d.py`): frame t starts from the Gaussians of frame t-1. Their number is fixed (262,144, no densification), so each Gaussian exists through the whole beat.
2. **Learned 3D motion** (`tools/motion_field.py`): a smooth control grid moves the Gaussians so that their renders match the next slices. It uses images only. Both are blurred first, because speckle changes between frames while walls do not.
3. **Chamber from two outlined moments** (`tools/beat_4d.py`): we outline 6 slices at the fullest (ED) and 6 at the most squeezed (ES) moment. The motion fields tell how far along the beat every other frame is.
4. **Small initial Gaussians:** 2 px instead of 8 px. On frame 0: 34.1 dB after 3000 steps (53 s), against 33.3 dB for the Exp 5 setup (4320 steps, 5 min 20 s).

![fullest](figures/4d_beat_fullest.png)
![most squeezed](figures/4d_beat_squeezed.png)

Video: [4d_beating_heart.mp4](figures/4d_beating_heart.mp4)

**A. Warm start vs from scratch** (held-out PSNR, mean of frames 1-3, same number of steps per frame; no motion step)

| Steps per frame | From scratch | Warm start |
|---|---|---|
| 100 | 24.08 | **30.59** |
| 300 | 29.97 | **32.12** |
| 1000 | 31.83 | **33.58** |

The warm runs also spent 1500 steps once, on frame 0. Adding the motion step changed the final 300-step result by only about +0.07 dB, so its value is the motion itself, not image quality.

**B. All 26 frames** (held-out slices, mean over frames; 3000 steps on frame 0, then 400 per frame, about 8 min of fitting in total on the laptop)

| | PSNR | SSIM | BFS |
|---|---|---|---|
| Ours | 32.95 | 0.956 | **0.962** |
| Angular blend | **37.14** | **0.979** | 0.949 |

Same picture as Exp 4: simple blending wins on PSNR and SSIM, the Gaussians win on speckle realism.

**C. The chamber through the beat** (24 frames that were never outlined)

| | Mean volume error | Max error | Mean Dice |
|---|---|---|---|
| Ours (timing from learned motion) | **4.7 ml** | **11.2 ml** | **0.963** |
| Same two shapes, linear in time | 7.3 ml | 18.9 ml | 0.953 |

Ours recovers the pause after the squeeze (frames 11-15), which linear timing misses. It is late at the start of the squeeze (frames 1-3).
EF from our curve is 55.9%, reference 55.7%. **This number comes from the two outlined moments, not from the motion model**, so do not present it as a prediction.

**D. What did not work**
- **Outlining only one moment.** The tracked volume goes from 172 to 130 ml (reference 76). Starting from the squeezed frame gives 76 to 98 ml (reference 173). When the heart is full, its side walls lie outside the ultrasound cone, so nothing is there to track (figure below; red = reference, cyan = tracked, yellow = start).
- **Frame-to-frame motion.** Adding up small steps underestimates even more (172 to 162 ml after 4 frames, reference 140) with every setting tried. Deforming one anchor frame directly to frame t works better.
- **Chamber labels stored on the Gaussians** (`tools/chamber_4d.py`), fitted to 6 outlined slices in *every* frame: mean Dice 0.934 and 15.8 ml error, against 0.986 and 0.6 ml for blending the same outlines. The volume blows up late in the beat (323 ml at frame 25, reference 171); cause not confirmed. Not used in the video.

![tracking limit](figures/4d_tracking_limit.png)

**Limits**
- **The advantage in C did not carry over to two new patients, see Exp 7.**
- One patient, one heartbeat. Method choices (two outlined moments, anchor-to-frame deformation) were made while looking at this same patient, so the results in C are not an independent test. Motion-grid settings were chosen by image match, not by the reference chamber.
- The "outlines" are cut from the reference mesh, which comes from the scanner's LV auto-volume software, not from an expert.
- The 36 training slices are cut from a 3D recording, so they are perfectly aligned. A real hand-held 2D probe would be harder.
- The 3D surface in the video is smoothed for display only; all numbers use the unsmoothed shape.

**Reproduce**
```powershell
..\EchoXFlow\.venv\Scripts\python.exe tools\echoxflow_to_volumes.py --root ..\EchoXFlow_data --volume_id recording_5dfce0e6687b9ef4 --out data\echo4d_8d864b48
.\run_bigus.bat tools\train_4d.py --data data/echo4d_8d864b48 --out output/4d_full --motion --steps0 3000 --steps 400 --init_scale 2 --n_gauss 262144
.\run_bigus.bat tools\beat_4d.py --data data/echo4d_8d864b48 --model output/4d_full --ed 0 --es 11
.\run_bigus.bat tools\render_beat_video.py --data data/echo4d_8d864b48 --model output/4d_full --ed 0 --es 11
```

### Exp 7: the same method on two new patients, all settings frozen (2026-12-15)
**Why:** Exp 6 was developed and scored on one patient. This is the independent check.

**Patient choice, fixed before seeing any result:** EchoXFlow exams with a linked LV mesh, 20-35 frames per beat, frame interval at most 0.036 s, single-beat recording, then the smallest downloads. Patient 2 = `exam_15c32cdd27634da1` (25 frames, 0.76 s), patient 3 = `exam_c383e57200b6d5a0` (29 frames, 0.79 s). The dataset gives no patient IDs, so "different patient" is assumed from the different exams (666 exams, 622 patients).

**Protocol:** the Exp 6 commands with nothing changed. ED = frame 0, ES = smallest reference volume (frames 14 and 13), as for patient 1.

**A. Image quality on held-out slices** (mean over all frames)

| | Ours PSNR / SSIM / BFS | Angular blend PSNR / SSIM / BFS |
|---|---|---|
| Patient 1 | 32.95 / 0.956 / **0.962** | **37.14** / **0.979** / 0.949 |
| Patient 2 | 36.04 / 0.972 / **0.942** | **39.45** / **0.985** / 0.926 |
| Patient 3 | 31.97 / 0.963 / **0.932** | **34.70** / **0.978** / 0.914 |

The pattern holds in all three: blending wins PSNR and SSIM, our Gaussians win speckle realism. Fitting took about 5 min per new patient.

**B. Chamber volume on the frames that were not outlined** (mean error in ml; "linear" = same two shapes, linear in time)

| | All: ours / linear | Squeezing: ours / linear | Filling: ours / linear | Max: ours / linear | Dice: ours / linear |
|---|---|---|---|---|---|
| Patient 1 (development) | **4.7** / 7.3 | 5.0 / **4.8** | **4.5** / 9.1 | **11.2** / 18.9 | **0.963** / 0.953 |
| Patient 2 (new) | **3.9** / 4.2 | 5.3 / **5.2** | **2.0** / 3.0 | 11.7 / **8.9** | **0.970** / 0.968 |
| Patient 3 (new) | **5.2** / 5.3 | 5.8 / **3.9** | **4.7** / 6.3 | 12.9 / **12.2** | 0.961 / **0.962** |

![three patients](figures/4d_three_patients.png)

**Takeaways**
- **The clear win on patient 1 does not carry over.** On the new patients ours and linear timing are practically equal overall (0.4 and 0.1 ml apart). Exp 8 fixes this by tuning on more patients.
- **Learned timing helps while the heart fills** (better in 3 of 3 patients). It follows pauses that linear timing cannot, such as the plateau in patient 3.
- **It starts the squeeze too late in 3 of 3 patients** (4-6 ml too much blood on average while squeezing). The raw tracks barely move in the first frames: small early motions are missed. This is the main thing to fix. Any fix needs testing on patients not used here.
- Three patients are too few for a statistical claim.
- EF (52.7% vs 52.5%, 53.3% vs 53.0%) comes from the two outlined frames, as in Exp 6.

Videos: [patient 2](figures/4d_beating_heart_patient2.mp4), [patient 3](figures/4d_beating_heart_patient3.mp4)

### Exp 8: 33 patients, tuned on 12, tested once on 21 (2026-12-15)
**Why:** Exp 7 showed that settings from one patient do not generalize. Here we tune on many patients and test on others.

**Patients** (`tools/pick_patients.py`, list in [patients.json](patients.json)): EchoXFlow exams with a linked LV mesh, 20-35 frames per beat, frame interval at most 0.036 s (77 eligible besides the three already used). We took the 30 smallest downloads (16.5 GB) and split them at random with a fixed seed.
- **Tuning group: 12** = patients 1-3 from Exp 6-7 plus 9 new ones.
- **Test group: 21** new ones, not looked at until the settings were locked. All 30 downloads converted; nobody was dropped.

**Measure:** mean volume error on the frames that were not outlined, as % of stroke volume (blood pumped per beat), so small and large hearts count equally. The two outlined shapes are the same for every method; only the timing differs.

**Baselines:** straight line in time, and a **typical heartbeat**: the average timing curve of the tuning patients. It uses no images, so it shows whether the learned motion adds anything.

**Tuning** (leave-one-patient-out on the 12; 5 motion settings x timing settings)

| | Error |
|---|---|
| Straight line | 7.29% |
| Typical heartbeat | 5.62% |
| Exp 6-7 timing rule, best motion setting (the Exp 6-7 setting itself: 8.14%) | 6.95% |
| **Motion + typical heartbeat, tuned** | **3.93%** |

What changed, and why it helped:
1. **Track only from the fullest frame.** Averaging in the track from the squeezed frame made things worse.
2. **Coarser motion grid** (16 instead of 10 voxels). Finer grids match the *images* better but track the *volume* worse, so image match alone is the wrong way to choose this setting.
3. **Average the motion half-and-half with the typical heartbeat**, plus a small speed-up of the early squeeze (phase to the power 0.9).

The settings, the typical heartbeat and the scoring plan were written to [locked_settings.json](locked_settings.json) before any test patient was processed.

**Test result (21 patients, scored once)**

| | Mean error [95% interval] | Median | Worst | In ml |
|---|---|---|---|---|
| Straight line in time | 7.44% [6.75, 8.15] | 7.29% | 11.1% | 4.9 |
| Typical heartbeat (no images) | 6.30% [5.45, 7.20] | 5.99% | 11.2% | 4.2 |
| Motion only (no typical heartbeat) | 5.44% [4.28, 7.00] | 4.16% | 16.8% | 3.4 |
| **Ours: motion + typical heartbeat** | **3.95%** [3.27, 4.75] | **3.49%** | **9.4%** | **2.5** |

- Main comparison, ours vs typical heartbeat: 2.3 points better, better in 18 of 21 patients (paired Wilcoxon p = 0.0005).
- Ours vs straight line: better in 19 of 21 (p = 0.0001). Ours vs motion only: better in 15 of 21 (p = 0.002).
- Motion only vs typical heartbeat: better on average but not significant (p = 0.14). **The gain comes from combining the two.**
- Better in both parts of the beat: squeezing 3.2% vs 5.9% (typical heartbeat), filling 4.6% vs 6.7%. The late start of the squeeze from Exp 7 is mostly gone.
- The test error (3.95%) matches the leave-one-out estimate (3.93%), so the tuning did not overfit.

![errors](figures/4d_test_errors.png)
![curves](figures/4d_test_curves.png)

**Where it fails:** patients 5bed28e5 (9.4%, straight line 5.1%) and e5a6d66f (7.0%, straight line 5.0%). In both, the tracked motion alone is poor (16.8% and 11.2%); cause not checked.

Video of the **median** test patient (9225ee4e, typical rather than best): [4d_beating_heart_test_patient.mp4](figures/4d_beating_heart_test_patient.mp4)
Volume error 2.5 ml (straight line 4.7), EF 54.1% (reference 54.0%, from the outlined moments). Shape overlap improves only slightly: Dice 0.962 vs 0.959.

**Different heart types** (weak and large, strong, small, fast, slow, typical; chosen by measurement from the test group): videos and table in [videos/README.md](videos/README.md), made with `tools/render_beat_video.py` and `tools/render_compare.py`.

![heart types](figures/4d_heart_types.png)

**Limits**
- Two moments (12 outlined slices) are still needed, and here the outlines and the choice of the most squeezed frame come from the reference mesh (scanner software). A person would have to do both.
- EF still comes from the outlined moments, so it is not a prediction.
- Reference EF in the test group is 40-64%. Hearts pumping much less are not covered, and the typical heartbeat may not fit them.
- One dataset. Exams are assumed to be different patients (no patient IDs). The smallest files were chosen, which may favor some recording types.
- Image quality was not re-scored here. In Exp 7, angular blending kept the higher PSNR on all three patients.

**Reproduce:** `tools/pick_patients.py` -> copy of the list to `data/patients.json` -> `tools/fetch_patients.py` -> `tools/multi_patient.py --group tune --configs base: coarse:spacing=16 fine:spacing=7 blurry:s1=5,s2=2.5 sharp:s1=2,s2=1` -> `tools/tune_timing.py` -> `tools/multi_patient.py --group test --configs coarse:spacing=16` -> `tools/score_test.py` -> `tools/plot_test.py`. For a single patient, add `--locked docs/locked_settings.json` to `tools/beat_4d.py`.

---

### Exp 9: Do we need Gaussians for the timing? Standard motion tracking on the same patients
**Question:** would ordinary image registration, without Gaussians, give the same heartbeat timing?

**Setup:** each moment's 36 slices are interpolated into a volume, and a coarse control grid is fitted to match it to the outlined moment (`tools/track_register.py`). Same slices, outlines, scoring and typical heartbeat as ours. 9 tracker settings (ours had 5) and the same timing family were tuned on the 12 tuning patients, then locked in `locked_baseline.json` before any test patient was run. Our settings were not touched. The tracker is our own version of the standard idea, not the code of another paper.

| Method, 21 test patients | Mean error (% of stroke volume) | 95% CI |
|---|---|---|
| **Ours (Gaussians + typical heartbeat)** | **3.95** | 3.27-4.75 |
| Standard tracking + typical heartbeat | 4.38 | 3.60-5.22 |
| Ours, motion only | 5.44 | 4.28-7.00 |
| Standard tracking, motion only | 5.87 | 4.65-7.38 |

- **No clear winner:** ours is 0.43 points lower [-0.02, +0.92], better in 11 of 21 patients, p = 0.20. This does not prove that the two are equal either.
- On the tuning patients they were also close: 3.93 vs 4.20 (leave-one-out) with the typical heartbeat, but 5.25 vs **4.65** with motion only, where standard tracking was better.
- Standard tracking with the typical heartbeat also beats the typical heartbeat alone (17 of 21, p = 0.005), so the combination helps both methods.
- Standard tracking is faster: 23-47 s per patient, with two patients running at once.

**What we can claim:** one Gaussian model both draws new ultrasound slices and follows the beat, with timing error close to a standard tracker. **What we cannot claim:** that Gaussians track the heart better.

**Shape overlap** (3D Dice with the reference, frames that were not outlined, 21 test patients, `tools/score_overlap.py`, computed afterwards as a description, no tuning): ours 95.2% (91.7-96.7), standard tracking 95.1%, straight line 94.5%. **Most of this score comes from the two given outlines**, so it must not be ranked against papers that find the outline automatically.

**Published scores, for context only** (different data and tasks, not a ranking)

| Paper | Data | Score |
|---|---|---|
| BIGUS | fetal brain / BITE / forearm (TUS) | PSNR 67.26 / 34.7 / 34.40, SSIM 1.000 / 0.965 / 0.917 |
| UltraVoxelGS | real scans (their Dataset A) | PSNR 24.29, SSIM 0.833 |
| Ours (Exp 7, mean of 3 patients) | beating heart, 36 of 180 slices used | PSNR 33.65, SSIM 0.964 |
| Dyna3DGR | cardiac MRI (ACDC), left ventricle | Dice 97.10% |
| Echo4DMesh | simulated ultrasound from MRI | 4D Dice 94.43% |
| FeEcho4D | unborn hearts, 2D outlines per slice | Dice 89.3% |

Per patient: [test_baseline_results.csv](test_baseline_results.csv), [test_overlap_results.csv](test_overlap_results.csv). **Reproduce:** `tools/track_register.py --group tune --configs ...` (the 9 settings are listed in `tools/tune_baseline.py`) -> `tools/tune_baseline.py` -> `tools/track_register.py --group test --configs locked` -> `tools/score_baseline.py`.

---

### Exp 10: combined video, beating chamber + measured blood flow (one patient)
- **Patient:** EchoXFlow `exam_de507c6c3fd135ab` (not used in tuning or testing). 3D recording `f8597d5e`, color Doppler `9448c103`.
- **Our chamber here:** volume error on the non-outlined frames 7.4% of stroke volume (straight line 8.7%), mean Dice 0.934 (straight line 0.942). Weaker than the 21-patient test average (3.95%), so this is an example, not a result.
- **Placing the 2D Doppler in 3D** (`tools/align_doppler.py`): best-matching plane by image correlation over all heartbeat phases, timing by ECG. No outlines used. Scores: `9448c103` 0.77 (next different position 0.59), `bfff8498` 0.74, `dd5592f6` 0.66. For `bfff8498`, positions about 8 degrees apart score almost the same (0.72), so its angle is less certain.
- **Flow shown:** the scanner's measured velocity along the beam, one flat slice, aliasing not corrected. Not the US-FlowGS model output yet. Colors are hidden outside the ventricle, the atrium and a hand-drawn outflow region.
- **Rough left atrium** (`tools/rough_atrium.py`): the 3D recording does not cover the whole atrium, so it was traced (by Claude, not a medical expert) in three aligned 2D views at two moments and joined into a smooth surface: 21 ml smallest, 47 ml fullest. No reference exists, so accuracy is unknown. Assumption: it fills exactly as the ventricle empties. The Gaussian model is not used for it.
- Outlines and poses: `docs/combined_de507c6c/`. Video: `tools/render_flow_chamber.py` -> `output/4d_de507c6c/flow_in_chamber.mp4`.

### Exp 11: right ventricle, left ventricle and left atrium of one patient, with blood flow
- **Patient:** EchoXFlow `exam_2158f4615166f365`, the only one with 3D meshes of all three chambers (each from its own 3D recording). Not used before. Only 4 patients have a right ventricle mesh (also 81250f1b, 83b08aaf, 9ddef111), so this is a demonstration, not a test.
- **Data:** `tools/chamber_to_volumes.py`. The right ventricle recording is stored as 4 strips from 4 heartbeats. Joining order 1-2-3-4 and axis directions were checked with seam smoothness and wall contrast.
- **Settings, fixed before scoring:** both ventricles use `docs/locked_settings.json`; right ventricle 12 outlined slices per moment (6 lose about 10% of the crescent at its smallest), others 6; atrium: image motion only, because the typical heartbeat comes from left ventricles.

| Chamber | Ours (error, % of volume change) | Straight line | Dice ours / line |
|---|---|---|---|
| Left ventricle | 6.4% | 12.3% | 0.952 / 0.933 |
| Right ventricle, as planned | 16.2% | 15.6% | 0.897 / 0.890 |
| Right ventricle, with volume matching | 6.0% | 8.7% | 0.911 / 0.903 |
| Left atrium | 10.9% | 14.9% | 0.930 / 0.928 |

- **Why the right ventricle failed first:** the timing was good (4.7% phase error, straight line 7.9%), but blending two shapes that also slide loses volume halfway. `--match_volume` keeps the blended shape and sets its volume from the timing. **This fix was found on this patient, so 6.0% is not an unbiased result.** It does not help the left ventricle (6.4% -> 8.5%), whose timing was tuned with plain blending, so it stays off there.
- **One space:** `tools/align_volumes.py` (image correlation at 4 ECG phases). Right to left ventricle recording 0.84 (next different position 0.40), atrium to left ventricle 0.83. Chamber overlap 0 ml and 0.8 ml. Placing the right ventricle through Doppler clip `6371b8bb` instead differs by 4.4 mm on average.
- **Flow:** right side `6371b8bb` (0.69 with the right ventricle recording), left side `d210ffb7` (0.78). Measured velocity along the beam, flat slices, aliasing not corrected.
- **Right atrium added** (`tools/trace_atrium.py`): no reference mesh exists for it. Traced by eye (by Claude, not a medical expert) at two moments: two full outlines in aligned 2D clips (`6371b8bb`, `c36b0784`) and side walls in six planes of the right ventricle's 3D recording, which cuts off the bottom. Fitted surface is 1.1-1.2 mm from the traced outlines on average; 29 ml smallest, 57 ml fullest;  Timing is not assumed: it is the relative volume of the shape moved by the motion field learned on the right ventricle's recording. **No accuracy can be given.** Only its timing correlates (0.81) with the left atrium's reference curve.
- **Overlap corrected:** the first version let the right atrium reach up to 6.4 ml into our right ventricle late in filling (the first check used only 5 phases and the dataset's ventricle, and missed it). Its roof is now cut at the valve plane, taken from our ventricle's floor in every frame, which lowers the atrium's volume by up to 7 ml late in filling. The left atrium overlapped its ventricle by up to 1.2 ml after alignment; only its displayed copy is trimmed (`tools/yield_mesh.py`), scores are unchanged. `tools/check_overlap.py` now gives at most 0.1 ml for every pair at 48 moments of the beat.
- Video: `tools/render_heart.py` -> `output/2158f461/four_chambers_flow.mp4`. Poses, scene and curves: `docs/combined_2158f461/`.

### Exp 12: the same pipeline on two more patients
- **Why:** Exp 11 was one patient, and the right ventricle fix (`--match_volume`) was found on that same patient. Two of the other three patients with a right ventricle mesh were added: `exam_81250f1b524d56bb` and `exam_83b08aafc238b186`. The third (`9ddef111`) was skipped before any scoring, because its right ventricle mesh has only 8 frames. Neither patient was used before.
- **Settings:** unchanged from Exp 11, decided before scoring. Both right ventricle versions are reported.

| Error, % of volume change (non-outlined frames) | 2158f461 (Exp 11) | 81250f1b | 83b08aaf | Mean of the two new |
|---|---|---|---|---|
| Right ventricle, plain: ours / line | 16.2 / 15.6 | 12.1 / 5.9 | 16.1 / 13.6 | 14.1 / 9.8 |
| **Right ventricle, volume matching: ours / line** | 6.0 / 8.7 | **5.5 / 7.2** | **9.2 / 8.0** | **7.4 / 7.6** |
| Left ventricle: ours / line | 6.4 / 12.3 | 6.8 / 4.4 | 5.2 / 9.0 | 6.0 / 6.7 |

- Dice (ours / line): right ventricle with matching 0.899 / 0.890 and 0.915 / 0.912; left ventricle 0.925 / 0.929 and 0.965 / 0.956.
- **What holds:** volume matching about halved our right ventricle error on both unseen patients, so the fix was not specific to the first patient.
- **What does not:** against a straight line our timing wins one and loses one for each ventricle. With two patients this is a tie, not evidence that we are better.
- **Recordings:** strips (2, 2 and 4 heartbeats) join best in stored order (neighbour correlation 0.89-0.93, wrong orders 0.63 or less). Right to left ventricle alignment 0.83 and 0.78; `83b08aaf` needed `align_volumes.py --wide`, because the probe had moved about 3 cm.
- **Flow clips:** `81250f1b`: `112416f9` (right, 0.76) and `6a32c355` (left, 0.73). `83b08aaf`: `42f87ec6` (right, 0.80) and `3f1026ec` (left, 0.83).
- **Atria:** all four traced by eye (by Claude, not a medical expert) in 2-3 aligned clips plus 3D planes, built with `tools/trace_atrium.py`. No reference, so **no accuracy can be given**. Smallest / fullest: `81250f1b` left 7 / 14 ml, right 5 / 12 ml; `83b08aaf` left 32 / 47 ml, right 30 / 52 ml. The left atrium of `81250f1b` is thin and seen from few sides, so it uses the convex hull of the outlines and is the least certain.
- Overlap between any two chambers: 0.0 ml at 48 moments, both patients. Files: `docs/combined_81250f1b/`, `docs/combined_83b08aaf/`. Videos: `output/<id>/four_chambers_flow.mp4`.

## 5. Next experiments (planned)
- [x] **Sparse-view study** (Exp 4).
- [x] **Baseline for sparse views:** angular blend + nearest view (Exp 4).
- [ ] **Novel-plane test:** train on N rotational views, evaluate on planes *not* in the sweep (parallel/perpendicular/oblique), against a 3D volume-interpolation baseline. This is where a 3D model should win.
- [ ] Longer training (e.g. 150–250 epochs) at N = 12–36, to check whether BIGUS closes the gap.
- [x] **4D extension with a beating chamber** (Exp 6).
- [x] Two more EchoXFlow patients with frozen settings (Exp 7).
- [x] Fix the late start of the squeeze, then test on patients not used so far (Exp 8).
- [ ] Include weak hearts (low EF), and outlines drawn by a person.
- [ ] **Semantic Gaussians on MVAA leaflets.** (Tried for the heart chamber in Exp 6, where it lost to outline blending.) Add a per-Gaussian leaflet-class value and render label maps. Then compute 3D leaflet Dice against the MVAA label volume.
- [ ] More cases than 065 (e.g. 5–10 volumes) for mean ± std.
- [ ] (Optional) Reproduce a BIGUS paper row on BITE after downloading it manually.

## 6. Housekeeping
- MVAA TEE data is extracted to `final_project/MVAA_Data/` (outside the repo). Exps 1–3 read case 065 from a temporary copy; Exp 4 onwards uses `MVAA_Data/`.
- `output/` and `data/` are git-ignored. Keep figures for slides in `docs/figures/`.
