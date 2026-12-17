# cvpdl_project_group2

NTU Computer Vision Practice with Deep Learning, final project, Group 2.

**This repository is the 4D heart part of the project:** it rebuilds the beating heart chambers from ultrasound and shows the measured blood flow inside them. The blood flow study is in a separate repository, [US-FlowGS](https://github.com/LightningFarter/US-FlowGS) (access needed).

![four chambers with blood flow](docs/figures/four_chambers_flow.png)

*One patient. Both ventricles and the left atrium come from our 4D method. The right atrium was traced by hand and has not been tested. Colors are the scanner's own velocity measurements (toward or away from the probe), not a model output.*

## What it does
1. **Moving Gaussians.** [BIGUS](https://papers.miccai.org/miccai-2026/0106-Paper5438.html) turns ultrasound slices of one frozen moment into a 3D model. We extend it to a whole heartbeat: each moment starts from the one before, and a smooth 3D motion is learned from the images, without labels.
2. **Few outlines.** A ventricle is outlined at two moments only, fullest and most squeezed. The learned motion and a typical heartbeat curve give the moments in between.
3. **One shared space.** Separate 3D and color Doppler recordings of a patient are lined up by image matching and synchronized by ECG.

## Results
**Left ventricle, 21 patients never used before, settings locked beforehand** ([Exp 8 and 9](docs/experiment.md)). Error is the volume error at the moments that were not outlined, as a share of the blood pumped per beat:

| Method | Average error |
|---|---|
| **Ours** | **4.0%** |
| Standard motion tracking, no Gaussians | 4.4% (not a significant difference, p = 0.20) |
| Typical heartbeat curve, no images | 6.3% |
| Straight line between the two outlines | 7.4% |

![test result](docs/figures/4d_test_errors.png)

**Four chambers with blood flow, 3 patients** ([Exp 11 and 12](docs/experiment.md)). This is a demonstration, not a test. On the two patients added last, our ventricle timing ties with the straight line (right 7.4% against 7.6%, left 6.0% against 6.7%).

**Videos:** [different heart types](docs/videos/README.md). The four-chamber videos are not in git; the steps below make them.

## Limits
- The two outlines come from the scanner software's 3D shapes, so the share of blood pumped out is an input, not a prediction.
- For volume alone, standard tracking does about as well. The Gaussians can also draw new ultrasound slices, although simply mixing the two nearest slices scores higher on PSNR.
- All right atria, and the left atria of the two patients added last, were traced by eye with an AI assistant, not by a medical expert. Their accuracy is unknown.
- Flow is measured along the beam on flat slices, and very fast flow can flip color.
- This is a course project, not a medical tool.

## Layout
| Path | What |
|---|---|
| `bigus/` | **Not ours:** BIGUS code (MIT, © Abdelaziz et al.), imported unmodified in commit `2c715d6`. Our fixes on top: `git diff 2c715d6 -- bigus/` |
| `tools/` | **Our code**, see below |
| `docs/` | [Experiment log](docs/experiment.md), [Windows setup](docs/SETUP_WINDOWS.md), [early plan](docs/brainstorm.md), locked settings, per-patient results, poses and outlines (`combined_*`) |
| `run_bigus.bat` | Windows launcher (loads MSVC for the CUDA build, uses `.venv`) |
| `data/`, `output/` | Local only (git-ignored) |

## The four-chamber video, step by step
Each script explains its own options at the top of the file.

| Step | Script in `tools/` |
|---|---|
| 1. Read the 3D recordings and the Doppler clips | `chamber_to_volumes.py`, `export_doppler.py` |
| 2. Learn the motion and build each beating chamber | `multi_patient.py`, `beat_4d.py` (`--match_volume` for the right ventricle) |
| 3. Line up the recordings | `align_volumes.py`, `align_doppler.py` |
| 4. Add an atrium that has no 3D shape in the data | `trace_atrium.py` |
| 5. Trim and check overlaps between chambers | `yield_mesh.py`, `check_overlap.py` |
| 6. Make the video | `render_heart.py` |

Shared helpers: `motion_field.py`, `mesh_tools.py`, `render_mesh.py`, `train_4d.py`, `tee_to_bigus.py`.

**Other scripts:**
- 21-patient test: `pick_patients.py`, `fetch_patients.py`, `tune_*.py`, `score_*.py`, `track_register.py`, `plot_test.py`
- Earlier single-chamber videos: `echoxflow_to_volumes.py`, `chamber_4d.py`, `rough_atrium.py`, `render_beat_video.py`, `render_compare.py`, `render_flow_chamber.py`
- First direction, the mitral valve in 3D ([Exp 1-4](docs/experiment.md)): `tee_to_bigus.py`, `sparse_view_sweep.py`, `angular_baseline.py`

## Quick start (Windows, RTX 50-series)
See [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md). In short, with a first check on the mitral valve data:
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\run_bigus.bat tools\smoke_test_kernel.py
.venv\Scripts\python.exe tools\tee_to_bigus.py --us <mvaa>\t2_tee\train\train_065-US.nii.gz --label <mvaa>\t2_tee\train\train_065-label.nii.gz --out data\TEE_065_rot
.\run_bigus.bat bigus\main.py --mode train --data_dir data/TEE_065_rot --epochs 60 --init_pcd_size 262144 --run_name tee065_rot_e60
```

A single beating left ventricle (needs the EchoXFlow tooling and one exam next to this repo): the four commands are at the end of Exp 6 in [docs/experiment.md](docs/experiment.md).

## Credits
- EchoXFlow: Stenhede et al. *EchoXFlow: A Beamspace Echocardiography Dataset for Cardiac Motion, Flow, and Function*, NeurIPS 2026 Evaluations and Datasets Track, arXiv:2605.05447. CC BY-NC-SA 4.0; the 4D figures and video here are derived from it and fall under the same license.
- BIGUS: Abdelaziz, Ismail, Mourad, Badran, Torki. *BIGUS: Beam Integrated Gaussian Scattering for Continuous Ultrasound View Synthesis*, MICCAI 2026. https://github.com/YoussifKhaled/BIGUS (MIT; see `bigus/LICENSE`).
- MVAA: MICCAI 2026 Mitral Valve Multimodal Anatomical Analysis Challenge (data not redistributed here).
