# cvpdl_project_group2

NTU Computer Vision Practice with Deep Learning, final project.

![different hearts](docs/figures/4d_heart_types.png)

**Goal:** rebuild the heart in 3D, and in 4D while it beats, from sparse 2D ultrasound slices.

- **4D (main result):** BIGUS extended to a full heartbeat with temporal warm start and a learned 3D motion field, giving a beating left ventricle and its blood-volume curve. Data: EchoXFlow. **[Videos of different heart types](docs/videos/README.md)**, details in [Exp 6-8](docs/experiment.md).
- **Tested on 21 unseen patients** with settings locked beforehand: outlining only two moments of the beat, the volume error on all other frames is **4.0%** of the blood pumped per beat, against 6.3% for a typical heartbeat curve and 7.4% for a straight line. A standard motion tracker without Gaussians reaches 4.4%; the difference from ours is not significant (p = 0.20).

  ![test result](docs/figures/4d_test_errors.png)
- **3D:** sparse-view 3D reconstruction of the mitral valve from 2D ultrasound slices with 3D Gaussian Splatting. The base paper is **BIGUS** (MICCAI 2026); the data is 3D TEE from the **MVAA** MICCAI 2026 challenge (Task 2).
Background, options and plan: [docs/brainstorm.md](docs/brainstorm.md). What we did and all results: [docs/experiment.md](docs/experiment.md). Setup and run: [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md).

## Layout
| Path | What |
|---|---|
| `bigus/` | BIGUS code (MIT, © Abdelaziz et al.), imported unmodified in commit `2c715d6`; our fixes on top (see `git diff 2c715d6 -- bigus/`) |
| `tools/` | Our code: TEE→BIGUS converter, kernel smoke test, sparse-view study, 4D trainer (`train_4d.py`), motion field, beating chamber, video |
| `docs/` | Brainstorm / plan, setup notes |
| `run_bigus.bat` | Windows launcher (loads MSVC for the CUDA JIT build, uses `.venv`) |
| `data/`, `output/` | Local only (git-ignored): generated slice datasets, training runs |

## Quick start (Windows, RTX 50-series)
See [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md). In short:
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\run_bigus.bat tools\smoke_test_kernel.py
.venv\Scripts\python.exe tools\tee_to_bigus.py --us <mvaa>\t2_tee\train\train_065-US.nii.gz --label <mvaa>\t2_tee\train\train_065-label.nii.gz --out data\TEE_065_rot
.\run_bigus.bat bigus\main.py --mode train --data_dir data/TEE_065_rot --epochs 60 --init_pcd_size 262144 --run_name tee065_rot_e60
```

4D heartbeat (needs the EchoXFlow tooling and one exam next to this repo): the four commands are at the end of Exp 6 in [docs/experiment.md](docs/experiment.md).

## Credits
- EchoXFlow: Stenhede et al. *EchoXFlow: A Beamspace Echocardiography Dataset for Cardiac Motion, Flow, and Function*, NeurIPS 2026 Evaluations and Datasets Track, arXiv:2605.05447. CC BY-NC-SA 4.0; the 4D figures and video here are derived from it and fall under the same license.
- BIGUS: Abdelaziz, Ismail, Mourad, Badran, Torki. *BIGUS: Beam Integrated Gaussian Scattering for Continuous Ultrasound View Synthesis*, MICCAI 2026. https://github.com/YoussifKhaled/BIGUS (MIT; see `bigus/LICENSE`).
- MVAA: MICCAI 2026 Mitral Valve Multimodal Anatomical Analysis Challenge (data not redistributed here).
