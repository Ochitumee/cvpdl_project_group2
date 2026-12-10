# Final project brainstorm (updated 2026-12-10)

Papers we use: **BIGUS** (3D Gaussian Splatting for ultrasound), **GDKVM** (echo video segmentation), **EchoXFlow** (raw echo dataset).
Data: **MVAA** (MICCAI 2026 Mitral Valve Multimodal Anatomical Analysis challenge), plus public CAMUS if needed.
Deadlines: code **Dec 15**, presentation **Dec 17**. GPU: RTX 5060 laptop (8 GB). We can rent a bigger GPU if needed.

---

## 0. Medical terms in plain words

| Term | Plain meaning |
|---|---|
| **Echocardiography ("echo")** | Ultrasound video of the heart. Gray, grainy, fan-shaped images |
| **TTE / TEE** | TTE: probe on the chest (normal echo). **TEE**: probe goes down the throat into the esophagus, right behind the heart, so the picture is much clearer. Used during heart surgery |
| **3D TEE** | The TEE probe records a whole 3D block (volume) instead of a flat slice |
| **Mitral valve** | The "door" between the left upper chamber (left atrium) and the left lower chamber (left ventricle). It has two flaps called **leaflets** (anterior and posterior). Surgeons repair it when it leaks |
| **Left ventricle (LV)** | The main pumping chamber of the heart |
| **Ejection fraction (EF)** | % of blood the LV pushes out per beat: (biggest volume − smallest) / biggest. Normal is about 55–70%. It is the #1 number cardiologists read from echo |
| **ED / ES** | End-diastole (heart most filled, biggest) / end-systole (most squeezed, smallest). EF is computed from these two frames |
| **B-mode** | The normal grayscale ultrasound image |
| **Doppler / color Doppler** | Ultrasound mode that measures **blood speed and direction**, shown as red/blue overlay |
| **Speckle** | The grainy texture in ultrasound. Not just noise: it carries tissue information. BIGUS's main point is to keep it realistic |
| **Scan conversion / beamspace** | The scanner records data along beams (a rectangle in angle × depth = "beamspace"), then warps it into the fan image humans see. EchoXFlow releases the raw rectangle |
| **Segmentation** | Pixel-wise labeling ("this pixel is LV, this is leaflet") |
| **VSD** | Ventricular septal defect: a hole in the wall (**septum**) between the two lower chambers. Seen on echo as a gap in the wall plus a Doppler jet through it |
| **CT** | X-ray 3D scan (MVAA task 1). Not ultrasound |

---

## 1. What the MVAA data actually is (checked locally)

The challenge post lists 3 tasks. Codabench needs a browser bot-check, so **license/usage terms are not confirmed yet. Please read the "Terms" page on https://www.codabench.org/competitions/15662/ yourself.**

| Task | Modality | Our copy | Labels |
|---|---|---|---|
| 1 | Pre-op cardiac CT → mitral valve segmentation | 28 labeled + ~1041 unlabeled, 31 val | yes (28) |
| **2** | **Intra-op 3D TEE → mitral leaflet segmentation** | **105 labeled volumes** + 20 val. E.g. 240×176×208 voxels, ~0.4–0.8 mm | **values 0/1/2 (background + 2 classes, probably anterior/posterior leaflet)** |
| 3 | Surgical endoscope video → 16 classes (tools, valve, ring, blood…) | 6 videos × ~30 labeled frames (sparse) + 1379 unlabeled frames from 46 videos | yes (sparse) |

**Key finding:** Task 2 is real cardiac ultrasound in 3D with ground-truth masks. That is exactly what we need to do 3DGS on the heart and still have something to measure against.

---

## 2. Project options

### Option A: "Rebuild the mitral valve in 3D from a few ultrasound slices" (BIGUS main paper) ⭐ recommended

**Story:** In surgery, doctors usually look at a few **2D** ultrasound slices, not the full 3D volume. Can we take a handful of 2D slices, fit a 3D Gaussian model, and then (a) render any new slice and (b) show where the valve leaflets are in 3D?

**How (implementation):**
1. Take a 3D TEE volume from MVAA Task 2. Cut it into 2D slices along known planes (we know every slice's pose exactly). This is the same synthetic-slicing trick EchoPOSE used.
2. Give BIGUS N training slices, e.g. 8 / 16 / 32. Render the held-out slices and compare them to the real ones (PSNR, SSIM, BIGUS's speckle score).
3. Baseline: classic interpolation between slices, or plain 3DGS.

**Our innovation (pick 1–2):**
- **Semantic Gaussians:** give each Gaussian an extra "leaflet class" value and also render a segmentation map. Then a few labeled slices give a full 3D leaflet mask. Evaluate Dice against the Task 2 3D label.
- **Sparse-view study:** how few slices are enough? This is clinically meaningful: fewer slices means faster scanning.
- **Cardiac-aware initialization:** place the initial Gaussians using the label mask or a strong-edge region (an extension of BIGUS's structure-aware init).

**Why it fits you:** it is 3DGS-centric, cardiac, uses data we already have, and has a ground truth.
**Risks:**
- BIGUS JIT-compiles a custom CUDA kernel. RTX 5060 is Blackwell (compute capability 12.0), which needs **CUDA ≥12.8 + PyTorch built for cu128**, and we must change the kernel's target from sm_70 to sm_120. On Windows it compiles with MSVC instead of gcc, so **WSL2 (Ubuntu) is strongly recommended.**
- BIGUS was built for freehand tracked ultrasound geometry. Our slices need its pose/probe format, so we write a converter.
- **Go/no-go gate:** if BIGUS runs on its own sample data (BITE) by end of Dec 11, continue. Otherwise switch to Option B.

### Option B: "Segment heart chambers in echo video and compute EF" (GDKVM main paper). Safest

**Story:** Automatically outline the LV in every frame of an echo video, find the most-filled and most-squeezed frames, and output the ejection fraction. That is the number a cardiologist would report.

**How:** Train GDKVM on **CAMUS** (500 patients, public, free registration) and reproduce its Dice (~0.937).
**Innovation (pick 1–2):**
- **ED/ES detection + EF head.** The GDKVM paper itself says memory models can't identify cardiac phases.
- **Beamspace input (with EchoXFlow's CAMUS-beamspace):** segment on the raw beam data instead of the fan image. Does it help, and is it faster?
- **3D TEE as "video":** treat the slices of an MVAA Task 2 volume as frames and let GDKVM's memory carry the leaflet mask slice to slice, giving a 3D leaflet segmentation.

**Risks:** no public weights, so we train ourselves. The repo was tested on RTX 5090 (32 GB). On 8 GB we need a smaller batch/resolution, or we rent a 24 GB GPU for a day.

### Option C: Combined pipeline (BIGUS + GDKVM). Most ambitious

GDKVM segments leaflets slice by slice (Option B, third bullet), then BIGUS (Option A) reconstructs the image and labels in 3D from those slices. This is the most impressive version, but it means **two** codebases working in 5 days. Only realistic with ≥4 people and a rented GPU. Treat it as a stretch goal.

### Where EchoXFlow and VSD fit
- **EchoXFlow:** use its **CAMUS-beamspace** in Option B, or its 3D LV meshes as extra 3D data for Option A. Cite it as the data source plus the motivation for "physics-native" ultrasound.
- **VSD:** no public labeled data, so it is motivation and future work ("same pipeline → septum + Doppler jet → VSD screening").

---

## 3. Recommendation

**Main paper = BIGUS (Option A), with the semantic-Gaussian innovation on MVAA Task 2 TEE.**
In parallel, one teammate sets up **GDKVM on CAMUS (Option B)** as a backup, or as the 2D-segmentation part if we reach Option C.

### 5-day plan
| Day | BIGUS track | GDKVM track |
|---|---|---|
| Dec 10 | WSL2 + CUDA 12.8 + PyTorch cu128; compile the BIGUS kernel for sm_120; run on BITE sample | Register CAMUS; set up env |
| Dec 11 | **Gate:** BIGUS works? Write the TEE→slices converter (poses) | Start baseline training (rent a GPU if 8 GB is too slow) |
| Dec 12 | Sparse-view experiments on ~5–10 TEE cases | Baseline results; ED/ES + EF head |
| Dec 13 | Semantic Gaussian channel → leaflet Dice | EF evaluation / beamspace run |
| Dec 14 | Figures, novel-slice renders, 3D view of leaflets | Figures |
| Dec 15 | Code freeze, README | Code freeze |
| Dec 16–17 | Slides + rehearsal | |

## 4. Still to confirm
1. MVAA terms of use for a course project (Codabench page).
2. Team size, and who takes which track.
3. Whether the teacher wants exactly one "selected paper" (then BIGUS is the main paper and the others are supporting).
