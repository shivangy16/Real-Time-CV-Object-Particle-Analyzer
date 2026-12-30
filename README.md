# Real-Time CV Object & Particle Size Analyzer

[![CI](https://github.com/shivangy16/Real-Time-CV-Object-Particle-Analyzer/actions/workflows/ci.yml/badge.svg?branch=shivangy16)](https://github.com/shivangy16/Real-Time-CV-Object-Particle-Analyzer/actions/workflows/ci.yml)

A modular computer vision pipeline, headless CLI, and interactive Streamlit dashboard for real-time particle segmentation, persistent multi-object tracking, calibrated Particle Size Distribution (PSD) analytics, and quantitative systems benchmarking.

Rather than stopping at a working prototype, this repository documents **closed-loop engineering across three bottlenecks**: profiling and eliminating CPU post-processing stalls (~9× speedup on dense frames), closing a measured synthetic-to-real domain gap with domain randomization and hard negatives (541 → 0 hard-negative false positives), and running an isolation ablation on multi-object tracking (51.5% → 94.6% IDF1).

---

## Key Features

- **3 Modular Segmentation Engines**
  - **Contours (CPU):** Fast thresholding and external contour extraction for cleanly separated particles.
  - **Watershed (CPU):** Distance-transform watershed splitting for noisy and overlapping/touching particles.
  - **Custom YOLOv8n-seg (GPU):** Instance segmentation fine-tuned on synthetic microscopy data with two preserved weight versions:
    - `models/particle_yolov8n_seg.pt` (`v1`, synthetic-only baseline)
    - `models/particle_yolov8n_seg_v2.pt` (`v2`, domain-randomized + hard negatives)
  - Batched host transfers + `result.masks.xy` polygon extraction + single `cv2.fillPoly` combined mask (zero per-particle CUDA sync stalls), plus opt-in larger-wins ROI containment suppression (`containment_thresh=0.85` for glare-heavy scenes, default `None`).
- **Persistent Multi-Object Tracking (`src/tracker.py`)**
  - **`KalmanHungarianTracker`** (default in `src/video_processor.py`): Constant-velocity Kalman filter with numerically stable Joseph-form covariance updates, Hungarian optimal assignment (`scipy.optimize.linear_sum_assignment`), log-area similarity cost, and track confirmation (`min_hits=3`) to reject single-frame clutter spikes.
  - **`CentroidTracker`**: Greedy nearest-neighbor baseline retained for reproducible A/B comparison.
- **Scientific PSD Analytics (`src/metrics.py`)**
  - Contour-moment centroids (`cv2.moments`), geometry (`area`, `perimeter`, `eq_diameter`, `circularity`, `solidity`), and rotation-invariant `cv2.minAreaRect` metrics (`major_axis`, `minor_axis`, `orientation_deg`, true `aspect_ratio` alongside `bbox_aspect_ratio`; on a 45°-rotated `120×30` rod, `bbox_aspect_ratio=1.000` while `aspect_ratio=4.048`).
  - Number-weighted percentiles (`D10`, `D50`, `D90`, `Span`) plus moment-weighted diameters: **Sauter mean `D[3,2]`** (surface-area weighted) and **De Brouckere mean `D[4,3]`** (volume/mass weighted).
  - Optional spatial calibration (`px` → `µm`) and **border-particle rejection** (`touches_border` / `exclude_border=True`) across all 3 engines to prevent frame-edge clipping bias.
- **Headless CLI (`src/cli.py`)**
  - Single-image or batch-folder execution supporting `--engine contours|watershed|yolo-v2|yolo-v1`, `--containment-thresh`, `--um-per-px`, `--exclude-border`, and `--save-annotated`, exporting `summary.csv`, `particles.csv`, and `summary.json`.
- **5 Interactive Modes in Streamlit (`app.py`)**
  1. Built-in Sample (clean, noisy, overlapping synthetic sets)
  2. Upload Image (PNG / JPG / TIF)
  3. Batch Processing (multi-image queue, preview grid, Summary & All-Particles CSV exports)
  4. Video / Webcam (built-in `tracking_demo.mp4` or upload/webcam, live HUD with `D[3,2]`/`D[4,3]`, Unique Tracked & Border Excluded counts, temp-file cleanup, CSV export)
  5. Benchmark Comparison (side-by-side latency & throughput charts synced with `v2`/`v1`, containment suppression, border exclusion & calibration)
  - Shared sidebar controls for `v2`/`v1` weights, opt-in containment suppression, `exclude_border`, and direct or **Known Reference Length** (`µm / px`) calibration.
- **Automated Testing & CI (`.github/workflows/ci.yml`)**
  - `pytest` unit and integration suite (`tests/test_suite.py`, **11 passing tests**) covering exact `D[3,2]`/`D[4,3]` math, border rejection, rotation-invariant `minAreaRect` geometry, nested containment suppression, Joseph-form covariance symmetry/PSD stability, clutter suppression, area-based swap resistance, segmentation regressions, and CLI validation/smoke tests.

---

## 1. End-to-End Speed & Post-Processing Optimization

Measured on **NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM, CUDA 12.8)**, Python `3.12.10`, PyTorch `2.11.0+cu128`, Ultralytics `8.4.249`.

### Pure Inference: PyTorch vs. ONNX (`src/export_and_benchmark.py`)
30 timed runs on `overlapping_particles.png` (5 warm-up runs):

| Runtime | Size (MB) | Avg Latency (ms) | P95 (ms) | FPS | Speedup | Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (CUDA) | 6.71 | 7.94 | 9.57 | 125.9 | 1.00× | 10 |
| ONNX FP32 (ORT-GPU) | 13.16 | 10.46 | 18.97 | 95.6 | 0.76× | 10 |
| **ONNX FP16 (ORT-GPU)** | **6.62** | **8.19** | **9.99** | **122.1** | **0.97×** | **10** |

> **Finding:** GPU inference itself already exceeded **120 FPS** (`~8 ms`). Slow live frame rates had to be happening somewhere in Python post-processing.

### Stage-by-Stage Profiling (`src/profile_pipeline.py`)
Profiling the original `segment_yolo()` (`draw=True`, 10 runs after warm-up) revealed the real bottleneck:

| Sample | Dets | Predict | Host Transfer | Mask/Contours | Metrics | Draw | Total | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overlapping` (light) | 10 | 57.56 ms | 10.82 ms | 40.56 ms | 1.49 ms | 7.32 ms | 117.76 ms | 8.5 |
| `real_mitosis` (dense) | 326 | 17.44 ms | 112.13 ms | 118.66 ms | 2.20 ms | 6.88 ms | 257.31 ms | 3.9 |
| `real_gravel` (stress) | 456 | 15.65 ms | 130.28 ms | 159.66 ms | 5.68 ms | 17.61 ms | 328.87 ms | 3.0 |

Ultralytics returned full-resolution `float32` masks (`(456, 512, 512)` ≈ **456 MiB/frame** on `real_gravel`), copied one tensor at a time with per-particle `.item()` CUDA sync stalls, then redundantly resized and ran `cv2.findContours` on the full image for every instance. GPU `predict` accounted for only **4.8–6.8%** of frame time on dense scenes.

### Fix & Before/After Benchmark (`src/bench_postproc.py` + `src/yolo_segmenter.py`)
Switching to a single batched host transfer for box metadata, Ultralytics' native `result.masks.xy` polygons, and a single `cv2.fillPoly` call for `combined_mask` (with `cv2` imported at module level in `src/metrics.py`) eliminated the per-particle stalls without sacrificing count or `D50` parity:

| Workload (raw → `≥100 px²`) | Baseline Total (`draw=False`) | Optimized `segment_yolo()` (`draw=False`) | Optimized `segment_yolo()` (`draw=True`) | Speedup (`draw=False`) | D50 (`base → opt`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `overlapping` (10 → 10) | 17.35 ms (57.6 FPS) | **11.12 ms (89.9 FPS)** | 14.48 ms (69.1 FPS) | **1.56×** | 71.92 → 71.92 px |
| `real_mitosis` (326 → 133) | 191.37 ms (5.2 FPS) | **21.35 ms (46.8 FPS)** | 24.99 ms (40.0 FPS) | **8.96×** | 12.36 → 12.39 px |
| `real_gravel` (456 → 427/428) | 276.99 ms (3.6 FPS) | **31.41 ms (31.8 FPS)** | 42.62 ms (23.5 FPS) | **8.82×** | 17.77 → 17.79 px |

![End-to-End Latency Optimization](docs/assets/latency_optimization.png)

*Note: `bench_postproc.py` also tested a tight-crop `roi_u8` path (`24.5 FPS` on `real_mitosis`, `18.6 FPS` on `real_gravel`); `masks.xy` beat it on both speed and simplicity while keeping `D50` within `0.03 px`.*

---

## 2. Closing the Synthetic-to-Real Domain Gap (`v1` vs. `v2` Ablation)

### Root Cause
`v1` (`src/dataset_builder.py`) trained exclusively on flat, solid-fill ellipses against uniform backgrounds with zero empty negative samples. When evaluated on real camera and fluorescence images from `scikit-image` (`src/domain_gap_eval.py`), `v1` hallucinated heavily on metallic glare (`real_coins`: 105 detections for 24 coins) and granular stone texture (`real_gravel`: 456 detections).

### Controlled Intervention (`src/dataset_builder_v2.py`)
To isolate **data engineering**, architecture and training hyperparameters were held identical to `v1` (`yolov8n-seg.pt`, `imgsz=640`, `batch=8`, `epochs=35`, `patience=12`). All real test images remained **100% held out** (zero training leakage).
- **280 train + 60 val positives:** Multi-octave fractal background textures, directional lighting ramps, scratches, internal dome/glint shading, optical rim contrast, lower-contrast particles, and a 20% small/dense regime.
- **80 train + 20 val hard negatives (empty labels):** Non-circular granular noise, anisotropic streaks, specular glare spots, lighting ramps, and fine dust specks.

![v2 Domain-Randomized Training Preview](docs/assets/v2_train_preview.jpg)

*`v2` validation (`80 images`, `1,147 instances`, early-stopped at epoch 18 with best weights at epoch 6 in `~1.7 min` on RTX 5050): **Box mAP50 = 0.948** (`mAP50-95 = 0.813`), **Mask mAP50 = 0.902** (`mAP50-95 = 0.654`).*

### Ablation Results (`python -m src.ablation_v1_v2`)

**A. Original `v1` Validation Set (795 GT instances, `conf=0.25`, `area≥100`) — Regression Check**

| Model | Precision | Recall | F1@0.5 | Mean IoU | Count MAE | D50 Err % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` (synth-only) | 0.917 | **0.859** | 0.887 | **0.875** | **0.97** | 8.06 |
| **`v2` (domain+neg)** | **0.939** | **0.859** | **0.898** | 0.869 | 1.20 | **5.77** |

**B. Hard `v2` Validation Positives (1,147 GT instances, `conf=0.25`, `area≥100`) — Domain Shift**

| Model | Precision | Recall | F1@0.5 | Mean IoU | Count MAE | D50 Err % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` (synth-only) | 0.754 | **0.878** | 0.811 | 0.871 | 4.67 | 10.48 |
| **`v2` (domain+neg)** | **0.931** | 0.874 | **0.901** | **0.874** | **1.58** | **5.11** |

**C. Hard `v2` Negatives (20 empty glare/texture images, raw boxes)**

| Model | FP Imgs @0.25 | Total FP @0.25 | FP/Img @0.25 | FP Imgs @0.50 | Total FP @0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1` (synth-only) | 17/20 | 541 | 27.05 | 7/20 | 22 |
| **`v2` (domain+neg)** | **0/20** | **0** | **0.00** | **0/20** | **0** |

**D. Held-Out Real Images (raw boxes, zero training leakage)**

| Real Image | `v1` @0.25 | `v2` @0.25 | `v1` @0.50 | `v2` @0.50 | `v1` Mean Conf | `v2` Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `real_coins` (24 coins) | 105 | **39** | 37 | **25** | 0.467 | **0.616** |
| `real_mitosis` (nuclei)* | 326 | 252 | 263 | 191 | 0.655 | 0.637 |
| `real_gravel` (texture) | 456 | **64** | 72 | **12** | 0.384 | 0.382 |

![v1 vs v2 Ablation Summary](docs/assets/v1_vs_v2_ablation.png)

### Visual Failure-Mode Comparison & Honest Tradeoffs

| `real_coins` (glare & shadows: 105 → 39 @0.25, 25 @0.50) | `real_gravel` (high-freq texture: 456 → 64 @0.25, 12 @0.50) |
| :---: | :---: |
| ![real_coins v1 vs v2](docs/assets/ablation_real_coins.jpg) | ![real_gravel v1 vs v2](docs/assets/ablation_real_gravel.jpg) |

![real_mitosis v1 vs v2](docs/assets/ablation_real_mitosis.jpg)

> **Honest Tradeoff (`*real_mitosis`):** `data.human_mitosis()` ships without ground-truth instance masks, so raw count alone does not prove higher accuracy. Visually, `v2` suppresses glare and nested duplicates dramatically on `real_coins` and quiets almost all false grain detections on `real_gravel`, but it **misses some very small, faint, low-contrast nuclei** in `real_mitosis`—a classic precision–recall tradeoff. Both weight files are preserved and selectable via `src/cli.py --engine yolo-v2|yolo-v1` and `resolve_model_path()`.

### Opt-In Nested Containment Suppression (`suppress_contained_contours()`)
Standard box NMS misses small glare masks nested completely *inside* a larger coin. Benchmarking **larger-wins ROI containment suppression** (keeping the enclosing mask even when the inner glare spot has higher confidence) shows a clear precision–recall tradeoff:

| Model / Eval Set (`conf=0.25`, `area≥100`) | Off (F1 / Count) | `0.85` (F1 / Count) | Dropped | Avg Overhead |
| :--- | :---: | :---: | :---: | :---: |
| `v2` on `v1_val` (795 GT) | **0.8975** | 0.8921 | 11 | 0.116 ms |
| `v2` on `v2_hard_val` (1,147 GT) | **0.9015** | 0.9010 | 10 | 0.179 ms |
| `v1` on `v1_val` (795 GT) | 0.8876 | **0.8903** | 7 | 0.119 ms |
| `v1` on `v2_hard_val` (1,147 GT) | 0.8124 | **0.8164** | 22 | 0.223 ms |
| `v2` on `real_coins` (24 coins) | 39 (`D50=28.81 px`) | **32 (`D50=37.14 px`)** | 7 | 0.44 ms |
| `v2` on `real_mitosis` (nuclei)* | 93 | 93 | 0 | 1.33 ms |
| `v2` on `real_gravel` (texture) | 60 | 58 | 2 | 0.67 ms |

*`v1` on `real_gravel` (`428` dets) incurs `26.04 ms` suppression overhead. Because always-on `0.85` slightly trims `v2` recall on synthetic occluded particles (`v1_val`: `−0.0054` F1), containment suppression defaults to **off (`None`)** and is exposed as an opt-in toggle/flag (`0.85` preset in `app.py`, `--containment-thresh 0.85` in `src/cli.py`).*

---

## 3. Multi-Object Tracking Isolation Ablation (`src/benchmark_tracker.py`)

### 2-Particle Crossing + 1-Frame Full Occlusion

| Tracker | Unique IDs (ideal: 2) | ID Switches |
| :--- | :---: | :---: |
| Greedy `CentroidTracker` | 2 | 2 |
| **`KalmanHungarianTracker`** | **2** | **0** |

### 30-Particle Stress Sequence (120 frames, mixed sizes, burst occlusions, dropouts & Poisson clutter)

| Config | MOTA (%) | IDF1 (%) | IDSW | Frag | FP | FN | Unique (ideal: 30) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CentroidTracker` (greedy) | 83.8 | 51.5 | 121 | 183 | 233 | 230 | 240 |
| `K+H` pos only (`min_hits=1`) | 86.4 | 80.8 | 31 | 180 | 231 | 228 | 192 |
| `K+H` + area (`min_hits=1`) | 87.0 | 85.7 | 10 | 179 | 230 | 227 | 201 |
| `K+H` pos only (`min_hits=3`) | 91.4 | 91.9 | 7 | 180 | 6 | 295 | 35 |
| **`K+H` + area (`min_hits=3`, default)** | **91.6** | **94.6** | **4** | **178** | **5** | **293** | **34** |
| `K+H` + area + soft Maha (`min_hits=3, Q=3`) | 91.6 | 90.3 | 5 | 179 | 0 | 297 | 35 |
| `K+H` pos only (`min_hits=3, Q=3`) | 91.1 | 90.3 | 11 | 179 | 8 | 301 | 38 |

![Tracker Isolation Ablation](docs/assets/tracker_ablation.png)

> **Key Engineering Finding:** Adding Mahalanobis gating looked better on paper, but **hurt `IDF1` (`94.6% → 90.3%`)** under curved multi-frame occlusions and boundary bounces because linear-velocity covariance bounds rejected valid re-attachments and spawned new tracks. Therefore `KalmanHungarianTracker` defaults to **`use_mahalanobis=False`, `min_hits=3`, and `area_weight=25.0`** (keeping Mahalanobis gating available as an opt-in parameter).

### Built-In End-to-End Tracking Demo (`src/generate_demo_video.py`)
Generates a deterministic `640×480`, `120`-frame (`20 fps`) brightfield sequence (`data/raw/tracking_demo.mp4`) with 8 smooth dome-shaded beads, a head-on center crossing (frame 50), a 2-frame dropout (frames 75–76), and 4 single-frame clutter specks:
- `watershed`: **35.5 FPS**, `unique=8/8`, `D50=33.29 px`, `D[3,2]=36.88 px`, `D[4,3]=38.31 px`
- `yolo-v2`: **91.9 FPS**, `unique=8/8`, `D50=33.95 px`, `D[3,2]=37.30 px`, `D[4,3]=38.66 px`

---

## 4. Real Electron Microscopy Zero-Shot Benchmark (EMPS)

To measure generalization on **real, human-annotated microscopy** with zero training leakage, every engine was evaluated zero-shot via `python -m src.eval_emps` on the full **`test.csv`** split of the [EMPS dataset](https://github.com/by256/emps) (CC BY 4.0): **99 images, 2,314 GT particle masks (`area >= 100 px²`)**, spanning **63 dark-on-bright** and **36 bright-on-dark** micrographs.

### Overall (`test.csv`, 99 images, exact mask IoU @ 0.50, `conf=0.25`)

| Engine | Precision | Recall | F1@0.5 | Mean IoU | Count MAE | D50 Err % | Pool D50 (`pred / GT`) | Avg ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Contours (`dark`) | 0.494 | 0.210 | 0.295 | 0.764 | 16.01 | 313.8 | 37.4 / 50.5 px | **1.2** |
| Contours (`bright`) | 0.279 | 0.125 | 0.172 | 0.752 | 18.37 | 394.8 | 29.1 / 50.5 px | **1.2** |
| Watershed (`dark`) | 0.241 | 0.379 | 0.295 | 0.799 | 19.53 | 62.7 | 36.9 / 50.5 px | 155.1 |
| Watershed (`bright`) | 0.128 | 0.193 | 0.154 | 0.778 | 19.75 | 92.8 | 31.0 / 50.5 px | 145.6 |
| YOLOv8n-seg `v1` (synth) | 0.235 | 0.548 | 0.330 | 0.731 | 31.13 | 54.5 | 29.3 / 50.5 px | 27.9 |
| YOLOv8n-seg `v2` (dom+neg) | 0.551 | **0.670** | 0.605 | **0.807** | 9.12 | 42.3 | 34.2 / 50.5 px | 19.0 |
| **YOLOv8n-seg `v2` (`cont=0.85`)** | **0.565** | 0.669 | **0.613** | **0.807** | **8.63** | **41.7** | **35.0 / 50.5 px** | 19.9 |

### Polarity Split (Why Fixed-Threshold Classical Methods Collapse)

| Subset | Watershed *(matched polarity)* | `yolo-v1` | `yolo-v2` | `yolo-v2` (`cont=0.85`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dark-on-bright (`n=63`)** | F1 `0.438` (`101.5 ms`) | F1 `0.399` (`28.5 ms`) | F1 `0.649` (`18.8 ms`) | **F1 `0.655` (`19.8 ms`)** |
| **Bright-on-dark (`n=36`)** | F1 `0.381` (`123.0 ms`) | F1 `0.245` (`26.8 ms`) | F1 `0.542` (`19.5 ms`) | **F1 `0.552` (`20.0 ms`)** |

*Wrong-polarity classical settings drop near zero (`watershed (bright)` on dark images: F1 **`0.001`**; `watershed (dark)` on bright images: F1 **`0.041`**). `yolo-v2` handles both polarities with a single model, beating even polarity-matched Watershed by **+0.16 to +0.21 F1** in **~5–6× less latency**.*

![EMPS Zero-Shot Benchmark](docs/assets/emps_benchmark.png)

![EMPS Zero-Shot Visual Comparison](docs/assets/emps_zero_shot.jpg)

> **Honest Limitation:** Across all engines, pooled predicted `D50` (`34.2–35.0 px`) underestimates the true EMPS median (`50.5 px`, `D50 Err ~42%`). Rough, agglomerated electron-microscopy particles tend to fragment or lose low-contrast rims without real EM fine-tuning — making in-domain fine-tuning (e.g., on EMPS `train.csv`) a natural next iteration.

---

## 5. Classical vs. Deep-Learning Baselines (Original `v1` Suite)

**Speed & Count on `data/raw/overlapping_particles.png` (10-run avg, warm GPU)**

| Engine | Avg Latency (ms) | FPS | Detected Count | D50 (px) | Span |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Contours (CPU) | 3.43 | 291.3 | 4 *(merged blobs)* | 113.41 | 0.230 |
| Watershed (CPU) | 44.00 | 22.7 | **10** *(exact)* | 70.79 | 0.281 |
| YOLOv8n-seg (GPU, `v1`) | 18.48 | 54.1 | **10** *(exact)* | 71.92 | 0.207 |

**Ground-Truth Instance Evaluation (`python -m src.evaluate`, 60 `v1` val images, 795 instances)**

| Engine | Precision | Recall | F1@0.5 | Mean IoU | Count MAE | D50 Err (%) | Avg ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Contours (CPU) | 0.787 | 0.274 | 0.407 | **0.904** | 8.63 | 316.11 | **3.1** |
| Watershed (CPU) | 0.721 | 0.481 | 0.577 | 0.893 | 4.42 | 66.58 | 47.5 |
| YOLOv8n-seg (GPU, `v1`) | **0.917** | **0.859** | **0.887** | 0.874 | **0.97** | **8.14** | 44.7 |

*(Legacy `src/evaluate.py` runs `result.masks.data`; `src/ablation_v1_v2.py` uses the production `result.masks.xy` path, giving `v1` Mean IoU `0.875` and D50 Err `8.06%`.)*

**Updated `src/benchmark.py` (`overlapping_particles.png`, 10-run avg, `0.5 µm/px`, `exclude_border=True`)**

| Engine | Avg Latency (ms) | FPS | Count | D50 (µm) | D[3,2] (µm) | D[4,3] (µm) | Span |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Contours (CPU) | 1.64 | 608.2 | 4 *(merged)* | 56.70 | 57.14 | 57.73 | 0.230 |
| Watershed (CPU) | 46.77 | 21.4 | **10** | 35.39 | 36.05 | 36.48 | 0.281 |
| YOLOv8n-seg `v1` (GPU) | 12.39 | 80.7 | **10** | 35.96 | 36.38 | 36.62 | 0.207 |
| **YOLOv8n-seg `v2` (GPU)** | **12.77** | **78.3** | **10** | **38.17** | **37.46** | **37.68** | **0.208** |

---

## Project Structure

- `app.py` — Streamlit dashboard (5 interactive modes)
- `src/cli.py` — Headless single-image / batch CLI (`summary.csv`, `particles.csv`, `summary.json`)
- `src/segmenter.py` — OpenCV Contours & Watershed engines (with border detection)
- `src/yolo_segmenter.py` — Optimized YOLOv8n-seg wrapper (`masks.xy`, batched transfers, `v1`/`v2` resolver)
- `src/metrics.py` — Contour-moment geometry, `D10`/`D50`/`D90`/`Span`, `D[3,2]`/`D[4,3]`, border exclusion
- `src/tracker.py` — `KalmanHungarianTracker` (Joseph form, area cost, `min_hits`) & `CentroidTracker`
- `src/video_processor.py` — Live video/webcam pipeline with `v2`/`v1` selection, containment suppression, border exclusion & PSD HUD
- `src/generate_demo_video.py` — Generates deterministic brightfield tracking demo video (`data/raw/tracking_demo.mp4`)
- `src/eval_emps.py` — Zero-shot real electron microscopy benchmark on EMPS `test.csv` (overall + polarity breakdown + charts)
- `src/dataset_builder.py` / `src/dataset_builder_v2.py` — Synthetic `v1` & domain-randomized `v2` generators
- `src/train_yolo.py` — GPU fine-tuning script (supports custom `--data`, `--name`, `--out`, `--seed`)
- `src/profile_pipeline.py` / `src/bench_postproc.py` / `src/export_and_benchmark.py` — Profiling, post-proc A/B, ONNX FP16/FP32 benchmarks
- `src/domain_gap_eval.py` / `src/ablation_v1_v2.py` — Real-image evaluation & controlled `v1` vs `v2` ablation
- `src/benchmark_tracker.py` — 2-particle crossing & 30-particle MOTA/IDF1 isolation ablation
- `src/generate_readme_assets.py` — Reproduces charts & side-by-side figures in `docs/assets/`
- `tests/test_pipeline.py` / `tests/test_suite.py` — Legacy verification + `pytest` CI suite

---

## Quick Start & Reproduction

```powershell
# Setup
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt  # optional GPU: install CUDA-matched PyTorch

# Generate samples & run automated tests
python -m src.generate_samples
python -m tests.test_pipeline
python -m pytest -v

# Headless CLI examples (adds D[3,2], D[4,3], border exclusion & JSON/CSV export)
python -m src.cli --input data/raw/overlapping_particles.png --engine watershed --um-per-px 0.5 --exclude-border --save-annotated
python -m src.cli --input data/raw/overlapping_particles.png --engine yolo-v2 --um-per-px 0.5 --exclude-border --save-annotated
python -m src.cli --input path/to/glare_coins.png --engine yolo-v2 --containment-thresh 0.85 --save-annotated

# Reproduce datasets, training, ablations & profiling
python -m src.dataset_builder
python -m src.train_yolo --epochs 35 --batch 8
python -m src.dataset_builder_v2
python -m src.train_yolo --data data/yolo_dataset_v2/data.yaml --epochs 35 --batch 8 --name yolov8n_seg_v2 --out models/particle_yolov8n_seg_v2.pt
python -m src.domain_gap_eval
python -m src.ablation_v1_v2
python -m src.profile_pipeline
python -m src.bench_postproc
python -m src.generate_demo_video
python -m src.eval_emps --emps-dir ..\emps_dataset  # requires external clone of by256/emps
python -m src.benchmark_tracker

# Launch interactive dashboard
streamlit run app.py
```

*Sample CLI output on `overlapping_particles.png` (`0.5 µm/px`, `--exclude-border`):*
- `watershed`: `count=10`, `D50=35.39 µm`, `D[3,2]=36.05 µm`, `D[4,3]=36.48 µm`, `Span=0.281` (`50.74 ms`)
- `yolo-v2`: `count=10`, `D50=38.17 µm`, `D[3,2]=37.46 µm`, `D[4,3]=37.68 µm`, `Span=0.208` *(cold-start single-image CLI call includes model load: `3.26 s`)*

## Verification

`python -m tests.test_pipeline` verifies:
- Clean contours: `12/12`
- Noisy watershed: `10/10`
- Overlapping contours: `4` merged blobs
- Overlapping watershed: `10/10` split particles
- Calibration D50: `60.99 px -> 30.49 µm`
