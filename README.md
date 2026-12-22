# Real-Time CV Object & Particle Size Analyzer

A high-performance, modular computer vision pipeline and interactive Streamlit dashboard for real-time object and particle segmentation, persistent multi-object tracking, calibrated Particle Size Distribution (PSD) analytics, batch processing, and quantitative benchmarking.

## Key Features

- **3 Modular Segmentation Engines**
  - **Contours (CPU):** Ultra-fast thresholding & contour extraction for cleanly separated particles.
  - **Watershed (CPU):** Distance-transform watershed splitting for noisy and overlapping/touching particles.
  - **Custom YOLOv8n-seg (GPU):** Deep-learning instance segmentation fine-tuned on an auto-labeled synthetic microscopy dataset (`models/particle_yolov8n_seg.pt`) with PyTorch/CUDA acceleration.
- **Persistent Multi-Object Tracking:** Lightweight centroid tracker (`src/tracker.py`) assigns persistent `T#` IDs, draws motion trails, and counts **unique particles** across video/webcam frames to prevent double-counting.
- **Calibrated PSD Analytics:** Computes per-particle geometry (`area`, `perimeter`, `eq_diameter`, `width`, `height`, `aspect_ratio`, `circularity`, `solidity`, `centroid`) and distribution metrics (`D10`, `D50`, `D90`, `Span`) in either pixels (`px`) or calibrated microns (`µm`).
- **5 Interactive Modes in Streamlit**
  1. **Built-in Sample** (clean, noisy, overlapping synthetic datasets)
  2. **Upload Image** (single PNG / JPG / TIF)
  3. **Batch Processing** (multi-image queue with progress bar, preview grid, Summary CSV & All-Particles CSV exports)
  4. **Video / Webcam (Real-Time)** (live FPS HUD, In-Frame & Unique Tracked counts, streaming KPIs, frame-by-frame CSV export)
  5. **Benchmark Comparison** (side-by-side latency & throughput testing with Plotly bar charts and CSV export)

## Benchmark Results (Speed & Count)

Measured on `data/raw/overlapping_particles.png` (10-run average, after GPU warm-up) using **NVIDIA GeForce RTX 5050 Laptop GPU (CUDA 12.8)**, Python 3.12, PyTorch 2.11:

| Engine | Avg Latency (ms) | FPS | Detected Count | D50 (px) | Span |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Contours (CPU)** | 3.43 | 291.3 | 4 *(merged blobs)* | 113.41 | 0.230 |
| **Watershed (CPU)** | 44.00 | 22.7 | **10** *(exact)* | 70.79 | 0.281 |
| **YOLOv8n-seg (GPU, Custom)** | **18.48** | **54.1** | **10** *(exact)* | **71.92** | **0.207** |

## Ground-Truth Evaluation (60 Val Images, 795 Instances)

Evaluated via `python -m src.evaluate` against exact polygon ground-truth masks with uneven illumination (vignetting), noise, elliptical crystals, and heavy overlap:

| Engine | Precision | Recall | F1@0.5 | Mean IoU | Count MAE | D50 Err (%) | Avg ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Contours (CPU)** | 0.787 | 0.274 | 0.407 | 0.904 | 8.63 | 316.11 | **3.1** |
| **Watershed (CPU)** | 0.721 | 0.481 | 0.577 | 0.893 | 4.42 | 66.58 | 47.5 |
| **YOLOv8n-seg (GPU, Custom)** | **0.917** | **0.859** | **0.887** | 0.874 | **0.97** | **8.14** | 44.7 |

*Custom YOLOv8n-seg training validation (`35 epochs`, `~3.7 min` on RTX 5050): **Box mAP50 = 0.966** (`mAP50-95 = 0.865`), **Mask mAP50 = 0.888** (`mAP50-95 = 0.630`).*

## Project Structure

- `app.py` - Streamlit dashboard (5 interactive modes)
- `src/dataset_builder.py` - Synthetic microscopy generator with auto-exported YOLO-seg polygon labels
- `src/train_yolo.py` - GPU fine-tuning pipeline saving best weights to `models/particle_yolov8n_seg.pt`
- `src/evaluate.py` - Ground-truth instance evaluation (`Precision`, `Recall`, `F1@0.5`, `Mean IoU`, `Count MAE`, `D50 Err %`)
- `src/tracker.py` - Multi-object centroid tracker with persistent `T#` IDs and unique counting
- `src/segmenter.py` - OpenCV Contours & Watershed segmentation engines
- `src/yolo_segmenter.py` - GPU-accelerated YOLOv8-seg wrapper (auto-loads custom weights)
- `src/metrics.py` - Geometric measurements & PSD summary (`D10`/`D50`/`D90`/`Span`)
- `src/video_processor.py` - Real-time video & webcam streaming with tracking HUD
- `src/benchmark.py` - CLI & in-memory engine benchmarking utility
- `src/generate_samples.py` - Synthetic clean, noisy, and overlapping test image generator
- `tests/test_pipeline.py` - Automated regression checks for segmentation & calibration

## Quick Start

1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt` *(optional GPU: install CUDA-matched PyTorch from pytorch.org)*
4. `python -m src.generate_samples`
5. `python -m src.dataset_builder`
6. `python -m src.train_yolo --epochs 35 --batch 8`
7. `python -m src.evaluate`
8. `python -m tests.test_pipeline`
9. `python -m src.benchmark`
10. `streamlit run app.py`

## Verification

`python -m tests.test_pipeline` verifies:
- Clean contours: `12/12`
- Noisy watershed: `10/10`
- Overlapping contours: `4` merged blobs
- Overlapping watershed: `10/10` split particles
- Calibration D50: `60.99 px -> 30.49 µm`
