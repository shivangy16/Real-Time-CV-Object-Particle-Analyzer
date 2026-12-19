# 🔬 Real-Time CV Object & Particle Size Analyzer

A high-performance, modular computer vision pipeline and interactive Streamlit dashboard for real-time object and particle segmentation, calibrated Particle Size Distribution (PSD) analytics, batch processing, and engine benchmarking.

## ✨ Key Features

- **3 Modular Segmentation Engines**
  - **Contours (CPU):** Ultra-fast thresholding & contour extraction for cleanly separated particles.
  - **Watershed (CPU):** Distance-transform watershed splitting for high-precision separation of noisy and overlapping/touching particles.
  - **YOLOv8n-seg (GPU):** Deep-learning instance segmentation accelerated with PyTorch/CUDA for class-aware real-world object detection.
- **Calibrated PSD Analytics:** Computes per-particle geometry (`area`, `perimeter`, `eq_diameter`, `width`, `height`, `aspect_ratio`, `circularity`, `solidity`, `centroid`) and distribution metrics (`D10`, `D50`, `D90`, `Span`) in either pixels (`px`) or calibrated microns (`µm`).
- **5 Interactive Modes in Streamlit**
  1. **Built-in Sample** (clean, noisy, overlapping synthetic datasets)
  2. **Upload Image** (single PNG / JPG / TIF)
  3. **Batch Processing** (multi-image queue with progress bar, preview grid, Summary CSV & All-Particles CSV exports)
  4. **Video / Webcam (Real-Time)** (live FPS HUD, streaming KPIs, frame-by-frame CSV export)
  5. **Benchmark Comparison** (side-by-side latency & throughput testing with Plotly bar charts and CSV export)

## 📊 Benchmark Results

Measured on `data/raw/overlapping_particles.png` (10-run average, after GPU warm-up) using **NVIDIA GeForce RTX 5050 (CUDA 12.8)**, Python 3.12, PyTorch 2.11:

| Engine | Avg Latency (ms) | FPS | Detected Count | D50 (px) | Span |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Contours (CPU)** | 4.46 | 224.4 | 4 *(merged blobs)* | 113.41 | 0.230 |
| **Watershed (CPU)** | 67.27 | 14.9 | **10** *(exact)* | **70.79** | **0.281** |
| **YOLOv8n-seg (GPU)** | 10.48 | 95.4 | 0 *(COCO-pretrained)* | 0.00 | 0.000 |

*Note: On `clean_particles.png` inside Streamlit, both Contours and Watershed detect 12/12 particles (`D50: 60.99 px`, `Span: 0.576`). YOLOv8n-seg excels on real-world COCO classes at ~47–95 FPS on GPU.*

## 🗂️ Project Structure

- `app.py` — Streamlit dashboard (5 interactive modes)
- `src/generate_samples.py` — Synthetic clean, noisy, and overlapping particle generator
- `src/segmenter.py` — OpenCV Contours & Watershed segmentation engines
- `src/yolo_segmenter.py` — GPU-accelerated YOLOv8-seg wrapper
- `src/metrics.py` — Geometric measurements & PSD summary (D10/D50/D90/Span)
- `src/video_processor.py` — Real-time video & webcam frame streaming
- `src/benchmark.py` — CLI & in-memory engine benchmarking utility
- `tests/test_pipeline.py` — Automated regression checks for segmentation & calibration
- `data/raw/` — Generated sample images
- `requirements.txt` — Python dependencies

## 🚀 Quick Start

1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt` *(optional GPU: install CUDA-matched PyTorch from pytorch.org)*
4. `python -m src.generate_samples`
5. `python -m tests.test_pipeline`
6. `python -m src.benchmark`
7. `streamlit run app.py`

## 🧪 Verification

`python -m tests.test_pipeline` verifies:
- Clean contours: `12/12`
- Noisy watershed: `10/10`
- Overlapping contours: `4` merged blobs
- Overlapping watershed: `10/10` split particles
- Calibration D50: `60.99 px → 30.49 µm`