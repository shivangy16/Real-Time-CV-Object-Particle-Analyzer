import shutil
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

WEIGHTS_PT = Path("models/particle_yolov8n_seg.pt")
SAMPLE_IMG = Path("data/raw/overlapping_particles.png")
MODELS_DIR = Path("models")
RUNS = 30
WARMUP = 5


def export_models() -> tuple[Path, Path]:
    if not WEIGHTS_PT.exists():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS_PT}")

    model = YOLO(str(WEIGHTS_PT))

    # 1. ONNX FP32
    fp32_out = MODELS_DIR / "particle_yolov8n_seg_fp32.onnx"
    if not fp32_out.exists():
        print("Exporting ONNX FP32...")
        exported = Path(model.export(format="onnx", imgsz=640, simplify=True))
        shutil.move(str(exported), str(fp32_out))

    # 2. ONNX FP16 (exported on GPU so weights & inputs run in FP16)
    fp16_out = MODELS_DIR / "particle_yolov8n_seg_fp16.onnx"
    if not fp16_out.exists():
        print("Exporting ONNX FP16 (CUDA)...")
        exported = Path(model.export(format="onnx", imgsz=640, half=True, device=0, simplify=True))
        shutil.move(str(exported), str(fp16_out))

    return fp32_out, fp16_out


def benchmark_model(name: str, model_path: Path, img: np.ndarray, device: str | int = 0) -> dict:
    model = YOLO(str(model_path), task="segment")

    # Warm-up
    for _ in range(WARMUP):
        _ = model.predict(img, conf=0.25, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Timed runs
    times_ms = []
    last_count = 0
    for _ in range(RUNS):
        t0 = time.perf_counter()
        results = model.predict(img, conf=0.25, device=device, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        last_count = len(results[0].boxes) if results[0].boxes is not None else 0

    avg_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    size_mb = model_path.stat().st_size / (1024 * 1024)

    return {
        "Runtime": name,
        "Size (MB)": round(size_mb, 2),
        "Avg ms": round(avg_ms, 2),
        "P95 ms": round(p95_ms, 2),
        "FPS": round(fps, 1),
        "Count": last_count,
    }


def main() -> None:
    if not SAMPLE_IMG.exists():
        raise FileNotFoundError(f"Missing sample image: {SAMPLE_IMG}")
    img = cv2.imread(str(SAMPLE_IMG))

    fp32_onnx, fp16_onnx = export_models()

    rows = [
        benchmark_model("PyTorch FP32 (CUDA)", WEIGHTS_PT, img, device=0),
        benchmark_model("ONNX FP32 (ORT-GPU)", fp32_onnx, img, device=0),
        benchmark_model("ONNX FP16 (ORT-GPU)", fp16_onnx, img, device=0),
    ]

    base_ms = rows[0]["Avg ms"]
    print(f"\n=== Runtime Optimization Benchmark ({RUNS} runs on {SAMPLE_IMG.name}) ===")
    print(f"{'Runtime':<22} {'Size(MB)':>9} {'Avg ms':>8} {'P95 ms':>8} {'FPS':>7} {'Speedup':>9} {'Count':>7}")
    print("-" * 76)
    for r in rows:
        speedup = base_ms / r["Avg ms"] if r["Avg ms"] > 0 else 0.0
        print(
            f"{r['Runtime']:<22} {r['Size (MB)']:>9.2f} {r['Avg ms']:>8.2f} "
            f"{r['P95 ms']:>8.2f} {r['FPS']:>7.1f} {speedup:>8.2f}x {r['Count']:>7d}"
        )


if __name__ == "__main__":
    main()
