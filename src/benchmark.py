import time
from pathlib import Path
import cv2
import pandas as pd

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed
from src.yolo_segmenter import segment_yolo


def run_benchmark(image_path: str, runs: int = 10) -> pd.DataFrame:
    """Benchmark Contours, Watershed, and YOLOv8-seg on the same image."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Warm-up YOLOv8-seg so model load time isn't counted
    segment_yolo(img, conf=0.25)

    engines = [
        ("Contours (CPU)", lambda x: segment_contours(x, min_area=100.0)),
        ("Watershed (CPU)", lambda x: segment_watershed(x, min_area=100.0, min_distance=13)),
        ("YOLOv8n-seg (GPU)", lambda x: segment_yolo(x, conf=0.25, min_area=100.0)[:3]),
    ]

    rows = []
    for name, fn in engines:
        times_ms = []
        particles = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _, particles, _ = fn(img)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = sum(times_ms) / len(times_ms)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        summary = compute_psd_summary(particles)
        rows.append({
            "Engine": name,
            "Avg Latency (ms)": round(avg_ms, 2),
            "FPS": round(fps, 1),
            "Count": summary["count"],
            "D50 (px)": summary["d50"],
            "Span": summary["span"],
        })

    return pd.DataFrame(rows)


def main() -> None:
    sample = Path("data/raw/overlapping_particles.png")
    if not sample.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    df = run_benchmark(str(sample), runs=10)
    print(f"\nBenchmark results on {sample.name} (10 runs averaged):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
