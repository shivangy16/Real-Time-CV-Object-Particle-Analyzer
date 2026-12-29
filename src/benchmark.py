import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed
from src.yolo_segmenter import resolve_model_path, segment_yolo


def benchmark_image(
    image_bgr: np.ndarray,
    runs: int = 5,
    min_area: float = 100.0,
    min_distance: int = 13,
    conf: float = 0.25,
    um_per_px: float | None = None,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    exclude_border: bool = False,
    yolo_version: str = "v2",
    containment_thresh: float | None = None,
) -> pd.DataFrame:
    """Benchmark Contours, Watershed, and YOLOv8-seg on an in-memory BGR image."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    model_path = resolve_model_path(version=yolo_version)

    # Warm-up YOLOv8-seg so model load / CUDA init time isn't counted
    _, _, _, dev = segment_yolo(
        image_bgr,
        model_name=model_path,
        conf=conf,
        min_area=min_area,
        um_per_px=um_per_px,
        containment_thresh=containment_thresh,
    )
    dev_short = "GPU" if ("CUDA" in dev or "GPU" in dev) else "CPU"

    engines = [
        (
            "Contours (CPU)",
            lambda x: segment_contours(
                x,
                min_area=min_area,
                blur_kernel=blur_kernel,
                method=method,
                dark_objects=dark_objects,
                um_per_px=um_per_px,
            ),
        ),
        (
            "Watershed (CPU)",
            lambda x: segment_watershed(
                x,
                min_area=min_area,
                min_distance=min_distance,
                blur_kernel=blur_kernel,
                method=method,
                dark_objects=dark_objects,
                um_per_px=um_per_px,
            ),
        ),
        (
            f"YOLOv8n-seg {yolo_version} ({dev_short})",
            lambda x: segment_yolo(
                x,
                model_name=model_path,
                conf=conf,
                min_area=min_area,
                um_per_px=um_per_px,
                containment_thresh=containment_thresh,
            )[:3],
        ),
    ]

    use_microns = um_per_px is not None and um_per_px > 0
    rows = []
    for name, fn in engines:
        times_ms = []
        particles = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _, particles, _ = fn(image_bgr)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = sum(times_ms) / len(times_ms)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        summary = compute_psd_summary(
            particles,
            use_microns=use_microns,
            exclude_border=exclude_border,
        )
        unit = summary["unit"]
        rows.append({
            "Engine": name,
            "Avg Latency (ms)": round(avg_ms, 2),
            "FPS": round(fps, 1),
            "Count": summary["count"],
            "Border Excluded": summary["border_excluded"],
            f"D50 ({unit})": summary["d50"],
            f"D[3,2] ({unit})": summary["d32"],
            f"D[4,3] ({unit})": summary["d43"],
            "Span": summary["span"],
        })

    return pd.DataFrame(rows)


def run_benchmark(image_path: str, runs: int = 10, **kwargs) -> pd.DataFrame:
    """Benchmark Contours, Watershed, and YOLOv8-seg on an image file path."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return benchmark_image(img, runs=runs, **kwargs)


def main() -> None:
    sample = Path("data/raw/overlapping_particles.png")
    if not sample.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    df = run_benchmark(str(sample), runs=10)
    print(f"\nBenchmark results on {sample.name} (10 runs averaged):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
