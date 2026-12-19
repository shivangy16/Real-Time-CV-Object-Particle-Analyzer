import time
from typing import Iterator
import cv2
import numpy as np

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed
from src.yolo_segmenter import segment_yolo


def process_frame(
    frame_bgr: np.ndarray,
    seg_mode: str = "Contours (Separated)",
    min_area: float = 100.0,
    min_distance: int = 13,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
    conf: float = 0.25,
) -> tuple[np.ndarray, dict, list[dict]]:
    """Run segmentation on a single frame and return annotated image, summary, and particles."""
    if seg_mode.startswith("YOLOv8-seg"):
        annotated, particles, _, _ = segment_yolo(
            frame_bgr,
            conf=conf,
            min_area=min_area,
            um_per_px=um_per_px,
        )
    elif seg_mode.startswith("Watershed"):
        annotated, particles, _ = segment_watershed(
            frame_bgr,
            min_area=min_area,
            min_distance=min_distance,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )
    else:
        annotated, particles, _ = segment_contours(
            frame_bgr,
            min_area=min_area,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )

    use_microns = um_per_px is not None and um_per_px > 0
    summary = compute_psd_summary(particles, use_microns=use_microns)
    return annotated, summary, particles


def stream_video(
    source: int | str,
    seg_mode: str = "Contours (Separated)",
    min_area: float = 100.0,
    min_distance: int = 13,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
    conf: float = 0.25,
    max_frames: int = 300,
) -> Iterator[tuple[int, np.ndarray, dict, float]]:
    """Yield (frame_index, annotated_bgr, psd_summary, fps) from a video file or webcam."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    try:
        frame_idx = 0
        while frame_idx < max_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            annotated, summary, _ = process_frame(
                frame,
                seg_mode=seg_mode,
                min_area=min_area,
                min_distance=min_distance,
                blur_kernel=blur_kernel,
                method=method,
                dark_objects=dark_objects,
                um_per_px=um_per_px,
                conf=conf,
            )

            dt = time.perf_counter() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            unit = summary["unit"]

            # Overlay live HUD on top-left corner
            cv2.rectangle(annotated, (8, 8), (310, 68), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Count: {summary['count']}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 120),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"D50: {summary['d50']} {unit} | Span: {summary['span']}",
                (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            frame_idx += 1
            yield frame_idx, annotated, summary, fps
    finally:
        cap.release()
