from pathlib import Path
import cv2
import numpy as np

from src.metrics import compute_psd_summary, extract_particle_metrics

_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _get_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


CUSTOM_MODEL_PATH = Path("models/particle_yolov8n_seg.pt")
CUSTOM_MODEL_V2_PATH = Path("models/particle_yolov8n_seg_v2.pt")


def resolve_default_model() -> str:
    return str(CUSTOM_MODEL_PATH) if CUSTOM_MODEL_PATH.exists() else "yolov8n-seg.pt"


def resolve_model_path(version: str = "v2") -> str:
    """Resolve custom weights by version ('v2' or 'v1'), falling back safely."""
    if version == "v2" and CUSTOM_MODEL_V2_PATH.exists():
        return str(CUSTOM_MODEL_V2_PATH)
    if CUSTOM_MODEL_PATH.exists():
        return str(CUSTOM_MODEL_PATH)
    return "yolov8n-seg.pt"


def _load_model(model_name: str | None = None, device: str | None = None):
    from ultralytics import YOLO

    chosen = model_name or resolve_default_model()
    target_device = device or _get_device()
    key = (chosen, target_device)
    if key not in _MODEL_CACHE:
        model = YOLO(chosen)
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key], target_device


def segment_yolo(
    image_bgr: np.ndarray,
    model_name: str | None = None,
    conf: float = 0.25,
    min_area: float = 100.0,
    um_per_px: float | None = None,
    draw: bool = True,
) -> tuple[np.ndarray, list[dict], np.ndarray, str]:
    """Run YOLOv8-seg instance segmentation with batched CPU transfers and polygon extraction."""
    model, device = _load_model(model_name=model_name)
    results = model.predict(source=image_bgr, conf=conf, device=device, verbose=False)
    result = results[0]

    device_label = "GPU (CUDA)" if device == "0" else "CPU"
    annotated = image_bgr.copy() if draw else image_bgr
    combined_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    particles: list[dict] = []

    if result.masks is None or len(result.masks.xy) == 0:
        return annotated, particles, combined_mask, device_label

    # Single batched host transfer for metadata (eliminates per-particle CUDA syncs)
    names = result.names
    boxes = result.boxes
    cls_ids = boxes.cls.cpu().numpy().astype(np.int32) if boxes is not None else np.empty(0, dtype=np.int32)
    confs = boxes.conf.cpu().numpy() if boxes is not None else np.empty(0, dtype=np.float32)

    valid_contours: list[np.ndarray] = []
    rng = np.random.default_rng(42)
    idx = 1

    for i, poly in enumerate(result.masks.xy):
        if len(poly) < 3:
            continue
        cnt = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        if cv2.contourArea(cnt) < min_area:
            continue

        metrics = extract_particle_metrics(cnt, idx, um_per_px=um_per_px, image_shape=image_bgr.shape)
        cls_id = int(cls_ids[i]) if i < len(cls_ids) else -1
        score = float(confs[i]) if i < len(confs) else 0.0
        label = names.get(cls_id, "obj")
        metrics["class"] = label
        metrics["confidence"] = round(score, 3)

        valid_contours.append(cnt)
        particles.append(metrics)

        if draw:
            color = tuple(int(c) for c in rng.integers(40, 230, size=3))
            cv2.drawContours(annotated, [cnt], -1, color, 2)
            x, y, bw, bh = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 1)
            cv2.putText(
                annotated,
                f"#{idx} {label} {score:.2f}",
                (x, max(y - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
        idx += 1

    if valid_contours:
        cv2.fillPoly(combined_mask, valid_contours, 255)

    return annotated, particles, combined_mask, device_label


def main() -> None:
    import time

    test_img = Path("data/raw/clean_particles.png")
    if not test_img.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    img = cv2.imread(str(test_img))
    _, _, _, dev = segment_yolo(img, conf=0.25)

    t0 = time.perf_counter()
    _, particles, _, _ = segment_yolo(img, conf=0.25)
    dt_ms = (time.perf_counter() - t0) * 1000

    summary = compute_psd_summary(particles)
    print(f"YOLOv8-seg ready on {dev} | End-to-end: {dt_ms:.1f} ms | Detected: {summary['count']}")


if __name__ == "__main__":
    main()
