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


def resolve_default_model() -> str:
    return str(CUSTOM_MODEL_PATH) if CUSTOM_MODEL_PATH.exists() else "yolov8n-seg.pt"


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
) -> tuple[np.ndarray, list[dict], np.ndarray, str]:
    """Run YOLOv8-seg instance segmentation and extract PSD metrics."""
    model, device = _load_model(model_name=model_name)
    results = model.predict(source=image_bgr, conf=conf, device=device, verbose=False)
    result = results[0]

    annotated = image_bgr.copy()
    combined_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    particles: list[dict] = []

    if result.masks is None or len(result.masks.data) == 0:
        return annotated, particles, combined_mask, ("GPU (CUDA)" if device == "0" else "CPU")

    h, w = image_bgr.shape[:2]
    rng = np.random.default_rng(42)
    names = result.names
    boxes = result.boxes
    idx = 1

    for i, mask_tensor in enumerate(result.masks.data):
        mask_np = mask_tensor.cpu().numpy()
        mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = (mask_resized > 0.5).astype(np.uint8) * 255
        combined_mask = cv2.bitwise_or(combined_mask, binary)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area:
            continue

        metrics = extract_particle_metrics(cnt, idx, um_per_px=um_per_px)
        cls_id = int(boxes.cls[i].item()) if boxes is not None else -1
        score = float(boxes.conf[i].item()) if boxes is not None else 0.0
        label = names.get(cls_id, "obj")
        metrics["class"] = label
        metrics["confidence"] = round(score, 3)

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
        particles.append(metrics)
        idx += 1

    device_label = "GPU (CUDA)" if device == "0" else "CPU"
    return annotated, particles, combined_mask, device_label


def main() -> None:
    import time

    test_img = Path("data/raw/clean_particles.png")
    if not test_img.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    img = cv2.imread(str(test_img))
    # Warm-up run (downloads yolov8n-seg.pt once if needed)
    _, _, _, dev = segment_yolo(img, conf=0.25)

    t0 = time.perf_counter()
    _, particles, _, _ = segment_yolo(img, conf=0.25)
    dt_ms = (time.perf_counter() - t0) * 1000

    summary = compute_psd_summary(particles)
    print(f"YOLOv8-seg ready on {dev} | Inference: {dt_ms:.1f} ms | Detected: {summary['count']}")


if __name__ == "__main__":
    main()

