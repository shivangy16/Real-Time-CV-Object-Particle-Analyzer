import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.metrics import extract_particle_metrics

WEIGHTS = Path("models/particle_yolov8n_seg.pt")
SAMPLES = [
    ("overlapping (light)", Path("data/raw/overlapping_particles.png")),
    ("real_mitosis (dense)", Path("data/real/real_mitosis.png")),
    ("real_gravel (stress)", Path("data/real/real_gravel.png")),
]


def _sync(device: str) -> None:
    if device == "0" and torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_image(model: YOLO, img: np.ndarray, device: str, warmup: int = 3, runs: int = 10) -> dict:
    h, w = img.shape[:2]

    for _ in range(warmup):
        res = model.predict(source=img, conf=0.25, device=device, verbose=False)[0]
        if res.masks is not None:
            _ = res.masks.data.cpu().numpy()
    _sync(device)

    totals = {"predict": 0.0, "gpu_sync": 0.0, "resize_cnt": 0.0, "metrics": 0.0, "draw": 0.0}
    det_count = 0
    mask_shape = None

    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        result = model.predict(source=img, conf=0.25, device=device, verbose=False)[0]
        _sync(device)
        t1 = time.perf_counter()
        totals["predict"] += (t1 - t0) * 1000.0

        annotated = img.copy()
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        rng = np.random.default_rng(42)

        if result.masks is None or len(result.masks.data) == 0:
            continue

        mask_shape = tuple(result.masks.data.shape)
        det_count = len(result.masks.data)
        names = result.names
        boxes = result.boxes
        idx = 1

        for i, mask_tensor in enumerate(result.masks.data):
            ts0 = time.perf_counter()
            mask_np = mask_tensor.cpu().numpy()
            cls_id = int(boxes.cls[i].item()) if boxes is not None else -1
            score = float(boxes.conf[i].item()) if boxes is not None else 0.0
            ts1 = time.perf_counter()
            totals["gpu_sync"] += (ts1 - ts0) * 1000.0

            tr0 = time.perf_counter()
            mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = (mask_resized > 0.5).astype(np.uint8) * 255
            combined_mask = cv2.bitwise_or(combined_mask, binary)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                tr1 = time.perf_counter()
                totals["resize_cnt"] += (tr1 - tr0) * 1000.0
                continue
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) < 100.0:
                tr1 = time.perf_counter()
                totals["resize_cnt"] += (tr1 - tr0) * 1000.0
                continue
            tr1 = time.perf_counter()
            totals["resize_cnt"] += (tr1 - tr0) * 1000.0

            tm0 = time.perf_counter()
            _ = extract_particle_metrics(cnt, idx)
            tm1 = time.perf_counter()
            totals["metrics"] += (tm1 - tm0) * 1000.0

            td0 = time.perf_counter()
            label = names.get(cls_id, "obj")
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
            td1 = time.perf_counter()
            totals["draw"] += (td1 - td0) * 1000.0
            idx += 1

    avg = {k: v / runs for k, v in totals.items()}
    total_ms = sum(avg.values())
    return {
        "avg": avg,
        "total_ms": total_ms,
        "fps": 1000.0 / total_ms if total_ms > 0 else 0.0,
        "det_count": det_count,
        "img_shape": (h, w),
        "mask_shape": mask_shape,
    }


def main() -> None:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Missing weights: {WEIGHTS}")
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(WEIGHTS), task="segment")

    print("\n=== Baseline Stage-by-Stage Pipeline Profile ===")
    print(f"Device: {'CUDA' if device == '0' else 'CPU'}\n")
    hdr = (
        f"{'Sample':<22} {'Dets':>4} {'Predict':>8} {'Transfer':>9} "
        f"{'Mask/Cnt':>9} {'Metrics':>8} {'Draw':>7} {'Total':>8} {'FPS':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    for label, path in SAMPLES:
        if not path.exists():
            print(f"{label:<22} MISSING ({path})")
            continue
        img = cv2.imread(str(path))
        stats = profile_image(model, img, device)
        a = stats["avg"]
        print(
            f"{label:<22} {stats['det_count']:>4d} "
            f"{a['predict']:>7.2f}m {a['gpu_sync']:>8.2f}m {a['resize_cnt']:>8.2f}m "
            f"{a['metrics']:>7.2f}m {a['draw']:>6.2f}m {stats['total_ms']:>7.2f}m {stats['fps']:>7.1f}"
        )
        print(f"   img={stats['img_shape']} | raw masks.data={stats['mask_shape']}")


if __name__ == "__main__":
    main()
