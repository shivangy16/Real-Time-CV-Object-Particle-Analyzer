import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.metrics import compute_psd_summary, extract_particle_metrics

WEIGHTS = Path("models/particle_yolov8n_seg.pt")
SAMPLES = [
    ("overlapping (light)", Path("data/raw/overlapping_particles.png")),
    ("real_mitosis (dense)", Path("data/real/real_mitosis.png")),
    ("real_gravel (stress)", Path("data/real/real_gravel.png")),
]


def _sync(device: str) -> None:
    if device == "0" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_baseline(result, img: np.ndarray, min_area: float = 100.0):
    h, w = img.shape[:2]
    combined = np.zeros((h, w), dtype=np.uint8)
    particles = []
    if result.masks is None or len(result.masks.data) == 0:
        return particles, combined
    boxes = result.boxes
    idx = 1
    for i, mt in enumerate(result.masks.data):
        m = mt.cpu().numpy()
        _ = int(boxes.cls[i].item()) if boxes is not None else -1
        _ = float(boxes.conf[i].item()) if boxes is not None else 0.0
        mr = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        b = (mr > 0.5).astype(np.uint8) * 255
        combined = cv2.bitwise_or(combined, b)
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area:
            continue
        particles.append(extract_particle_metrics(cnt, idx))
        idx += 1
    return particles, combined


def run_roi_u8(result, img: np.ndarray, min_area: float = 100.0):
    h, w = img.shape[:2]
    particles = []
    if result.masks is None or len(result.masks.data) == 0:
        return particles, np.zeros((h, w), dtype=np.uint8)

    masks_bool = result.masks.data > 0.5
    mh, mw = masks_bool.shape[1:]
    combined = masks_bool.any(dim=0).to(torch.uint8).cpu().numpy() * 255
    if (mh, mw) != (h, w):
        combined = cv2.resize(combined, (w, h), interpolation=cv2.INTER_NEAREST)

    # Single batched transfers (zero per-particle CUDA sync)
    masks_u8 = masks_bool.to(torch.uint8).cpu().numpy()
    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy().astype(np.int32)
    _cls = boxes.cls.cpu().numpy().astype(np.int32)
    _conf = boxes.conf.cpu().numpy()

    sx, sy = mw / w, mh / h
    idx = 1
    for i in range(masks_u8.shape[0]):
        x1 = max(0, min(mw - 1, int(np.floor(xyxy[i, 0] * sx)) - 1))
        y1 = max(0, min(mh - 1, int(np.floor(xyxy[i, 1] * sy)) - 1))
        x2 = max(x1 + 1, min(mw, int(np.ceil(xyxy[i, 2] * sx)) + 1))
        y2 = max(y1 + 1, min(mh, int(np.ceil(xyxy[i, 3] * sy)) + 1))
        roi = masks_u8[i, y1:y2, x1:x2]
        cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1))
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if (mh, mw) != (h, w):
            cnt = cnt.astype(np.float32)
            cnt[:, :, 0] *= (w / mw)
            cnt[:, :, 1] *= (h / mh)
            cnt = cnt.astype(np.int32)
        if cv2.contourArea(cnt) < min_area:
            continue
        particles.append(extract_particle_metrics(cnt, idx))
        idx += 1
    return particles, combined


def run_masks_xy(result, img: np.ndarray, min_area: float = 100.0):
    h, w = img.shape[:2]
    particles = []
    if result.masks is None or len(result.masks.data) == 0:
        return particles, np.zeros((h, w), dtype=np.uint8)

    combined = (result.masks.data > 0.5).any(dim=0).to(torch.uint8).cpu().numpy() * 255
    if combined.shape != (h, w):
        combined = cv2.resize(combined, (w, h), interpolation=cv2.INTER_NEAREST)

    boxes = result.boxes
    _cls = boxes.cls.cpu().numpy().astype(np.int32)
    _conf = boxes.conf.cpu().numpy()
    polys = result.masks.xy

    idx = 1
    for poly in polys:
        if len(poly) < 3:
            continue
        cnt = poly.astype(np.int32).reshape(-1, 1, 2)
        if cv2.contourArea(cnt) < min_area:
            continue
        particles.append(extract_particle_metrics(cnt, idx))
        idx += 1
    return particles, combined


def bench_mode(model, img, device, fn, warmup=3, runs=15):
    for _ in range(warmup):
        res = model.predict(source=img, conf=0.25, device=device, verbose=False)[0]
        fn(res, img)
    _sync(device)

    pred_ms, post_ms = 0.0, 0.0
    last_particles = []
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        res = model.predict(source=img, conf=0.25, device=device, verbose=False)[0]
        _sync(device)
        t1 = time.perf_counter()
        last_particles, _ = fn(res, img)
        _sync(device)
        t2 = time.perf_counter()
        pred_ms += (t1 - t0) * 1000.0
        post_ms += (t2 - t1) * 1000.0

    pred_ms /= runs
    post_ms /= runs
    total = pred_ms + post_ms
    d50 = compute_psd_summary(last_particles)["d50"]
    return pred_ms, post_ms, total, 1000.0 / total, len(last_particles), d50


def main():
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(WEIGHTS), task="segment")
    modes = [("baseline", run_baseline), ("roi_u8", run_roi_u8), ("masks_xy", run_masks_xy)]

    print("\n=== Post-Processing A/B Benchmark (CUDA, end-to-end excl. draw) ===")
    for label, path in SAMPLES:
        if not path.exists():
            continue
        img = cv2.imread(str(path))
        print(f"\n[{label}] shape={img.shape[:2]}")
        r0 = model.predict(source=img, conf=0.25, device=device, retina_masks=False, verbose=False)[0]
        ms = tuple(r0.masks.data.shape) if r0.masks is not None else None
        print(f"  retina_masks=False -> masks.data={ms}")
        print(f"  {'Path':<10} {'Pred ms':>8} {'Post ms':>8} {'Total ms':>9} {'FPS':>7} {'Speedup':>8} {'Count':>6} {'D50 px':>7}")
        base_total = None
        for name, fn in modes:
            p_ms, post_ms, tot, fps, cnt, d50 = bench_mode(model, img, device, fn)
            if base_total is None:
                base_total = tot
            print(
                f"  {name:<10} {p_ms:>8.2f} {post_ms:>8.2f} {tot:>9.2f} "
                f"{fps:>7.1f} {base_total / tot:>7.2f}x {cnt:>6d} {d50:>7.2f}"
            )


if __name__ == "__main__":
    main()
