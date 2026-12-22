from __future__ import annotations

import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed
from src.yolo_segmenter import segment_yolo


VAL_IMG_DIR = Path("data/yolo_dataset/images/val")
VAL_LBL_DIR = Path("data/yolo_dataset/labels/val")


def _load_gt_masks(label_path: Path, h: int, w: int) -> tuple[list[np.ndarray], list[float]]:
    """Parse YOLO-seg polygon label file into binary instance masks and eq. diameters (px)."""
    masks: list[np.ndarray] = []
    diameters: list[float] = []
    if not label_path.exists():
        return masks, diameters

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
        coords[:, 0] *= w
        coords[:, 1] *= h
        pts = np.round(coords).astype(np.int32)

        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [pts], 1)
        area = float(m.sum())
        if area > 0:
            masks.append(m)
            diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    return masks, diameters


def _extract_pred_masks_and_diameters(
    engine_name: str,
    img_bgr: np.ndarray,
) -> tuple[list[np.ndarray], list[float], float]:
    """Run an engine and return (binary_masks, eq_diameters_px, latency_ms)."""
    h, w = img_bgr.shape[:2]
    t0 = time.perf_counter()

    masks: list[np.ndarray] = []
    diameters: list[float] = []

    if engine_name == "YOLOv8n-seg (GPU)":
        from src.yolo_segmenter import _load_model
        model, device = _load_model()
        res = model.predict(source=img_bgr, conf=0.25, device=device, verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            for mt in res.masks.data:
                m_np = mt.cpu().numpy()
                m_res = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                b = (m_res > 0.5).astype(np.uint8)
                area = float(b.sum())
                if area >= 100.0:
                    masks.append(b)
                    diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    elif engine_name == "Watershed (CPU)":
        from scipy import ndimage as ndi
        from skimage.feature import peak_local_max
        from skimage.segmentation import watershed
        from src.preprocessor import preprocess_image

        fg = preprocess_image(img_bgr, blur_kernel=5, method="otsu", dark_objects=True)
        dist = ndi.distance_transform_edt(fg)
        dist_s = ndi.gaussian_filter(dist, sigma=1.0)
        coords = peak_local_max(dist_s, min_distance=13, labels=fg)
        loc = np.zeros(dist.shape, dtype=bool)
        if len(coords) > 0:
            loc[tuple(coords.T)] = True
        markers, _ = ndi.label(loc)
        labels = watershed(-dist_s, markers, mask=fg)
        for lid in np.unique(labels):
            if lid == 0:
                continue
            b = (labels == lid).astype(np.uint8)
            area = float(b.sum())
            if area >= 100.0:
                masks.append(b)
                diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    else:
        from src.preprocessor import preprocess_image
        fg = preprocess_image(img_bgr, blur_kernel=5, method="otsu", dark_objects=True)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 100.0:
                continue
            b = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(b, [cnt], -1, 1, -1)
            area = float(b.sum())
            masks.append(b)
            diameters.append(float(np.sqrt(4.0 * area / np.pi)))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return masks, diameters, latency_ms


def _match_instances(
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
    iou_thresh: float = 0.5,
) -> tuple[int, int, int, list[float]]:
    """Greedy IoU matching between GT and predicted instance masks."""
    if not gt_masks or not pred_masks:
        return 0, len(pred_masks), len(gt_masks), []

    gt_stack = np.stack([m.ravel() for m in gt_masks], axis=0).astype(np.float32)
    pr_stack = np.stack([m.ravel() for m in pred_masks], axis=0).astype(np.float32)
    inter = gt_stack @ pr_stack.T
    gt_areas = gt_stack.sum(axis=1, keepdims=True)
    pr_areas = pr_stack.sum(axis=1, keepdims=True).T
    union = gt_areas + pr_areas - inter
    iou_mat = np.where(union > 0, inter / union, 0.0)

    matched_gt = set()
    matched_pr = set()
    ious: list[float] = []

    pairs = np.argwhere(iou_mat >= iou_thresh)
    if len(pairs) > 0:
        order = np.argsort([iou_mat[r, c] for r, c in pairs])[::-1]
        for idx in order:
            r, c = int(pairs[idx][0]), int(pairs[idx][1])
            if r not in matched_gt and c not in matched_pr:
                matched_gt.add(r)
                matched_pr.add(c)
                ious.append(float(iou_mat[r, c]))

    tp = len(ious)
    fp = len(pred_masks) - tp
    fn = len(gt_masks) - tp
    return tp, fp, fn, ious


def evaluate(max_images: int = 60) -> pd.DataFrame:
    img_paths = sorted(VAL_IMG_DIR.glob("*.png"))[:max_images]
    if not img_paths:
        raise FileNotFoundError(f"No validation images found in {VAL_IMG_DIR}")

    # Warm-up YOLO once
    segment_yolo(cv2.imread(str(img_paths[0])), conf=0.25)

    engines = ["Contours (CPU)", "Watershed (CPU)", "YOLOv8n-seg (GPU)"]
    rows = []

    for eng in engines:
        total_tp = total_fp = total_fn = 0
        all_ious: list[float] = []
        count_errors: list[float] = []
        d50_pct_errors: list[float] = []
        latencies: list[float] = []

        for img_p in img_paths:
            img = cv2.imread(str(img_p))
            h, w = img.shape[:2]
            gt_masks, gt_diams = _load_gt_masks(VAL_LBL_DIR / f"{img_p.stem}.txt", h, w)
            pr_masks, pr_diams, lat_ms = _extract_pred_masks_and_diameters(eng, img)

            tp, fp, fn, ious = _match_instances(gt_masks, pr_masks, iou_thresh=0.5)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            all_ious.extend(ious)
            count_errors.append(abs(len(pr_masks) - len(gt_masks)))
            latencies.append(lat_ms)

            if gt_diams and pr_diams:
                gt_d50 = float(np.median(gt_diams))
                pr_d50 = float(np.median(pr_diams))
                if gt_d50 > 0:
                    d50_pct_errors.append(abs(pr_d50 - gt_d50) / gt_d50 * 100.0)

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        mean_iou = float(np.mean(all_ious)) if all_ious else 0.0
        count_mae = float(np.mean(count_errors))
        d50_err = float(np.mean(d50_pct_errors)) if d50_pct_errors else 100.0
        avg_lat = float(np.mean(latencies))

        rows.append({
            "Engine": eng,
            "Precision": round(precision, 3),
            "Recall": round(recall, 3),
            "F1@0.5": round(f1, 3),
            "Mean IoU": round(mean_iou, 3),
            "Count MAE": round(count_mae, 2),
            "D50 Err (%)": round(d50_err, 2),
            "Avg ms": round(avg_lat, 1),
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = evaluate(max_images=60)
    print("\n=== Ground-Truth Evaluation (60 val images, 795 instances) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

