from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from src.evaluate import _load_gt_masks, _match_instances

V1_WEIGHTS = Path("models/particle_yolov8n_seg.pt")
V2_WEIGHTS = Path("models/particle_yolov8n_seg_v2.pt")
V1_VAL_IMG = Path("data/yolo_dataset/images/val")
V1_VAL_LBL = Path("data/yolo_dataset/labels/val")
V2_VAL_IMG = Path("data/yolo_dataset_v2/images/val")
V2_VAL_LBL = Path("data/yolo_dataset_v2/labels/val")
REAL_DIR = Path("data/real")
OUT_DIR = Path("data/outputs")


def _predict_masks(
    model: YOLO,
    img_bgr: np.ndarray,
    device: str,
    conf: float = 0.25,
    min_area: float = 100.0,
) -> tuple[list[np.ndarray], list[float], object]:
    h, w = img_bgr.shape[:2]
    res = model.predict(source=img_bgr, conf=conf, device=device, verbose=False)[0]
    masks: list[np.ndarray] = []
    diameters: list[float] = []
    if res.masks is not None and len(res.masks.xy) > 0:
        for poly in res.masks.xy:
            if len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32)
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [pts], 1)
            area = float(m.sum())
            if area >= min_area:
                masks.append(m)
                diameters.append(float(np.sqrt(4.0 * area / np.pi)))
    return masks, diameters, res


def eval_positive_split(
    model: YOLO,
    label: str,
    img_paths: list[Path],
    lbl_dir: Path,
    device: str,
    conf: float = 0.25,
    min_area: float = 100.0,
) -> dict:
    total_tp = total_fp = total_fn = 0
    all_ious: list[float] = []
    count_errors: list[float] = []
    d50_pct_errors: list[float] = []
    total_gt = 0

    for img_p in img_paths:
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        gt_masks, gt_diams = _load_gt_masks(lbl_dir / f"{img_p.stem}.txt", h, w)
        pr_masks, pr_diams, _ = _predict_masks(model, img, device, conf=conf, min_area=min_area)

        total_gt += len(gt_masks)
        tp, fp, fn, ious = _match_instances(gt_masks, pr_masks, iou_thresh=0.5)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_ious.extend(ious)
        count_errors.append(abs(len(pr_masks) - len(gt_masks)))

        if gt_diams and pr_diams:
            gt_d50 = float(np.median(gt_diams))
            pr_d50 = float(np.median(pr_diams))
            if gt_d50 > 0:
                d50_pct_errors.append(abs(pr_d50 - gt_d50) / gt_d50 * 100.0)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "Model": label,
        "GT Inst": total_gt,
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1@0.5": round(f1, 3),
        "Mean IoU": round(float(np.mean(all_ious)) if all_ious else 0.0, 3),
        "Count MAE": round(float(np.mean(count_errors)), 2),
        "D50 Err %": round(float(np.mean(d50_pct_errors)) if d50_pct_errors else 100.0, 2),
    }


def eval_hard_negatives(
    model: YOLO,
    label: str,
    img_paths: list[Path],
    device: str,
) -> dict:
    fp_imgs_25 = fp_total_25 = 0
    fp_imgs_50 = fp_total_50 = 0
    for img_p in img_paths:
        img = cv2.imread(str(img_p))
        r25 = model.predict(source=img, conf=0.25, device=device, verbose=False)[0]
        r50 = model.predict(source=img, conf=0.50, device=device, verbose=False)[0]
        n25 = len(r25.boxes) if r25.boxes is not None else 0
        n50 = len(r50.boxes) if r50.boxes is not None else 0
        if n25 > 0:
            fp_imgs_25 += 1
            fp_total_25 += n25
        if n50 > 0:
            fp_imgs_50 += 1
            fp_total_50 += n50

    n_imgs = len(img_paths)
    return {
        "Model": label,
        "Images": n_imgs,
        "FP Imgs @0.25": f"{fp_imgs_25}/{n_imgs}",
        "Total FP @0.25": fp_total_25,
        "FP/Img @0.25": round(fp_total_25 / n_imgs, 2) if n_imgs else 0.0,
        "FP Imgs @0.50": f"{fp_imgs_50}/{n_imgs}",
        "Total FP @0.50": fp_total_50,
    }


def _draw_overlay(img_bgr: np.ndarray, res, title: str) -> np.ndarray:
    canvas = img_bgr.copy()
    if res.masks is not None and len(res.masks.xy) > 0:
        overlay = canvas.copy()
        rng = np.random.default_rng(42)
        polys = []
        for poly in res.masks.xy:
            if len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
            color = tuple(int(c) for c in rng.integers(50, 240, size=3))
            cv2.fillPoly(overlay, [pts], color)
            polys.append((pts, color))
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)
        for pts, color in polys:
            cv2.polylines(canvas, [pts], True, color, 1, cv2.LINE_AA)

    header = np.full((34, canvas.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(header, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 245), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def _real_stats(model: YOLO, img_bgr: np.ndarray, device: str) -> tuple[int, int, float, object]:
    r25 = model.predict(source=img_bgr, conf=0.25, device=device, verbose=False)[0]
    r50 = model.predict(source=img_bgr, conf=0.50, device=device, verbose=False)[0]
    n25 = len(r25.boxes) if r25.boxes is not None else 0
    n50 = len(r50.boxes) if r50.boxes is not None else 0
    mean_conf = float(r25.boxes.conf.mean().cpu().numpy()) if (n25 > 0 and r25.boxes.conf is not None) else 0.0
    return n25, n50, mean_conf, r25


def main() -> None:
    if not V1_WEIGHTS.exists() or not V2_WEIGHTS.exists():
        raise FileNotFoundError(f"Expected both weights: {V1_WEIGHTS} and {V2_WEIGHTS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "0" if torch.cuda.is_available() else "cpu"
    models = [
        ("v1 (synth-only)", YOLO(str(V1_WEIGHTS), task="segment")),
        ("v2 (domain+neg)", YOLO(str(V2_WEIGHTS), task="segment")),
    ]

    v1_pos_paths = sorted(V1_VAL_IMG.glob("*.png"))
    v2_pos_paths = [
        p for p in sorted(V2_VAL_IMG.glob("*.png"))
        if (V2_VAL_LBL / f"{p.stem}.txt").exists()
        and (V2_VAL_LBL / f"{p.stem}.txt").read_text(encoding="utf-8").strip() != ""
    ]
    v2_neg_paths = [
        p for p in sorted(V2_VAL_IMG.glob("*.png"))
        if not (V2_VAL_LBL / f"{p.stem}.txt").exists()
        or (V2_VAL_LBL / f"{p.stem}.txt").read_text(encoding="utf-8").strip() == ""
    ]

    # Warm-up both models
    sample_img = cv2.imread(str(v1_pos_paths[0]))
    for _, m in models:
        m.predict(source=sample_img, conf=0.25, device=device, verbose=False)

    print(f"\nDevice: {'CUDA' if device == '0' else 'CPU'}")

    print("\n=== 1. Original v1 Val Set (Regression Check, conf=0.25, area>=100) ===")
    rows_v1 = [eval_positive_split(m, lbl, v1_pos_paths, V1_VAL_LBL, device) for lbl, m in models]
    print(pd.DataFrame(rows_v1).to_string(index=False))

    print("\n=== 2. Hard v2 Val Positives (Domain Shift, conf=0.25, area>=100) ===")
    rows_v2p = [eval_positive_split(m, lbl, v2_pos_paths, V2_VAL_LBL, device) for lbl, m in models]
    print(pd.DataFrame(rows_v2p).to_string(index=False))

    print("\n=== 3. Hard v2 Negatives (Empty Labels, Raw Boxes = False Positives) ===")
    rows_v2n = [eval_hard_negatives(m, lbl, v2_neg_paths, device) for lbl, m in models]
    print(pd.DataFrame(rows_v2n).to_string(index=False))

    print("\n=== 4. Held-Out Real Images (Raw Boxes, Zero Training Leakage) ===")
    real_rows = []
    for name in ("real_coins", "real_mitosis", "real_gravel"):
        path = REAL_DIR / f"{name}.png"
        if not path.exists():
            print(f"Missing {path}, skipping.")
            continue
        img = cv2.imread(str(path))
        n25_1, n50_1, c1, r1 = _real_stats(models[0][1], img, device)
        n25_2, n50_2, c2, r2 = _real_stats(models[1][1], img, device)
        real_rows.append({
            "Image": name,
            "v1 @0.25": n25_1,
            "v2 @0.25": n25_2,
            "v1 @0.50": n50_1,
            "v2 @0.50": n50_2,
            "v1 Conf": round(c1, 3),
            "v2 Conf": round(c2, 3),
        })

        left = _draw_overlay(img, r1, f"v1 synth-only | n={n25_1} | conf={c1:.3f}")
        right = _draw_overlay(img, r2, f"v2 domain+neg | n={n25_2} | conf={c2:.3f}")
        sep = np.full((left.shape[0], 4, 3), 200, dtype=np.uint8)
        cv2.imwrite(str(OUT_DIR / f"ablation_v1_vs_v2_{name}.png"), np.hstack([left, sep, right]))

    print(pd.DataFrame(real_rows).to_string(index=False))
    print(f"\nSaved side-by-side visuals -> {OUT_DIR}/ablation_v1_vs_v2_*.png")


if __name__ == "__main__":
    main()
