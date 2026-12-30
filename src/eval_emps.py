from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from src.preprocessor import preprocess_image
from src.yolo_segmenter import _load_model, resolve_model_path, suppress_contained_contours

# Dark palette matching src/generate_readme_assets.py
BG = "#0f172a"
PANEL = "#1e293b"
FG = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "#334155"
BLUE = "#38bdf8"
RED = "#f87171"
GREEN = "#34d399"
AMBER = "#fbbf24"
PURPLE = "#a78bfa"


def load_emps_split(emps_dir: Path, split_csv: str, min_area: float) -> list[dict]:
    csv_path = emps_dir / split_csv
    if not csv_path.exists():
        raise FileNotFoundError(f"EMPS split file not found: {csv_path}")

    raw_lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    dataset: list[dict] = []
    for ln in raw_lines:
        stem = ln.split(",")[0].strip()
        if stem.lower().endswith(".png"):
            stem = stem[:-4]
        ip = emps_dir / "images" / f"{stem}.png"
        mp = emps_dir / "segmaps" / f"{stem}.png"
        if not (ip.exists() and mp.exists()):
            continue

        img = cv2.imread(str(ip))
        seg = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fg_mask = seg > 0
        bg_mask = seg == 0
        polarity = "dark"
        if np.any(fg_mask) and np.any(bg_mask):
            polarity = "dark" if float(gray[fg_mask].mean()) < float(gray[bg_mask].mean()) else "bright"

        gts = []
        for uid in np.unique(seg):
            if uid == 0:
                continue
            ys, xs = np.where(seg == uid)
            area = int(len(xs))
            if area < min_area:
                continue
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            crop = (seg[y1:y2, x1:x2] == uid).astype(np.uint8)
            eq_d = float(np.sqrt(4.0 * area / np.pi))
            gts.append(((x1, y1, x2, y2), crop, area, eq_d))

        dataset.append({"stem": stem, "img": img, "seg": seg, "polarity": polarity, "gts": gts})
    return dataset


def raster_info(cnt: np.ndarray, img_w: int, img_h: int):
    x, y, bw, bh = cv2.boundingRect(cnt)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + bw), min(img_h, y + bh)
    if x2 <= x1 or y2 <= y1:
        return None
    m = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(m, [cnt - np.array([[[x1, y1]]], dtype=np.int32)], 1)
    px = int(np.count_nonzero(m))
    if px == 0:
        return None
    return (x1, y1, x2, y2), m, px, float(np.sqrt(4.0 * px / np.pi))


def iou_crops(pbox, pm, p_px: int, gbox, gm, g_px: int) -> float:
    px1, py1, px2, py2 = pbox
    gx1, gy1, gx2, gy2 = gbox
    ix1, iy1 = max(px1, gx1), max(py1, gy1)
    ix2, iy2 = min(px2, gx2), min(py2, gy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    ps = pm[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    gs = gm[iy1 - gy1:iy2 - gy1, ix1 - gx1:ix2 - gx1]
    inter = int(np.count_nonzero(ps & gs))
    if inter == 0:
        return 0.0
    return inter / (p_px + g_px - inter)


def predict_contours(img: np.ndarray, min_area: float, dark: bool) -> tuple[list[np.ndarray], float]:
    t0 = time.perf_counter()
    mask = preprocess_image(img, blur_kernel=5, method="otsu", dark_objects=dark)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in contours if cv2.contourArea(c) >= min_area]
    return cnts, (time.perf_counter() - t0) * 1000.0


def predict_watershed(
    img: np.ndarray,
    min_area: float,
    dark: bool,
    min_distance: int = 13,
) -> tuple[list[np.ndarray], float]:
    t0 = time.perf_counter()
    mask = preprocess_image(img, blur_kernel=5, method="otsu", dark_objects=dark)
    distance = ndi.distance_transform_edt(mask)
    distance_smooth = ndi.gaussian_filter(distance, sigma=1.0)
    coords = peak_local_max(distance_smooth, min_distance=min_distance, labels=mask)
    local_max_mask = np.zeros(distance.shape, dtype=bool)
    if len(coords) > 0:
        local_max_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(local_max_mask)
    labels = watershed(-distance_smooth, markers, mask=mask)
    cnts = []
    for label_id in np.unique(labels):
        if label_id == 0:
            continue
        single_mask = np.uint8(labels == label_id) * 255
        contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) >= min_area:
            cnts.append(cnt)
    return cnts, (time.perf_counter() - t0) * 1000.0


def score_dataset(dataset: list[dict], preds_by_stem: dict[str, list[np.ndarray]], times_ms: list[float]) -> list[dict]:
    records = []
    for item, ms in zip(dataset, times_ms):
        img = item["img"]
        gts = item["gts"]
        h, w = img.shape[:2]
        cnts = preds_by_stem[item["stem"]]

        praster = []
        for c in cnts:
            ri = raster_info(c, w, h)
            if ri is not None:
                praster.append(ri)

        pairs = []
        for pi, (pbox, pm, ppx, _) in enumerate(praster):
            for gi, (gbox, gm, gpx, _) in enumerate(gts):
                iou = iou_crops(pbox, pm, ppx, gbox, gm, gpx)
                if iou >= 0.5:
                    pairs.append((iou, pi, gi))
        pairs.sort(reverse=True)
        mp, mg = set(), set()
        ious = []
        for iou, pi, gi in pairs:
            if pi not in mp and gi not in mg:
                mp.add(pi)
                mg.add(gi)
                ious.append(iou)

        gt_d = [g[3] for g in gts]
        pr_d = [p[3] for p in praster]
        d50_err = None
        zero_det = len(praster) == 0 and len(gts) > 0
        if len(praster) > 0 and len(gts) > 0:
            gmed = float(np.median(gt_d))
            pmed = float(np.median(pr_d))
            d50_err = abs(pmed - gmed) / max(gmed, 1e-6) * 100.0

        records.append({
            "stem": item["stem"],
            "polarity": item["polarity"],
            "tp": len(mp),
            "fp": len(praster) - len(mp),
            "fn": len(gts) - len(mp),
            "ious": ious,
            "cnt_err": abs(len(praster) - len(gts)),
            "d50_err": d50_err,
            "zero_det": zero_det,
            "gt_d": gt_d,
            "pr_d": pr_d,
            "ms": ms,
        })
    return records


def agg(records: list[dict]) -> dict:
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    all_ious = [v for r in records for v in r["ious"]]
    d50_errs = [r["d50_err"] for r in records if r["d50_err"] is not None]
    gt_d = [v for r in records for v in r["gt_d"]]
    pr_d = [v for r in records for v in r["pr_d"]]
    return {
        "n_imgs": len(records),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "miou": round(float(np.mean(all_ious)) if all_ious else 0.0, 4),
        "mae": round(float(np.mean([r["cnt_err"] for r in records])) if records else 0.0, 2),
        "d50_err_pct": round(float(np.mean(d50_errs)) if d50_errs else 0.0, 1),
        "zero_det": sum(1 for r in records if r["zero_det"]),
        "pool_d50_pred": round(float(np.median(pr_d)) if pr_d else 0.0, 1),
        "pool_d50_gt": round(float(np.median(gt_d)) if gt_d else 0.0, 1),
        "avg_ms": round(float(np.mean([r["ms"] for r in records])) if records else 0.0, 1),
    }


def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=FG, labelsize=8.5)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def save_benchmark_chart(out_path: Path, summary_all: dict, summary_dark: dict, summary_bright: dict) -> None:
    engines = [
        ("contours (dark)", "Contours\n(dark)"),
        ("watershed (dark)", "Watershed\n(dark)"),
        ("yolo-v1", "YOLO v1\n(synth)"),
        ("yolo-v2", "YOLO v2\n(dom+neg)"),
        ("yolo-v2 (cont=0.85)", "YOLO v2\n(+cont 0.85)"),
    ]
    labels = [lbl for _, lbl in engines]
    f1s = [summary_all[k]["f1"] for k, _ in engines]
    maes = [summary_all[k]["mae"] for k, _ in engines]
    colors = [MUTED, BLUE, RED, GREEN, AMBER]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.5), facecolor=BG)
    fig.suptitle(
        "Zero-Shot Real Electron Microscopy Benchmark: EMPS test.csv (99 Images, 2,314 GT Particles)",
        color=FG,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    _style_ax(ax1)
    x = np.arange(len(labels))
    bars = ax1.bar(x, f1s, width=0.62, color=colors)
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_ylim(0, 0.78)
    ax1.set_ylabel("Instance F1 @ IoU=0.50")
    ax1.set_title("Overall Mask F1 (Higher Is Better)")
    for b, v in zip(bars, f1s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", color=FG, fontsize=8.5, fontweight="bold")

    _style_ax(ax2)
    bars2 = ax2.bar(x, maes, width=0.62, color=colors)
    ax2.set_xticks(x, labels, fontsize=8)
    ax2.set_ylim(0, max(maes) * 1.18)
    ax2.set_ylabel("Mean Absolute Count Error")
    ax2.set_title("Count MAE (Lower Is Better)")
    for b, v in zip(bars2, maes):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", color=FG, fontsize=8.5, fontweight="bold")

    _style_ax(ax3)
    pol_labels = ["Watershed\n(matched pol.)", "YOLO v1\n(synth)", "YOLO v2\n(dom+neg)", "YOLO v2\n(+cont 0.85)"]
    dark_f1 = [
        summary_dark["watershed (dark)"]["f1"],
        summary_dark["yolo-v1"]["f1"],
        summary_dark["yolo-v2"]["f1"],
        summary_dark["yolo-v2 (cont=0.85)"]["f1"],
    ]
    bright_f1 = [
        summary_bright["watershed (bright)"]["f1"],
        summary_bright["yolo-v1"]["f1"],
        summary_bright["yolo-v2"]["f1"],
        summary_bright["yolo-v2 (cont=0.85)"]["f1"],
    ]
    xp = np.arange(len(pol_labels))
    bd = ax3.bar(xp - 0.18, dark_f1, width=0.34, color=BLUE, label=f"Dark-on-bright (n={summary_dark['yolo-v2']['n_imgs']})")
    bb = ax3.bar(xp + 0.18, bright_f1, width=0.34, color=PURPLE, label=f"Bright-on-dark (n={summary_bright['yolo-v2']['n_imgs']})")
    ax3.set_xticks(xp, pol_labels, fontsize=8)
    ax3.set_ylim(0, 0.84)
    ax3.set_ylabel("Instance F1 @ IoU=0.50")
    ax3.set_title("F1 Split by Contrast Polarity")
    ax3.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5, loc="upper left")
    for grp in (bd, bb):
        for b in grp:
            v = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", color=FG, fontsize=7.5)

    fig.text(
        0.5,
        0.014,
        "Zero EMPS images used in training (CC BY 4.0 dataset: github.com/by256/emps). conf=0.25, area>=100 px2.",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)


def save_visual_grid(
    out_path: Path,
    dataset: list[dict],
    ws_dark: dict[str, list[np.ndarray]],
    ws_bright: dict[str, list[np.ndarray]],
    p_v1: dict[str, list[np.ndarray]],
    p_v2: dict[str, list[np.ndarray]],
    min_area: float,
) -> None:
    def pick(pol: str) -> list[dict]:
        cands = [d for d in dataset if d["polarity"] == pol and 6 <= len(d["gts"]) <= 35]
        if len(cands) < 2:
            cands = [d for d in dataset if d["polarity"] == pol]
        return cands[:2]

    chosen = pick("dark") + pick("bright")
    tile = 260
    rows = []
    for item in chosen:
        stem, img, seg, pol, gts = item["stem"], item["img"], item["seg"], item["polarity"], item["gts"]
        gt_vis = img.copy()
        for uid in np.unique(seg):
            if uid == 0:
                continue
            m = (seg == uid).astype(np.uint8)
            if int(m.sum()) < min_area:
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(gt_vis, cs, -1, (0, 255, 0), 2)

        ws_cnts = ws_dark[stem] if pol == "dark" else ws_bright[stem]
        ws_vis = img.copy()
        cv2.drawContours(ws_vis, ws_cnts, -1, (255, 190, 60), 2)

        v1_vis = img.copy()
        cv2.drawContours(v1_vis, p_v1[stem], -1, (60, 110, 255), 2)

        v2_vis = img.copy()
        cv2.drawContours(v2_vis, p_v2[stem], -1, (150, 235, 80), 2)

        panels = []
        for vis, title in [
            (gt_vis, f"GT ({len(gts)}) [{pol}] {stem[:6]}"),
            (ws_vis, f"WS-{pol[0]} ({len(ws_cnts)})"),
            (v1_vis, f"YOLO v1 ({len(p_v1[stem])})"),
            (v2_vis, f"YOLO v2 ({len(p_v2[stem])})"),
        ]:
            p = cv2.resize(vis, (tile, tile))
            cv2.rectangle(p, (0, 0), (tile, 26), (15, 23, 42), -1)
            cv2.putText(p, title, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 244, 248), 1, cv2.LINE_AA)
            panels.append(p)
        rows.append(np.hstack(panels))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot benchmark on real EMPS electron microscopy test set.")
    parser.add_argument("--emps-dir", type=Path, default=Path("../emps_dataset"))
    parser.add_argument("--split", type=str, default="test.csv")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--min-area", type=float, default=100.0)
    parser.add_argument("--no-assets", action="store_true")
    args = parser.parse_args()

    dataset = load_emps_split(args.emps_dir, args.split, args.min_area)
    if not dataset:
        raise RuntimeError(f"No matched EMPS image/segmap pairs found in {args.emps_dir}")

    n_gt = sum(len(d["gts"]) for d in dataset)
    n_dark = sum(1 for d in dataset if d["polarity"] == "dark")
    n_bright = len(dataset) - n_dark
    print(f"EMPS {args.split}: {len(dataset)} images | {n_gt} GT (area>={int(args.min_area)} px2) | dark={n_dark} bright={n_bright}")

    preds_map: dict[str, dict[str, list[np.ndarray]]] = {}
    records_map: dict[str, list[dict]] = {}

    # Classical baselines
    for name, fn, dark in [
        ("contours (dark)", predict_contours, True),
        ("contours (bright)", predict_contours, False),
        ("watershed (dark)", predict_watershed, True),
        ("watershed (bright)", predict_watershed, False),
    ]:
        pb, ts = {}, []
        for item in dataset:
            cnts, ms = fn(item["img"], args.min_area, dark)
            pb[item["stem"]] = cnts
            ts.append(ms)
        preds_map[name] = pb
        records_map[name] = score_dataset(dataset, pb, ts)

    # YOLOv8-seg zero-shot
    for name, ver, cont in [
        ("yolo-v1", "v1", None),
        ("yolo-v2", "v2", None),
        ("yolo-v2 (cont=0.85)", "v2", 0.85),
    ]:
        mpath = resolve_model_path(ver)
        model, dev = _load_model(model_name=mpath)
        _ = model.predict(source=dataset[0]["img"], conf=args.conf, device=dev, verbose=False)
        pb, ts = {}, []
        for item in dataset:
            t0 = time.perf_counter()
            res = model.predict(source=item["img"], conf=args.conf, device=dev, verbose=False)[0]
            cnts, areas = [], []
            if res.masks is not None and len(res.masks.xy) > 0:
                for poly in res.masks.xy:
                    if len(poly) < 3:
                        continue
                    c = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
                    a = float(cv2.contourArea(c))
                    if a >= args.min_area:
                        cnts.append(c)
                        areas.append(a)
            if cont is not None and len(cnts) > 1:
                kidx, _ = suppress_contained_contours(cnts, thresh=cont, areas=areas)
                cnts = [cnts[k] for k in kidx]
            ts.append((time.perf_counter() - t0) * 1000.0)
            pb[item["stem"]] = cnts
        preds_map[name] = pb
        records_map[name] = score_dataset(dataset, pb, ts)

    order = [
        "contours (dark)",
        "contours (bright)",
        "watershed (dark)",
        "watershed (bright)",
        "yolo-v1",
        "yolo-v2",
        "yolo-v2 (cont=0.85)",
    ]

    summary_all = {k: agg(records_map[k]) for k in order}
    summary_dark = {k: agg([r for r in records_map[k] if r["polarity"] == "dark"]) for k in order}
    summary_bright = {k: agg([r for r in records_map[k] if r["polarity"] == "bright"]) for k in order}

    for title, table in [
        (f"ALL ({len(dataset)} imgs)", summary_all),
        (f"DARK-ON-BRIGHT ({n_dark} imgs)", summary_dark),
        (f"BRIGHT-ON-DARK ({n_bright} imgs)", summary_bright),
    ]:
        print(f"\n=== EMPS {title} | exact mask IoU@0.5 ===")
        for k in order:
            s = table[k]
            print(
                f"  {k:<20} | P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                f"mIoU={s['miou']:.3f} | MAE={s['mae']:5.2f} | D50Err={s['d50_err_pct']:5.1f}% "
                f"| PoolD50={s['pool_d50_pred']:4.1f}/{s['pool_d50_gt']:4.1f}px | {s['avg_ms']:5.1f}ms"
            )

    out_json = Path("data/outputs/emps_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"all": summary_all, "dark": summary_dark, "bright": summary_bright}, indent=2),
        encoding="utf-8",
    )

    if not args.no_assets:
        save_benchmark_chart(Path("docs/assets/emps_benchmark.png"), summary_all, summary_dark, summary_bright)
        save_visual_grid(
            Path("docs/assets/emps_zero_shot.jpg"),
            dataset,
            preds_map["watershed (dark)"],
            preds_map["watershed (bright)"],
            preds_map["yolo-v1"],
            preds_map["yolo-v2"],
            args.min_area,
        )
        print("\nSaved docs/assets/emps_benchmark.png, docs/assets/emps_zero_shot.jpg, data/outputs/emps_summary.json")


if __name__ == "__main__":
    main()