from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import pandas as pd

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Input path not found: {input_path}")


def run_engine(
    img_bgr,
    engine: str,
    min_area: float,
    min_distance: int,
    blur_kernel: int,
    method: str,
    dark_objects: bool,
    um_per_px: float | None,
    conf: float,
    weights: str | None,
    save_annotated: bool,
    containment_thresh: float | None = None,
):
    if engine == "contours":
        ann, particles, _ = segment_contours(
            img_bgr,
            min_area=min_area,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )
        return ann, particles, "CPU"
    if engine == "watershed":
        ann, particles, _ = segment_watershed(
            img_bgr,
            min_area=min_area,
            min_distance=min_distance,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )
        return ann, particles, "CPU"

    from src.yolo_segmenter import resolve_model_path, segment_yolo

    version = "v1" if engine == "yolo-v1" else "v2"
    chosen = weights or resolve_model_path(version=version)
    ann, particles, _, dev = segment_yolo(
        img_bgr,
        model_name=chosen,
        conf=conf,
        min_area=min_area,
        um_per_px=um_per_px,
        draw=save_annotated,
        containment_thresh=containment_thresh,
    )
    return ann, particles, dev


def run_cli(args: argparse.Namespace) -> dict:
    paths = collect_images(args.input)
    if not paths:
        raise FileNotFoundError(f"No supported images found in {args.input}")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_annotated:
        (out_dir / "annotated").mkdir(parents=True, exist_ok=True)

    if args.containment_thresh is not None and not (0.0 < args.containment_thresh <= 1.0):
        raise ValueError(f"--containment-thresh must be in (0, 1], got {args.containment_thresh}")
    use_microns = args.um_per_px is not None and args.um_per_px > 0
    summary_rows: list[dict] = []
    particle_rows: list[dict] = []

    for img_path in paths:
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")

        t0 = time.perf_counter()
        ann, particles, device = run_engine(
            img_bgr=img,
            engine=args.engine,
            min_area=args.min_area,
            min_distance=args.min_distance,
            blur_kernel=args.blur_kernel,
            method=args.method,
            dark_objects=not args.bright_objects,
            um_per_px=args.um_per_px,
            conf=args.conf,
            weights=args.weights,
            save_annotated=args.save_annotated,
            containment_thresh=args.containment_thresh,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        psd = compute_psd_summary(
            particles,
            use_microns=use_microns,
            exclude_border=args.exclude_border,
        )
        row = {"image": img_path.name, "engine": args.engine, "device": device, "latency_ms": latency_ms, **psd}
        summary_rows.append(row)

        for p in particles:
            particle_rows.append({"image": img_path.name, **p})

        if args.save_annotated:
            cv2.imwrite(str(out_dir / "annotated" / f"{img_path.stem}_{args.engine}.png"), ann)

    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(particle_rows).to_csv(out_dir / "particles.csv", index=False, encoding="utf-8")

    payload = {
        "engine": args.engine,
        "exclude_border": bool(args.exclude_border),
        "containment_thresh": args.containment_thresh,
        "um_per_px": args.um_per_px,
        "images_processed": len(summary_rows),
        "results": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Headless Real-Time CV Particle Analyzer CLI.")
    p.add_argument("--input", "-i", type=Path, required=True, help="Image file or folder of images.")
    p.add_argument(
        "--engine",
        "-e",
        choices=("contours", "watershed", "yolo-v2", "yolo-v1"),
        default="watershed",
        help="Segmentation engine.",
    )
    p.add_argument("--output-dir", "-o", type=Path, default=Path("data/outputs/cli"))
    p.add_argument("--weights", type=str, default=None, help="Optional explicit YOLO .pt/.onnx path.")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument(
        "--containment-thresh",
        type=float,
        default=None,
        help="Optional (0, 1] larger-wins nested mask suppression ratio (e.g. 0.85 for glare-heavy scenes).",
    )
    p.add_argument("--min-area", type=float, default=100.0)
    p.add_argument("--min-distance", type=int, default=13)
    p.add_argument("--blur-kernel", type=int, default=5)
    p.add_argument("--method", choices=("otsu", "adaptive"), default="otsu")
    p.add_argument("--bright-objects", action="store_true", help="Segment bright objects on dark background.")
    p.add_argument("--um-per-px", type=float, default=None, help="Optional spatial calibration (µm/px).")
    p.add_argument("--exclude-border", action="store_true", help="Exclude frame-edge clipped particles from PSD.")
    p.add_argument("--save-annotated", action="store_true", help="Save annotated output PNGs.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = run_cli(args)
    df = pd.DataFrame(payload["results"])
    cols = ["image", "engine", "count", "border_excluded", "d50", "d32", "d43", "span", "latency_ms"]
    print(f"\nProcessed {payload['images_processed']} image(s) -> {args.output_dir}")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
