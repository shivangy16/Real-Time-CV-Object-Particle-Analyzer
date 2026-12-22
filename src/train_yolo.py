from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO


MODELS_DIR = Path("models")
DEFAULT_DATA = Path("data/yolo_dataset/data.yaml")
DEFAULT_BASE = "yolov8n-seg.pt"


def train(
    data_yaml: Path = DEFAULT_DATA,
    epochs: int = 35,
    imgsz: int = 640,
    batch: int = 8,
    base_model: str = DEFAULT_BASE,
) -> Path:
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} not found. Run 'python -m src.dataset_builder' first."
        )

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Training {base_model} on device={device} | epochs={epochs} | imgsz={imgsz} | batch={batch}")

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/particle_seg",
        name="yolov8n_seg",
        exist_ok=True,
        patience=12,
        workers=2,
        verbose=True,
    )

    best_src = Path(results.save_dir) / "weights" / "best.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_dst = MODELS_DIR / "particle_yolov8n_seg.pt"
    shutil.copy2(best_src, best_dst)
    print(f"Saved best custom weights -> {best_dst.resolve()}")
    return best_dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n-seg on particle dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    train(data_yaml=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)


if __name__ == "__main__":
    main()
