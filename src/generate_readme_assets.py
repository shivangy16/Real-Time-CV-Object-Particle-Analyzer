from __future__ import annotations

import shutil
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("docs/assets")
DATA_OUT = Path("data/outputs")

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


def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=FG, labelsize=9)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def make_latency_chart() -> None:
    labels = ["overlapping\n(10 dets)", "real_mitosis\n(133 dets)", "real_gravel\n(428 dets)"]
    base_ms = [17.35, 191.37, 276.99]
    opt_ms = [11.12, 21.35, 31.41]
    opt_draw_ms = [14.48, 24.99, 42.62]
    speedups = [b / o for b, o in zip(base_ms, opt_ms)]

    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=BG)
    fig.suptitle(
        "End-to-End YOLOv8n-seg Latency Optimization (RTX 5050, CUDA 12.8)",
        color=FG,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    _style_ax(ax1)
    b1 = ax1.bar(x - w, base_ms, w, label="Baseline (per-mask sync + resize)", color=RED)
    b2 = ax1.bar(x, opt_ms, w, label="Optimized masks.xy (draw=False)", color=GREEN)
    b3 = ax1.bar(x + w, opt_draw_ms, w, label="Optimized masks.xy (draw=True)", color=BLUE)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Total Latency (ms / frame, lower is better)")
    ax1.set_title("Frame Latency Comparison")
    ax1.set_ylim(0, 325)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="upper left")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", color=FG, fontsize=7.5)

    _style_ax(ax2)
    base_fps = [1000.0 / v for v in base_ms]
    opt_fps = [1000.0 / v for v in opt_ms]
    f1 = ax2.bar(x - 0.18, base_fps, 0.34, label="Baseline FPS", color=RED)
    f2 = ax2.bar(x + 0.18, opt_fps, 0.34, label="Optimized FPS (draw=False)", color=GREEN)
    ax2.axhline(30, color=AMBER, linestyle=":", linewidth=1.2, label="30 FPS real-time target")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Throughput (FPS, higher is better)")
    ax2.set_title("Real-Time Throughput & Speedup")
    ax2.set_ylim(0, 114)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="upper right")
    for bar, sp in zip(f2, speedups):
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.0,
            f"{v:.1f}\n({sp:.1f}x)",
            ha="center",
            va="bottom",
            color=GREEN,
            fontsize=8,
            fontweight="bold",
        )
    for bar in f1:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", color=FG, fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "latency_optimization.png", dpi=150, facecolor=BG)
    plt.close(fig)


def make_ablation_chart() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.3), facecolor=BG)
    fig.suptitle(
        "v1 (Synthetic-Only) vs. v2 (Domain-Randomized + Hard Negatives) Ablation",
        color=FG,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: F1@0.5
    _style_ax(ax1)
    cats1 = ["v1 Val\n(795 GT)", "v2 Hard Val\n(1,147 GT)"]
    x1 = np.arange(len(cats1))
    a1 = ax1.bar(x1 - 0.18, [0.887, 0.811], 0.34, label="v1 synth-only", color=RED)
    a2 = ax1.bar(x1 + 0.18, [0.898, 0.901], 0.34, label="v2 domain+neg", color=GREEN)
    ax1.set_xticks(x1, cats1)
    ax1.set_ylim(0.65, 1.05)
    ax1.set_ylabel("F1 @ IoU=0.50")
    ax1.set_title("Instance Segmentation F1")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=7.5, loc="upper center", ncol=2)
    for bars in (a1, a2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", color=FG, fontsize=8)

    # Panel 2: Hard-Negative False Positives
    _style_ax(ax2)
    cats2 = ["conf = 0.25", "conf = 0.50"]
    x2 = np.arange(len(cats2))
    n1 = ax2.bar(x2 - 0.18, [541, 22], 0.34, label="v1 synth-only", color=RED)
    n2 = ax2.bar(x2 + 0.18, [0, 0], 0.34, label="v2 domain+neg", color=GREEN)
    ax2.set_xticks(x2, cats2)
    ax2.set_ylim(0, 620)
    ax2.set_ylabel("Total False Positives (20 empty imgs)")
    ax2.set_title("Hard-Negative Rejection")
    for bars in (n1, n2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{int(b.get_height())}", ha="center", color=FG, fontsize=8.5, fontweight="bold")

    # Panel 3: Held-out real images (raw detections at conf=0.25)
    _style_ax(ax3)
    cats3 = ["real_coins\n(24 coins)", "real_mitosis\n(nuclei)*", "real_gravel\n(texture)"]
    x3 = np.arange(len(cats3))
    r1 = ax3.bar(x3 - 0.18, [105, 326, 456], 0.34, label="v1 synth-only", color=RED)
    r2 = ax3.bar(x3 + 0.18, [39, 252, 64], 0.34, label="v2 domain+neg", color=GREEN)
    ax3.set_xticks(x3, cats3)
    ax3.set_ylim(0, 530)
    ax3.set_ylabel("Raw Detections (@conf=0.25)")
    ax3.set_title("Held-Out Real Images (Zero Leakage)")
    for bars in (r1, r2):
        for b in bars:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{int(b.get_height())}", ha="center", color=FG, fontsize=8)

    fig.text(
        0.5,
        0.015,
        "*real_mitosis has no GT masks; v2 reduces noise/clutter overall but misses some very faint small nuclei (precision-recall tradeoff).",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])
    fig.savefig(OUT_DIR / "v1_vs_v2_ablation.png", dpi=150, facecolor=BG)
    plt.close(fig)


def make_tracker_chart() -> None:
    configs = [
        "Centroid\n(greedy)",
        "K+H pos\n(hits=1)",
        "K+H area\n(hits=1)",
        "K+H pos\n(hits=3)",
        "K+H area\n(hits=3)",
        "K+H area\n+maha (h=3)",
    ]
    mota = [83.8, 86.4, 87.0, 91.4, 91.6, 91.6]
    idf1 = [51.5, 80.8, 85.7, 91.9, 94.6, 90.3]
    idsw = [121, 31, 10, 7, 4, 5]
    unique = [240, 192, 201, 35, 34, 35]

    x = np.arange(len(configs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), facecolor=BG)
    fig.suptitle(
        "Multi-Object Tracker Ablation (30 Particles, 120 Frames, Occlusions + Clutter)",
        color=FG,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    _style_ax(ax1)
    b1 = ax1.bar(x - 0.18, mota, 0.34, label="MOTA (%)", color=BLUE)
    b2 = ax1.bar(x + 0.18, idf1, 0.34, label="IDF1 (%)", color=GREEN)
    ax1.set_xticks(x, configs, fontsize=8)
    ax1.set_ylim(40, 104)
    ax1.set_ylabel("Score (%, higher is better)")
    ax1.set_title("Tracking Accuracy (MOTA & IDF1)")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="lower right")
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}", ha="center", color=GREEN, fontsize=7.5, fontweight="bold")

    _style_ax(ax2)
    c1 = ax2.bar(x - 0.18, idsw, 0.34, label="ID Switches (ideal: 0)", color=RED)
    c2 = ax2.bar(x + 0.18, unique, 0.34, label="Unique IDs (ideal: 30)", color=PURPLE)
    ax2.axhline(30, color=AMBER, linestyle=":", linewidth=1.2, label="True particle count (30)")
    ax2.set_xticks(x, configs, fontsize=8)
    ax2.set_ylim(0, 270)
    ax2.set_ylabel("Count (lower / closer to 30 is better)")
    ax2.set_title("ID Stability & Clutter Suppression")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="upper right")
    for bars in (c1, c2):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"{int(bar.get_height())}", ha="center", color=FG, fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "tracker_ablation.png", dpi=150, facecolor=BG)
    plt.close(fig)


def _darken_label_backdrop(img: np.ndarray) -> np.ndarray:
    """Add a dark translucent backdrop behind yellow header text on grayscale grids."""
    out = img.copy()
    h, w = out.shape[:2]
    diff = out.max(axis=2).astype(np.int16) - out.min(axis=2).astype(np.int16)
    bands = [(0, min(h, 48))]
    if h > 120:
        bands.append((max(0, h // 2 - 12), min(h, h // 2 + 48)))
    for y0, y1 in bands:
        ys, xs = np.where(diff[y0:y1] > 40)
        if len(xs) == 0:
            continue
        bx0 = max(0, int(xs.min()) - 8)
        bx1 = min(w, int(xs.max()) + 10)
        by0 = max(0, y0 + int(ys.min()) - 5)
        by1 = min(h, y0 + int(ys.max()) + 6)
        roi = out[by0:by1, bx0:bx1]
        fg_mask = diff[by0:by1, bx0:bx1] > 25
        dark = np.array([15, 23, 42], dtype=np.float32)
        blended = (roi.astype(np.float32) * 0.22 + dark * 0.78).astype(np.uint8)
        roi[~fg_mask] = blended[~fg_mask]
        out[by0:by1, bx0:bx1] = roi
    return out


def export_side_by_sides() -> None:
    pairs = [
        ("ablation_v1_vs_v2_real_coins.png", "ablation_real_coins.jpg"),
        ("ablation_v1_vs_v2_real_mitosis.png", "ablation_real_mitosis.jpg"),
        ("ablation_v1_vs_v2_real_gravel.png", "ablation_real_gravel.jpg"),
        ("v2_train_preview.png", "v2_train_preview.jpg"),
    ]
    for src_name, dst_name in pairs:
        src = DATA_OUT / src_name
        if not src.exists():
            print(f"Skipping missing {src}")
            continue
        img = cv2.imread(str(src))
        if src_name == "v2_train_preview.png" and img is not None:
            img = _darken_label_backdrop(img)
        cv2.imwrite(str(OUT_DIR / dst_name), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_latency_chart()
    make_ablation_chart()
    make_tracker_chart()
    export_side_by_sides()
    total_kb = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file()) / 1024.0
    print(f"Generated README assets -> {OUT_DIR} ({total_kb:.1f} KB total):")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.name:<30} {p.stat().st_size / 1024.0:6.1f} KB")


if __name__ == "__main__":
    main()
