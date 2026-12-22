import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.benchmark import benchmark_image
from src.metrics import compute_psd_summary, particles_to_dataframe
from src.segmenter import segment_contours, segment_watershed
from src.video_processor import stream_video
from src.yolo_segmenter import segment_yolo

st.set_page_config(
    page_title="Real-Time CV Particle Size Analyzer",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Real-Time CV Object & Particle Size Analyzer")
st.caption("Modular OpenCV, Watershed & GPU-accelerated YOLOv8-seg pipeline with calibrated PSD analytics.")

SAMPLE_DIR = Path("data/raw")
SAMPLES = {
    "Clean Separated Particles": SAMPLE_DIR / "clean_particles.png",
    "Noisy Particles": SAMPLE_DIR / "noisy_particles.png",
    "Overlapping Particles": SAMPLE_DIR / "overlapping_particles.png",
}

with st.sidebar:
    st.header("1. Input Mode")
    source = st.radio(
        "Choose input source",
        [
            "Built-in Sample",
            "Upload Image",
            "Batch Processing",
            "Video / Webcam (Real-Time)",
            "Benchmark Comparison",
        ],
    )

    image_bgr = None
    batch_files = None
    video_source = None
    bench_runs = 5

    if source in ("Built-in Sample", "Benchmark Comparison"):
        sample_name = st.selectbox("Select sample", list(SAMPLES.keys()))
        sample_path = SAMPLES[sample_name]
        if sample_path.exists():
            image_bgr = cv2.imread(str(sample_path))
        else:
            st.warning("Sample images not found. Run `python -m src.generate_samples`.")
        if source == "Benchmark Comparison":
            bench_runs = st.slider("Runs per engine (averaged)", min_value=3, max_value=20, value=10, step=1)
            bench_upload = st.file_uploader(
                "Or upload a custom image to benchmark",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
            )
            if bench_upload is not None:
                file_bytes = np.asarray(bytearray(bench_upload.read()), dtype=np.uint8)
                image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif source == "Upload Image":
        uploaded = st.file_uploader("Upload PNG / JPG / TIF", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif source == "Batch Processing":
        batch_files = st.file_uploader(
            "Upload multiple PNG / JPG / TIF images",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
        )
    else:
        video_type = st.radio("Video source", ["Upload Video File", "Live Webcam (Device 0)"])
        if video_type == "Upload Video File":
            vid_file = st.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov"])
            if vid_file is not None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid_file.name).suffix)
                tmp.write(vid_file.read())
                tmp.flush()
                video_source = tmp.name
        else:
            video_source = 0
        max_frames = st.slider("Max frames to process", min_value=50, max_value=1000, value=250, step=50)

    st.divider()
    st.header("2. Segmentation")
    seg_mode = st.selectbox(
        "Algorithm",
        ["Watershed (Overlapping)", "Contours (Separated)", "YOLOv8-seg (GPU Deep Learning)"],
    )

    yolo_conf = 0.25
    thresh_method = "otsu"
    dark_objects = True
    blur_kernel = 5
    min_distance = 13

    if seg_mode.startswith("YOLOv8-seg") or source == "Benchmark Comparison":
        yolo_conf = st.slider("YOLO Confidence Threshold", min_value=0.1, max_value=0.9, value=0.25, step=0.05)

    if not seg_mode.startswith("YOLOv8-seg") or source == "Benchmark Comparison":
        thresh_method = st.selectbox("Thresholding", ["otsu", "adaptive"])
        dark_objects = st.checkbox("Particles are darker than background", value=True)
        blur_kernel = st.slider("Gaussian Blur Kernel", min_value=1, max_value=15, value=5, step=2)
        if seg_mode.startswith("Watershed") or source == "Benchmark Comparison":
            min_distance = st.slider("Watershed Min Peak Distance (px)", min_value=5, max_value=60, value=13, step=1)

    min_area = st.slider("Min Particle Area (px²)", min_value=20, max_value=2000, value=100, step=20)

    st.divider()
    st.header("3. Scale Calibration")
    use_microns = st.checkbox("Convert pixels to microns (µm)", value=False)
    um_per_px = None
    if use_microns:
        um_per_px = st.number_input("Scale (µm per pixel)", min_value=0.001, value=0.5, step=0.05, format="%.3f")


def _run_engine(img_bgr: np.ndarray):
    if seg_mode.startswith("YOLOv8-seg"):
        return segment_yolo(
            img_bgr,
            conf=yolo_conf,
            min_area=float(min_area),
            um_per_px=um_per_px,
        )
    if seg_mode.startswith("Watershed"):
        annotated, particles, mask = segment_watershed(
            img_bgr,
            min_area=float(min_area),
            min_distance=min_distance,
            blur_kernel=blur_kernel,
            method=thresh_method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )
        return annotated, particles, mask, None
    annotated, particles, mask = segment_contours(
        img_bgr,
        min_area=float(min_area),
        blur_kernel=blur_kernel,
        method=thresh_method,
        dark_objects=dark_objects,
        um_per_px=um_per_px,
    )
    return annotated, particles, mask, None


# --- Batch Processing Mode ---
if source == "Batch Processing":
    st.subheader("Batch Multi-Image Processing")
    if not batch_files:
        st.info("Upload two or more images from the sidebar to run batch analysis.")
        st.stop()

    st.write(f"**{len(batch_files)} image(s) queued** using `{seg_mode}`.")
    if st.button("Run Batch Analysis", type="primary"):
        progress = st.progress(0)
        summary_rows = []
        all_particle_dfs = []
        previews = []

        for i, f in enumerate(batch_files, start=1):
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is None:
                continue

            t0 = time.perf_counter()
            annotated, particles, _, _ = _run_engine(img)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            summary = compute_psd_summary(particles, use_microns=use_microns)
            unit = summary["unit"]
            summary_rows.append({
                "file": f.name,
                "count": summary["count"],
                f"d10 ({unit})": summary["d10"],
                f"d50 ({unit})": summary["d50"],
                f"d90 ({unit})": summary["d90"],
                "span": summary["span"],
                "latency_ms": round(latency_ms, 2),
            })

            if particles:
                df_p = particles_to_dataframe(particles)
                df_p.insert(0, "source_file", f.name)
                all_particle_dfs.append(df_p)

            previews.append((f.name, annotated, summary["count"]))
            progress.progress(i / len(batch_files))

        df_summary = pd.DataFrame(summary_rows)
        st.success(f"Completed batch analysis on {len(df_summary)} image(s).")
        st.subheader("Batch Summary Table")
        st.dataframe(df_summary, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download Batch Summary CSV",
                data=df_summary.to_csv(index=False).encode("utf-8"),
                file_name="batch_summary.csv",
                mime="text/csv",
            )
        if all_particle_dfs:
            df_all = pd.concat(all_particle_dfs, ignore_index=True)
            with c2:
                st.download_button(
                    "Download All Particles CSV",
                    data=df_all.to_csv(index=False).encode("utf-8"),
                    file_name="batch_all_particles.csv",
                    mime="text/csv",
                )

        if previews:
            st.subheader("Annotated Previews (First 6)")
            cols = st.columns(3)
            for idx, (name, ann, cnt) in enumerate(previews[:6]):
                with cols[idx % 3]:
                    st.image(
                        cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                        caption=f"{name} — {cnt} detected",
                        width="stretch",
                    )
    st.stop()

# --- Benchmark Comparison Mode ---
if source == "Benchmark Comparison":
    st.subheader("Engine Benchmark Comparison (Contours vs. Watershed vs. YOLOv8-seg)")
    if image_bgr is None:
        st.info("Select a built-in sample or upload an image from the sidebar to benchmark.")
        st.stop()

    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Benchmark Input Image", width=480)
    if st.button("Run Side-by-Side Benchmark", type="primary"):
        with st.spinner(f"Running {bench_runs} iterations per engine (with GPU warm-up)..."):
            df_bench = benchmark_image(
                image_bgr,
                runs=bench_runs,
                min_area=float(min_area),
                min_distance=min_distance,
                conf=yolo_conf,
                um_per_px=um_per_px,
            )

        st.dataframe(df_bench, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_lat = px.bar(
                df_bench,
                x="Engine",
                y="Avg Latency (ms)",
                color="Engine",
                title="Average Latency (ms) — Lower is Faster",
                text="Avg Latency (ms)",
            )
            fig_lat.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_lat, width="stretch")
        with c2:
            fig_fps = px.bar(
                df_bench,
                x="Engine",
                y="FPS",
                color="Engine",
                title="Throughput (FPS) — Higher is Faster",
                text="FPS",
            )
            fig_fps.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_fps, width="stretch")

        st.download_button(
            "Download Benchmark CSV",
            data=df_bench.to_csv(index=False).encode("utf-8"),
            file_name="engine_benchmark_results.csv",
            mime="text/csv",
        )
    st.stop()

# --- Real-Time Video / Webcam Mode ---
if source == "Video / Webcam (Real-Time)":
    st.subheader("Real-Time Video / Webcam Analysis")
    if video_source is None:
        st.info("Upload a video file or select Live Webcam (Device 0) from the sidebar.")
        st.stop()

    start_btn = st.button("Start Real-Time Analysis", type="primary")
    if start_btn:
        k1, k2, k3, k4, k5 = st.columns(5)
        m_fps = k1.empty()
        m_count = k2.empty()
        m_unique = k3.empty()
        m_d50 = k4.empty()
        m_frame = k5.empty()

        frame_slot = st.empty()
        history = []

        try:
            for idx, annotated, summary, fps in stream_video(
                source=video_source,
                seg_mode=seg_mode,
                min_area=float(min_area),
                min_distance=min_distance,
                blur_kernel=blur_kernel,
                method=thresh_method,
                dark_objects=dark_objects,
                um_per_px=um_per_px,
                conf=yolo_conf,
                max_frames=max_frames,
            ):
                unit = summary["unit"]
                m_fps.metric("Live FPS", f"{fps:.1f}")
                m_count.metric("In-Frame Count", summary["count"])
                m_unique.metric("Unique Tracked", summary.get("unique_count", summary["count"]))
                m_d50.metric(f"D50 Median ({unit})", summary["d50"])
                m_frame.metric("Frame #", idx)

                frame_slot.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    width="stretch",
                )
                history.append({
                    "frame": idx,
                    "fps": round(fps, 2),
                    "count": summary["count"],
                    "unique_count": summary.get("unique_count", summary["count"]),
                    "d10": summary["d10"],
                    "d50": summary["d50"],
                    "d90": summary["d90"],
                    "span": summary["span"],
                    "unit": unit,
                })
        except RuntimeError as exc:
            st.error(str(exc))

        if history:
            df_hist = pd.DataFrame(history)
            st.success(f"Processed {len(df_hist)} frames (avg FPS: {df_hist['fps'].mean():.1f}).")
            st.dataframe(df_hist, width="stretch", hide_index=True)
            st.download_button(
                "Download Video Frame Metrics CSV",
                data=df_hist.to_csv(index=False).encode("utf-8"),
                file_name="video_particle_metrics.csv",
                mime="text/csv",
            )
    st.stop()

# --- Static Image Mode ---
if image_bgr is None:
    st.info("Select a built-in sample or upload an image from the sidebar to begin.")
    st.stop()

annotated, particles, mask, device_badge = _run_engine(image_bgr)

if device_badge:
    st.caption(f"⚡ Active Inference Device: **{device_badge}**")

summary = compute_psd_summary(particles, use_microns=use_microns)
unit = summary["unit"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Particle Count", summary["count"])
k2.metric(f"D10 ({unit})", summary["d10"])
k3.metric(f"D50 Median ({unit})", summary["d50"])
k4.metric(f"D90 ({unit})", summary["d90"])
k5.metric("Span (D90-D10)/D50", summary["span"])

tab_overlay, tab_mask = st.tabs(["Original vs. Segmented", "Binary Segmentation Mask"])
with tab_overlay:
    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Original Image", width="stretch")
    with col2:
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption=f"{seg_mode} — {summary['count']} detected",
            width="stretch",
        )
with tab_mask:
    st.image(mask, caption="Binary Segmentation Mask", width="stretch")

if particles:
    df = particles_to_dataframe(particles)
    diam_col = "eq_diameter_um" if use_microns else "eq_diameter_px"
    diameters = df[diam_col].sort_values().to_numpy()
    cum_pct = np.linspace(0, 100, len(diameters))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Histogram(x=diameters, nbinsx=15, name="Count", marker_color="#3b82f6", opacity=0.75),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=diameters, y=cum_pct, mode="lines+markers", name="Cumulative %", line=dict(color="#ef4444", width=2)),
        secondary_y=True,
    )
    fig.update_layout(
        title=f"Particle Size Distribution ({unit})",
        xaxis_title=f"Equivalent Diameter ({unit})",
        yaxis_title="Particle Count",
        yaxis2_title="Cumulative %",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Per-Particle Measurements")
    st.dataframe(df, width="stretch", hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Measurements CSV",
        data=csv_bytes,
        file_name="particle_measurements.csv",
        mime="text/csv",
    )
else:
    st.warning("No objects detected. Try lowering the confidence threshold (YOLO) or adjusting thresholding/min area.")

