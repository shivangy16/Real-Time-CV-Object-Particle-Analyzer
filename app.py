from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.metrics import compute_psd_summary, particles_to_dataframe
from src.segmenter import segment_contours, segment_watershed

st.set_page_config(
    page_title="Real-Time CV Particle Size Analyzer",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Real-Time CV Object & Particle Size Analyzer")
st.caption("Modular OpenCV & Watershed segmentation pipeline with calibrated PSD analytics.")

SAMPLE_DIR = Path("data/raw")
SAMPLES = {
    "Clean Separated Particles": SAMPLE_DIR / "clean_particles.png",
    "Noisy Particles": SAMPLE_DIR / "noisy_particles.png",
    "Overlapping Particles": SAMPLE_DIR / "overlapping_particles.png",
}

with st.sidebar:
    st.header("1. Input Image")
    source = st.radio("Choose input source", ["Built-in Sample", "Upload Image"])
    image_bgr = None

    if source == "Built-in Sample":
        sample_name = st.selectbox("Select sample", list(SAMPLES.keys()))
        sample_path = SAMPLES[sample_name]
        if sample_path.exists():
            image_bgr = cv2.imread(str(sample_path))
        else:
            st.warning("Sample images not found. Run `python -m src.generate_samples`.")
    else:
        uploaded = st.file_uploader("Upload PNG / JPG / TIF", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.divider()
    st.header("2. Segmentation")
    seg_mode = st.selectbox("Algorithm", ["Watershed (Overlapping)", "Contours (Separated)"])
    thresh_method = st.selectbox("Thresholding", ["otsu", "adaptive"])
    dark_objects = st.checkbox("Particles are darker than background", value=True)
    blur_kernel = st.slider("Gaussian Blur Kernel", min_value=1, max_value=15, value=5, step=2)
    min_area = st.slider("Min Particle Area (px²)", min_value=20, max_value=2000, value=100, step=20)
    min_distance = 20
    if seg_mode.startswith("Watershed"):
        min_distance = st.slider("Watershed Min Peak Distance (px)", min_value=5, max_value=60, value=18, step=1)

    st.divider()
    st.header("3. Scale Calibration")
    use_microns = st.checkbox("Convert pixels to microns (µm)", value=False)
    um_per_px = None
    if use_microns:
        um_per_px = st.number_input("Scale (µm per pixel)", min_value=0.001, value=0.5, step=0.05, format="%.3f")

if image_bgr is None:
    st.info("Select a built-in sample or upload an image from the sidebar to begin.")
    st.stop()

if seg_mode.startswith("Watershed"):
    annotated, particles, mask = segment_watershed(
        image_bgr,
        min_area=float(min_area),
        min_distance=min_distance,
        blur_kernel=blur_kernel,
        method=thresh_method,
        dark_objects=dark_objects,
        um_per_px=um_per_px,
    )
else:
    annotated, particles, mask = segment_contours(
        image_bgr,
        min_area=float(min_area),
        blur_kernel=blur_kernel,
        method=thresh_method,
        dark_objects=dark_objects,
        um_per_px=um_per_px,
    )

summary = compute_psd_summary(particles, use_microns=use_microns)
unit = summary["unit"]

# KPI Metrics Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Particle Count", summary["count"])
k2.metric(f"D10 ({unit})", summary["d10"])
k3.metric(f"D50 Median ({unit})", summary["d50"])
k4.metric(f"D90 ({unit})", summary["d90"])
k5.metric("Span (D90-D10)/D50", summary["span"])

# Visual Comparison Tabs
tab_overlay, tab_mask = st.tabs(["Original vs. Segmented", "Binary Preprocessing Mask"])
with tab_overlay:
    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Original Image", width='stretch')
    with col2:
        st.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption=f"{seg_mode} — {summary['count']} detected",
            width='stretch',
        )
with tab_mask:
    st.image(mask, caption="Thresholded & Cleaned Binary Mask", width='stretch')

# Particle Size Distribution Plot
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
    st.plotly_chart(fig, width='stretch')

    st.subheader("Per-Particle Measurements")
    st.dataframe(df, width='stretch', hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Measurements CSV",
        data=csv_bytes,
        file_name="particle_measurements.csv",
        mime="text/csv",
    )
else:
    st.warning("No particles detected. Try adjusting the thresholding method, blur kernel, or minimum area.")
