"""Page 2 — Interactive Image Analysis & Preprocessing."""

from __future__ import annotations

import streamlit as st

from src.config import STREAMLIT_UPLOAD_TYPES, get_config
from src.image_processing import (
    ImageLoadError,
    apply_threshold,
    compute_basic_stats,
    detect_edges,
    image_to_png_bytes,
    load_uploaded_file,
    preprocess_image,
    resize_max_dim,
    to_grayscale,
)
from src.ui import (
    init_page,
    render_empty_state,
    render_page_header,
    render_scientific_notice,
)
from src.visualization import plot_intensity_histogram

init_page(page_title="Image Analysis", page_icon="🔬")
render_page_header(
    "Image Analysis & Preprocessing",
    "Interactive enhancement, edge detection, thresholding, intensity statistics, and downloadable outputs.",
)

cfg = get_config()

render_scientific_notice(
    "All metrics below (intensity statistics, histogram, edge density, thresholded regions) are "
    "image-analysis descriptors derived from pixel values. They are NOT direct measurements of "
    "physical rock permeability or porosity."
)

uploaded_file = st.file_uploader(
    "Upload a rock or coal image (PNG, JPG, JPEG, TIFF, BMP)",
    type=STREAMLIT_UPLOAD_TYPES,
    help="Processed temporarily in memory; uploaded images are not persisted to disk.",
)

if uploaded_file is None:
    render_empty_state(
        "Upload a Rock or Coal Image to Begin",
        "Choose a PNG, JPG, JPEG, TIFF, or BMP image above to run interactive preprocessing, "
        "contrast enhancement, edge detection (Canny/Sobel/Laplacian), and thresholding "
        "(Binary/Adaptive/Otsu).",
    )
    st.stop()

try:
    with st.spinner("Loading and validating image..."):
        rgb_image, meta = load_uploaded_file(uploaded_file)
except ImageLoadError as exc:
    st.error(str(exc))
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar / Top Controls
# ---------------------------------------------------------------------------
st.markdown("### Processing Controls")
ctrl1, ctrl2, ctrl3 = st.columns(3)

with ctrl1:
    st.markdown("**1. Preprocessing & Enhancement**")
    max_dim = st.slider(
        "Max processing dimension (px)",
        min_value=256,
        max_value=min(2048, cfg.max_preview_dim),
        value=min(1024, cfg.max_preview_dim),
        step=64,
        help="Resizes oversized images proportionally for fast interactive analysis.",
    )
    blur_method = st.selectbox("Noise filter", options=["none", "gaussian", "median"], index=1)
    kernel_size = st.slider(
        "Filter kernel size (odd)",
        min_value=1,
        max_value=15,
        value=5,
        step=2,
        help="Kernel size for Gaussian blur or Median filtering.",
    )
    denoise_strength = st.slider(
        "NL-Means denoising strength",
        min_value=0.0,
        max_value=15.0,
        value=0.0,
        step=1.0,
        help="Optional Non-Local Means denoising (set > 0 for noisy SEM/CT slices).",
    )
    hist_eq = st.selectbox(
        "Histogram equalization",
        options=["none", "clahe", "global"],
        index=1,
        help="CLAHE enhances local rock texture contrast without over-amplifying flat regions.",
    )
    contrast = st.slider("Contrast (alpha)", min_value=0.5, max_value=2.5, value=1.0, step=0.05)
    brightness = st.slider("Brightness (beta)", min_value=-80, max_value=80, value=0, step=2)

with ctrl2:
    st.markdown("**2. Edge Detection**")
    edge_method = st.selectbox("Operator", options=["canny", "sobel", "laplacian"], index=0)
    canny_low = st.slider("Canny low threshold", min_value=0, max_value=240, value=50, step=5)
    canny_high = st.slider("Canny high threshold", min_value=10, max_value=255, value=150, step=5)
    sobel_ksize = st.select_slider("Sobel / Laplacian kernel", options=[1, 3, 5, 7], value=3)

with ctrl3:
    st.markdown("**3. Thresholding**")
    thresh_method = st.selectbox("Method", options=["otsu", "binary", "adaptive"], index=0)
    thresh_val = st.slider("Binary threshold value", min_value=0, max_value=255, value=127, step=1)
    adaptive_block = st.slider("Adaptive block size (odd)", min_value=3, max_value=51, value=11, step=2)
    adaptive_c = st.slider("Adaptive constant C", min_value=-20, max_value=20, value=2, step=1)
    invert_thresh = st.checkbox("Invert thresholded output", value=False)

# ---------------------------------------------------------------------------
# Run Processing Pipeline
# ---------------------------------------------------------------------------
with st.spinner("Running image-processing pipeline..."):
    display_orig = resize_max_dim(rgb_image, max_dim=max_dim)
    gray_raw = to_grayscale(display_orig)
    enhanced = preprocess_image(
        display_orig,
        max_dim=None,
        blur_method=blur_method,
        kernel_size=kernel_size,
        contrast=contrast,
        brightness=brightness,
        hist_eq=hist_eq,
        denoise_strength=denoise_strength,
    )
    edges = detect_edges(
        enhanced,
        method=edge_method,
        canny_low=canny_low,
        canny_high=canny_high,
        sobel_ksize=sobel_ksize,
        laplacian_ksize=sobel_ksize,
    )
    thresholded, used_thresh = apply_threshold(
        enhanced,
        method=thresh_method,
        threshold_value=thresh_val,
        adaptive_block_size=adaptive_block,
        adaptive_c=adaptive_c,
        invert=invert_thresh,
    )
    stats = compute_basic_stats(enhanced, edge_image=edges)

# ---------------------------------------------------------------------------
# Image Metadata Strip
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Original Dimensions", f"{meta['width']} × {meta['height']} px")
m2.metric("File Size", str(meta["file_size_human"]))
m3.metric("Color Mode", str(meta["color_mode"]))
m4.metric("Format", str(meta["format"]))

# ---------------------------------------------------------------------------
# Side-by-Side Visualizations + Downloads
# ---------------------------------------------------------------------------
st.markdown("### Visual Comparison")
r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    st.image(display_orig, caption="Original Image", use_container_width=True)
with r1c2:
    st.image(gray_raw, caption="Grayscale Image", use_container_width=True)
    st.download_button(
        "Download Grayscale PNG",
        data=image_to_png_bytes(gray_raw),
        file_name=f"grayscale_{meta['filename']}.png",
        mime="image/png",
        use_container_width=True,
    )
with r1c3:
    st.image(enhanced, caption="Enhanced / Preprocessed Image", use_container_width=True)
    st.download_button(
        "Download Enhanced PNG",
        data=image_to_png_bytes(enhanced),
        file_name=f"enhanced_{meta['filename']}.png",
        mime="image/png",
        use_container_width=True,
    )

r2c1, r2c2 = st.columns(2)
with r2c1:
    st.image(edges, caption=f"Edge Detection ({edge_method.upper()})", use_container_width=True)
    st.download_button(
        "Download Edge Map PNG",
        data=image_to_png_bytes(edges),
        file_name=f"edges_{edge_method}_{meta['filename']}.png",
        mime="image/png",
        use_container_width=True,
    )
with r2c2:
    t_caption = (
        f"Thresholded ({thresh_method.upper()}, T={used_thresh:.1f})"
        if used_thresh == used_thresh
        else f"Thresholded ({thresh_method.upper()})"
    )
    st.image(thresholded, caption=t_caption, use_container_width=True)
    st.download_button(
        "Download Thresholded PNG",
        data=image_to_png_bytes(thresholded),
        file_name=f"threshold_{thresh_method}_{meta['filename']}.png",
        mime="image/png",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Basic Image Statistics & Histogram
# ---------------------------------------------------------------------------
st.markdown("### Image Intensity & Edge Statistics")
s1, s2, s3, s4, s5 = st.columns(5)
s1.metric("Mean Intensity", f"{stats['mean_intensity']:.2f}")
s2.metric("Std Deviation", f"{stats['std_intensity']:.2f}")
s3.metric("Min / Max", f"{stats['min_intensity']:.0f} / {stats['max_intensity']:.0f}")
s4.metric("Edge Density", f"{stats['edge_density']:.4f}")
s5.metric("Dark Pixel Fraction", f"{stats['dark_pixel_fraction']:.4f}")

st.plotly_chart(
    plot_intensity_histogram(enhanced, title="Preprocessed Grayscale Intensity Histogram"),
    use_container_width=True,
)

