"""Page 3 — Fracture & Texture Analysis (Candidate Features + GLCM)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import STREAMLIT_UPLOAD_TYPES
from src.image_processing import ImageLoadError, image_to_png_bytes, load_uploaded_file
from src.texture_analysis import run_full_texture_analysis
from src.ui import (
    init_page,
    render_empty_state,
    render_page_header,
    render_scientific_notice,
)
from src.visualization import (
    plot_glcm_bars,
    plot_intensity_histogram,
    plot_orientation_polar,
)

init_page(page_title="Fracture & Texture Analysis", page_icon="🕸️")
render_page_header(
    "Fracture & Texture Analysis",
    "Candidate edge/contour features, connected components, edge orientation, and GLCM texture descriptors.",
)

render_scientific_notice(
    "Detected edges, contours, and connected components are labeled strictly as candidate image features "
    "— not every edge is a real geological fracture. Likewise, dark pixel fraction is an intensity "
    "descriptor and must NOT be interpreted as physical porosity without calibrated segmentation."
)

uploaded_file = st.file_uploader(
    "Upload a rock or coal image for structural & texture analysis",
    type=STREAMLIT_UPLOAD_TYPES,
)

if uploaded_file is None:
    render_empty_state(
        "Upload an Image to Run Texture & Candidate Feature Analysis",
        "Upload a coal or rock image to inspect GLCM texture metrics (contrast, dissimilarity, "
        "homogeneity, energy, correlation), candidate edge contours, connected components, "
        "and dominant orientation distribution.",
    )
    st.stop()

try:
    rgb_image, meta = load_uploaded_file(uploaded_file)
except ImageLoadError as exc:
    st.error(str(exc))
    st.stop()

# Controls
c1, c2, c3, c4 = st.columns(4)
with c1:
    canny_low = st.slider("Canny low threshold", 10, 200, 50, 5)
with c2:
    canny_high = st.slider("Canny high threshold", 20, 255, 150, 5)
with c3:
    min_area = st.slider("Min candidate component size", 5, 200, 15, 5)
with c4:
    dark_thresh = st.slider("Dark pixel threshold (0–255)", 10, 140, 64, 2)

glcm_levels = st.select_slider(
    "GLCM quantization levels",
    options=[16, 32, 64],
    value=32,
    help="Fewer gray levels speed up GLCM computation and reduce pixel-noise sensitivity.",
)

with st.spinner("Computing GLCM texture, contours, connected components, and orientation..."):
    result = run_full_texture_analysis(
        rgb_image,
        canny_low=canny_low,
        canny_high=canny_high,
        min_component_area=min_area,
        dark_threshold=dark_thresh,
        glcm_levels=glcm_levels,
    )

gray = result["gray"]
edge_map = result["edge_map"]
glcm = result["glcm"]
contours = result["contours"]
orient = result["orientation"]
desc = result["descriptors"]

# ---------------------------------------------------------------------------
# A. Candidate Fracture & Edge Visualization
# ---------------------------------------------------------------------------
st.markdown("### A. Candidate Edge, Contour & Connected-Component Features")
v1, v2, v3 = st.columns(3)
with v1:
    st.image(gray, caption="Grayscale Input", use_container_width=True)
with v2:
    st.image(edge_map, caption="Candidate Edge Map (Canny)", use_container_width=True)
with v3:
    st.image(
        contours["overlay_rgb"],
        caption="Candidate Contours & Top-10 Bounding Boxes",
        use_container_width=True,
    )
    st.download_button(
        "Download Contour Overlay PNG",
        data=image_to_png_bytes(contours["overlay_rgb"]),
        file_name=f"candidate_contours_{meta['filename']}.png",
        mime="image/png",
        use_container_width=True,
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Contours", f"{contours['filtered_contours']:,}", help="Contours above minimum size/arc.")
m2.metric("Connected Components", f"{contours['connected_components']:,}", help="8-connected edge pixel clusters.")
m3.metric("Mean Contour Length", f"{contours['mean_contour_length_px']:.1f} px")
m4.metric("Dominant Orientation", f"{orient['dominant_angle_deg']:.1f}°", help="Dominant edge-tangent angle (0°–180°).")

# ---------------------------------------------------------------------------
# B. GLCM Texture Analysis
# ---------------------------------------------------------------------------
st.markdown("### B. GLCM Texture Descriptors")
g1, g2, g3, g4, g5 = st.columns(5)
g1.metric("Contrast", f"{glcm['glcm_contrast']:.4f}")
g2.metric("Dissimilarity", f"{glcm['glcm_dissimilarity']:.4f}")
g3.metric("Homogeneity", f"{glcm['glcm_homogeneity']:.4f}")
g4.metric("Energy", f"{glcm['glcm_energy']:.4f}")
g5.metric("Correlation", f"{glcm['glcm_correlation']:.4f}")

chart_l, chart_r = st.columns(2)
with chart_l:
    st.plotly_chart(plot_glcm_bars(glcm), use_container_width=True)
with chart_r:
    st.plotly_chart(
        plot_orientation_polar(orient["bin_centers_deg"], orient["weights"]),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# C. Additional Image Descriptors & Histogram
# ---------------------------------------------------------------------------
st.markdown("### C. Additional Image Descriptors")
d_left, d_right = st.columns([1.1, 1])
with d_left:
    st.plotly_chart(plot_intensity_histogram(gray, title="Grayscale Intensity Distribution"), use_container_width=True)
with d_right:
    desc_df = pd.DataFrame(
        [
            {"Descriptor": "Dark Pixel Fraction", "Value": f"{desc['dark_pixel_fraction']:.4f}", "Note": f"Pixels < {dark_thresh} (NOT physical porosity)"},
            {"Descriptor": "Edge Density", "Value": f"{desc['edge_density']:.4f}", "Note": "Fraction of Canny edge pixels"},
            {"Descriptor": "Grayscale Variance", "Value": f"{desc['grayscale_variance']:.2f}", "Note": "Spread of pixel intensity"},
            {"Descriptor": "Orientation Entropy", "Value": f"{orient['orientation_entropy']:.4f}", "Note": "0 = aligned, 1 = isotropic"},
            {"Descriptor": "Anisotropy Index", "Value": f"{orient['anisotropy_index']:.4f}", "Note": "1 − normalized orientation entropy"},
        ]
    )
    st.dataframe(desc_df, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
with st.expander("Metric Explanations (Scientific Reference)", expanded=False):
    st.markdown(
        """
        - **GLCM Contrast:** Local intensity variation between neighboring pixels; higher values indicate rougher or sharper transitions.
        - **GLCM Dissimilarity:** Linear measure of gray-level differences between paired pixels.
        - **GLCM Homogeneity:** Measures closeness of elements to the GLCM diagonal; higher values indicate smoother, more uniform texture.
        - **GLCM Energy (ASM^0.5):** Measures textural uniformity/order; higher values reflect repetitive or homogeneous patterns.
        - **GLCM Correlation:** Linear dependency between intensities of neighboring pixels along the evaluated directions.
        - **Dark Pixel Fraction:** Proportion of pixels below a chosen intensity threshold. Without calibrated imaging (e.g., segmented µCT), dark pixels may also represent shadows, organic macerals, or mineral contrast rather than pores.
        - **Edge Density & Contours:** Density and geometry of Canny edge detections — candidate linear features that may correspond to bedding planes, mineral boundaries, noise, or fractures.
        - **Orientation Entropy / Anisotropy:** Summarizes whether candidate edges align along preferred directions (low entropy, high anisotropy) or scatter uniformly (high entropy).
        """
    )

