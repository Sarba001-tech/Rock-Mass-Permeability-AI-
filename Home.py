"""CoalPerm AI — Home Dashboard.

Entry point for Streamlit multipage navigation:
    streamlit run Home.py
"""

from __future__ import annotations

import streamlit as st

from src.config import (
    DEEPROCK_SR_DOI,
    DEEPROCK_SR_NAME,
    DEEPROCK_SR_URL,
    PALETTE,
    get_config,
    get_system_status,
)
from src.ui import (
    init_page,
    render_metric_card,
    render_scientific_notice,
    render_workflow_diagram,
)

init_page(page_title="Home Dashboard", page_icon="🪨")

cfg = get_config()
status = get_system_status(cfg)

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="cp-hero">
        <div class="cp-hero-title">COALPERM AI</div>
        <div class="cp-hero-sub">Explainable Ensemble ML for Rock Mass Permeability Prediction in Coalfields</div>
        <p class="cp-hero-desc">
            An intelligent research platform for rock image analysis, structural feature extraction,
            and explainable machine learning — engineered for both full local SSD processing on
            workstations and lightweight public deployment on Streamlit Community Cloud.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Live System & Data Status Cards (strictly real state — zero fabricated values)
# ---------------------------------------------------------------------------
st.markdown("### System & Research Pipeline Status")
c1, c2, c3, c4 = st.columns(4)

with c1:
    mode_accent = PALETTE["success"] if status["is_local"] else PALETTE["accent"]
    mode_note = "Local SSD access enabled" if status["is_local"] else "Lightweight upload mode"
    render_metric_card("Operating Mode", str(status["mode_label"]), mode_note, mode_accent)

with c2:
    if status["is_local"]:
        if status["manifest_exists"]:
            ds_val = "Indexed"
            ds_note = f"{status['indexed_images']:,} images in manifest"
            ds_accent = PALETTE["success"]
        else:
            ds_val = "Dataset not indexed yet"
            ds_note = "Run scan in Dataset Explorer"
            ds_accent = PALETTE["warning"]
    else:
        ds_val = "Cloud Mode"
        ds_note = "Local 19 GB dataset not mounted"
        ds_accent = PALETTE["accent"]
    render_metric_card("Dataset Status", ds_val, ds_note, ds_accent)

with c3:
    if status["features_exists"]:
        feat_val = f"{status['processed_images']:,} Processed"
        feat_note = f"{status['extracted_feature_count']} / {status['canonical_feature_count']} descriptors"
        feat_accent = PALETTE["accent_secondary"]
    else:
        feat_val = "No batch features yet"
        feat_note = f"Schema: {status['canonical_feature_count']} descriptors ready"
        feat_accent = PALETTE["warning"]
    render_metric_card("Extracted Features", feat_val, feat_note, feat_accent)

with c4:
    if status["model_exists"]:
        model_val = str(status["active_model_name"] or "Model Ready")
        model_note = "Loaded from models/"
        model_accent = PALETTE["success"]
    else:
        model_val = "Model not trained yet"
        model_note = (
            "Permeability labels unavailable"
            if not status["labels_exists"]
            else "Labels file detected — train model"
        )
        model_accent = PALETTE["warning"]
    render_metric_card("Model Availability", model_val, model_note, model_accent)

render_scientific_notice(
    "The selected image dataset (DeepRock-SR) contains 2D rock images including coal, "
    "but does not include matching experimentally measured permeability labels. "
    "Supervised permeability prediction and SHAP explanations remain transparently unavailable "
    "until a valid sample-level permeability CSV is supplied and a model is trained."
)

# ---------------------------------------------------------------------------
# Quick Navigation Buttons
# ---------------------------------------------------------------------------
st.markdown("### Quick Navigation")
q1, q2, q3, q4 = st.columns(4)
with q1:
    if st.button("Dataset Explorer", use_container_width=True):
        st.switch_page("pages/1_Dataset_Explorer.py")
    if st.button("Permeability Prediction", use_container_width=True):
        st.switch_page("pages/5_Permeability_Prediction.py")
with q2:
    if st.button("Image Analysis", use_container_width=True):
        st.switch_page("pages/2_Image_Analysis.py")
    if st.button("Explainable AI (SHAP)", use_container_width=True):
        st.switch_page("pages/6_Explainable_AI.py")
with q3:
    if st.button("Fracture & Texture Analysis", use_container_width=True):
        st.switch_page("pages/3_Fracture_Texture_Analysis.py")
    if st.button("Model Performance", use_container_width=True):
        st.switch_page("pages/7_Model_Performance.py")
with q4:
    if st.button("Feature Extraction", use_container_width=True):
        st.switch_page("pages/4_Feature_Extraction.py")
    if st.button("About the Project", use_container_width=True):
        st.switch_page("pages/8_About.py")

st.markdown("---")

# ---------------------------------------------------------------------------
# Overview + Workflow Diagram
# ---------------------------------------------------------------------------
left, right = st.columns([1.25, 1])

with left:
    st.markdown(
        """
        <div class="cp-card">
            <h3>Project Overview</h3>
            <p>
                CoalPerm AI is a B.Tech final-year Computer Science and Engineering research platform
                combining digital image processing, Gray-Level Co-occurrence Matrix (GLCM) texture
                quantification, ensemble machine learning, and SHAP-based Explainable AI for studying
                rock and coal imagery in coalfield permeability research.
            </p>
            <h4>Research Objectives</h4>
            <ul>
                <li>Preprocess, enhance, and analyze uploaded rock and coal images interactively.</li>
                <li>Extract statistical, edge, orientation, and GLCM texture descriptors.</li>
                <li>Index large local image archives lazily without exhausting workstation RAM.</li>
                <li>Enable sample-level, group-aware ensemble ML regression when measured labels exist.</li>
                <li>Provide transparent SHAP feature-attribution explanations for trained models.</li>
                <li>Maintain strict separation between image descriptors and physical measurements.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="cp-card">
            <h3>Dataset Reference — {DEEPROCK_SR_NAME}</h3>
            <p>
                <strong>DeepRock-SR</strong> is an open rock-imaging benchmark containing 2D images
                and 3D volumes across multiple rock types, including coal. The ~19 GB archive stays
                exclusively on local SSD storage and is never uploaded to GitHub or Streamlit Cloud.
            </p>
            <p>
                Official dataset page:
                <a href="{DEEPROCK_SR_URL}" target="_blank" style="color:{PALETTE['accent']};">{DEEPROCK_SR_URL}</a><br/>
                DOI:
                <a href="{DEEPROCK_SR_DOI}" target="_blank" style="color:{PALETTE['accent_secondary']};">{DEEPROCK_SR_DOI}</a>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="cp-card">
            <h3>Technology Stack</h3>
            <p>
                <span class="cp-pill cp-pill-info">Python</span>
                <span class="cp-pill cp-pill-cyan">Streamlit</span>
                <span class="cp-pill cp-pill-info">OpenCV</span>
                <span class="cp-pill cp-pill-info">Pillow</span>
                <span class="cp-pill cp-pill-info">scikit-image</span>
                <span class="cp-pill cp-pill-cyan">NumPy &amp; pandas</span>
                <span class="cp-pill cp-pill-ok">scikit-learn</span>
                <span class="cp-pill cp-pill-ok">XGBoost (optional)</span>
                <span class="cp-pill cp-pill-cyan">SHAP</span>
                <span class="cp-pill cp-pill-info">Plotly &amp; Matplotlib</span>
                <span class="cp-pill cp-pill-info">joblib</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown('<div class="cp-card"><h3 style="text-align:center;">Research Pipeline Workflow</h3>', unsafe_allow_html=True)
    render_workflow_diagram()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Application Modules Grid
# ---------------------------------------------------------------------------
st.markdown("### Core Application Modules")
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        """
        <div class="cp-card">
            <h4>Imaging &amp; Structural Analysis</h4>
            <p>Interactive preprocessing (blur, denoising, CLAHE), Canny/Sobel/Laplacian edges,
            binary/adaptive/Otsu thresholding, GLCM texture, contours, and edge orientation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        """
        <div class="cp-card">
            <h4>Dataset &amp; Feature Engineering</h4>
            <p>Recursive lazy scanning for DeepRock-SR, disk-cached thumbnails, pagination,
            CSV manifest export, and sequential one-by-one feature extraction to CSV.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        """
        <div class="cp-card">
            <h4>Ensemble ML &amp; Explainable AI</h4>
            <p>Label validation, sample-level group splitting, Random Forest / Extra Trees /
            Gradient Boosting / XGBoost regressors, log10 transform handling, and SHAP plots.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

