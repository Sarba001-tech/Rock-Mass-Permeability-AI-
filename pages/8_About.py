"""Page 8 — About CoalPerm AI (B.Tech Final-Year Research Project Documentation)."""

from __future__ import annotations

import streamlit as st

from src.config import DEEPROCK_SR_DOI, DEEPROCK_SR_NAME, DEEPROCK_SR_URL, PALETTE
from src.ui import init_page, render_page_header, render_workflow_diagram

init_page(page_title="About the Project", page_icon="ℹ️")
render_page_header(
    "About CoalPerm AI",
    "Explainable Ensemble ML for Rock Mass Permeability Prediction in Coalfields — B.Tech Final-Year CSE Project.",
)

st.markdown(
    """
    <div class="cp-card">
        <h3>Project Description</h3>
        <p>
            <strong>CoalPerm AI</strong> is a research-oriented machine learning web application designed
            to analyse rock and coal images, extract image-based structural and textural features, and
            support explainable permeability regression when matched experimental measurements are available.
            It is built with a dual-mode architecture supporting both heavy local SSD processing on a
            Windows workstation and lightweight public deployment on Streamlit Community Cloud.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="cp-card">
            <h3>Problem Statement</h3>
            <p>
                Laboratory measurement of coal and rock permeability is time-consuming, costly, and often
                limited to sparse core samples. Digital rock imagery offers rich visual information about
                surface texture and structural heterogeneity, yet black-box predictions without scientific
                validation or explainability risk misleading conclusions. CoalPerm AI establishes a
                transparent, modular, and scientifically disciplined framework linking image descriptors
                to permeability regression only when valid experimental labels exist.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="cp-card">
            <h3>Motivation</h3>
            <p>
                Coalfield methane drainage, gas outburst prevention, and subsurface fluid-flow modelling
                benefit from improved characterization of rock mass heterogeneity. Combining classical
                image processing, GLCM texture statistics, tree-based ensemble learning, and SHAP
                explainability enables students and researchers to inspect every stage from raw pixel
                intensities to model attributions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="cp-card">
        <h3>Research Objectives</h3>
        <ol>
            <li>Analyse rock and coal images using digital image processing.</li>
            <li>Extract statistical, structural, and texture descriptors.</li>
            <li>Investigate the relationship between image-derived features and measured permeability.</li>
            <li>Develop ensemble regression models using valid experimental labels.</li>
            <li>Apply Explainable AI (SHAP) to understand model behaviour.</li>
            <li>Present the results through an interactive, scientifically honest web application.</li>
        </ol>
    </div>
    """,
    unsafe_allow_html=True,
)

m_col, w_col = st.columns([1.2, 1])
with m_col:
    st.markdown(
        f"""
        <div class="cp-card">
            <h3>Methodology &amp; System Architecture</h3>
            <p>
                CoalPerm AI separates reusable scientific logic under <code>src/</code> from
                presentation pages under <code>pages/</code>:
            </p>
            <ul>
                <li><strong>Configuration (<code>src/config.py</code>):</strong> Switches seamlessly between <code>local</code> (SSD paths enabled) and <code>cloud</code> (upload-only lightweight mode).</li>
                <li><strong>Lazy Inventory (<code>src/data_inventory.py</code>):</strong> Recursively inspects image headers without loading the ~19 GB dataset into RAM and caches small thumbnails.</li>
                <li><strong>Image Processing (<code>src/image_processing.py</code>):</strong> Grayscale conversion, resizing, Gaussian/Median/NL-Means filtering, CLAHE, Canny/Sobel/Laplacian edges, and Binary/Adaptive/Otsu thresholding.</li>
                <li><strong>Texture &amp; Structure (<code>src/texture_analysis.py</code>):</strong> GLCM texture descriptors (contrast, dissimilarity, homogeneity, energy, correlation), contours, connected components, and edge orientation distributions.</li>
                <li><strong>Feature Pipeline (<code>src/feature_extraction.py</code>):</strong> Streams images one at a time to generate a clean 13-column CSV manifest.</li>
                <li><strong>Ensemble ML (<code>src/model_training.py</code>):</strong> Validates real label CSVs, enforces sample-level group splitting (<code>GroupShuffleSplit</code>), trains Random Forest, Extra Trees, Gradient Boosting, and optional XGBoost regressors with safe <code>log10</code> transforms.</li>
                <li><strong>Explainability (<code>src/explainability.py</code>):</strong> Uses SHAP <code>TreeExplainer</code> to produce global importance, summary plots, and plain-language local attribution explanations.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="cp-card">
            <h3>Dataset — {DEEPROCK_SR_NAME}</h3>
            <p>
                This project uses <strong>{DEEPROCK_SR_NAME}</strong> for rock image exploration and
                feature extraction. It contains 2D rock images and 3D volumes across multiple rock types,
                including coal.
            </p>
            <p>
                Official URL: <a href="{DEEPROCK_SR_URL}" target="_blank" style="color:{PALETTE['accent']};">{DEEPROCK_SR_URL}</a><br/>
                DOI: <a href="{DEEPROCK_SR_DOI}" target="_blank" style="color:{PALETTE['accent_secondary']};">{DEEPROCK_SR_DOI}</a>
            </p>
            <p>
                <strong>Important:</strong> DeepRock-SR does <em>not</em> contain matched measured
                permeability labels. A separate, experimentally measured core/sample permeability dataset
                linked by <code>sample_id</code> is required to train and validate supervised permeability
                regression models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with w_col:
    st.markdown('<div class="cp-card"><h3 style="text-align:center;">System Pipeline</h3>', unsafe_allow_html=True)
    render_workflow_diagram()
    st.markdown("</div>", unsafe_allow_html=True)

l1, l2 = st.columns(2)
with l1:
    st.markdown(
        """
        <div class="cp-card">
            <h3>Technologies Used</h3>
            <ul>
                <li><strong>Frontend &amp; App:</strong> Python, Streamlit multipage, custom HTML/CSS</li>
                <li><strong>Image Processing:</strong> OpenCV, NumPy, Pillow, scikit-image</li>
                <li><strong>Data &amp; ML:</strong> pandas, scikit-learn (RF, ET, GB), XGBoost (optional), joblib</li>
                <li><strong>Explainable AI:</strong> SHAP</li>
                <li><strong>Visualization:</strong> Plotly, Matplotlib</li>
                <li><strong>Deployment:</strong> GitHub &amp; Streamlit Community Cloud</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with l2:
    st.markdown(
        """
        <div class="cp-card">
            <h3>Scientific Limitations &amp; Future Scope</h3>
            <ul>
                <li><strong>No native permeability labels:</strong> DeepRock-SR supports image analysis only; supervised ML awaits matched lab permeability data.</li>
                <li><strong>2D vs 3D physics:</strong> Single 2D slices cannot capture full 3D pore-throat connectivity and tortuosity.</li>
                <li><strong>Research estimates only:</strong> Model outputs are not certified mine-safety or geotechnical engineering values.</li>
                <li><strong>Future Scope:</strong> Integrate 3D µCT pore-network volumes, pair with core-flood permeability datasets (e.g., Digital Rocks Portal), add calibrated segmentation, and evaluate deep CNN/ViT embeddings with spatial XAI.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

