"""Page 6 — Explainable AI (SHAP Feature Attributions)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import STREAMLIT_UPLOAD_TYPES, get_config
from src.explainability import (
    FEATURE_HUMAN_LABELS,
    SHAP_AVAILABLE,
    compute_shap_explanation,
    generate_local_narrative,
)
from src.feature_extraction import extract_features_from_bytes
from src.image_processing import ImageLoadError
from src.prediction import load_model_bundle
from src.ui import (
    init_page,
    render_empty_state,
    render_page_header,
    render_scientific_notice,
)
from src.visualization import (
    make_shap_beeswarm_figure,
    plot_shap_bar,
    plot_shap_local_contributions,
)

init_page(page_title="Explainable AI", page_icon="🧠")
render_page_header(
    "Explainable AI (SHAP)",
    "Global feature importance, SHAP summary distributions, and individual prediction explanations.",
)

cfg = get_config()

render_scientific_notice(
    "SHAP values explain how the trained statistical model combines image-derived descriptors "
    "to produce an output. They represent model-attribution behaviour, NOT physical causation "
    "inside a coal seam."
)

if not cfg.model_path.is_file():
    render_empty_state(
        "Explainability Unavailable",
        "Explainability is unavailable until a valid supervised model has been trained.",
    )
    st.stop()

bundle = load_model_bundle(cfg.model_path)
if bundle is None:
    render_empty_state(
        "Explainability Unavailable",
        "Explainability is unavailable because the serialized model bundle could not be loaded cleanly.",
    )
    st.stop()

if not SHAP_AVAILABLE:
    st.error("The optional `shap` package is not installed in this Python environment.")
    st.stop()

if bundle.get("is_synthetic_data"):
    st.error(
        "WARNING: This model was trained on SYNTHETIC pipeline-test data. "
        "SHAP attributions below reflect synthetic testing only."
    )

feat_cols = list(bundle["feature_columns"])
log10_flag = bool(bundle.get("log10_transformed", False))
unit_lbl = "log10(m²)" if log10_flag else "m²"

st.success(f"Loaded model for SHAP explanation: **{bundle.get('model_name')}**")

# ---------------------------------------------------------------------------
# A. Global SHAP Analysis (using saved reference matrix from training)
# ---------------------------------------------------------------------------
st.markdown("### A. Global SHAP Feature Importance & Summary")
bg_X = bundle.get("background_X")
if bg_X is not None and len(bg_X) > 0:
    X_bg_df = pd.DataFrame(bg_X, columns=feat_cols)
    if st.button("Compute Global SHAP Summary", type="primary"):
        with st.spinner("Running SHAP TreeExplainer..."):
            try:
                exp = compute_shap_explanation(bundle, X_bg_df)
                st.plotly_chart(plot_shap_bar(exp["importance_df"]), use_container_width=True)
                fig = make_shap_beeswarm_figure(exp["shap_values"], exp["X_df"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            except Exception as exc:
                st.error(f"Could not compute global SHAP explanation: {exc}")
else:
    st.info("No background reference samples were stored inside the model bundle.")

st.markdown("---")

# ---------------------------------------------------------------------------
# B. Local Explanation for an Individual Prediction
# ---------------------------------------------------------------------------
st.markdown("### B. Explain an Individual Prediction")
img_up = st.file_uploader(
    "Upload a rock/coal image to explain its model output",
    type=STREAMLIT_UPLOAD_TYPES,
)
if img_up is not None and st.button("Explain Uploaded Image"):
    try:
        img_up.seek(0)
        feats = extract_features_from_bytes(img_up.read(), filename=img_up.name)
        row_df = pd.DataFrame([{c: feats[c] for c in feat_cols}])
        with st.spinner("Computing local SHAP contributions..."):
            local_exp = compute_shap_explanation(bundle, row_df)
        shap_row = local_exp["shap_values"][0]
        human_labels = [FEATURE_HUMAN_LABELS.get(c, c) for c in feat_cols]

        st.plotly_chart(
            plot_shap_local_contributions(
                human_labels,
                shap_row,
                title=f"Local SHAP Contributions — {img_up.name}",
                unit_label=unit_lbl,
            ),
            use_container_width=True,
        )

        st.markdown("#### Plain-Language Contribution Summary")
        for sentence in generate_local_narrative(feat_cols, shap_row, log10_transformed=log10_flag, top_k=5):
            st.markdown(f"- {sentence}")
    except (ImageLoadError, ValueError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Failed to compute local SHAP explanation: {exc}")

