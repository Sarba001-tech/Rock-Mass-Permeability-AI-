"""Page 7 — Model Performance & Evaluation Dashboard."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import get_config
from src.prediction import load_model_metadata
from src.ui import (
    init_page,
    render_empty_state,
    render_metric_card,
    render_page_header,
    render_scientific_notice,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)

init_page(page_title="Model Performance", page_icon="📊")
render_page_header(
    "Model Performance & Evaluation",
    "Verified evaluation metrics, group-aware validation details, residual diagnostics, and model comparison.",
)

cfg = get_config()

render_scientific_notice(
    "Only genuine evaluation metrics recorded during a validated training run are shown here. "
    "No dummy or fabricated accuracy, R², RMSE, or MAE numbers are ever displayed."
)

metadata = load_model_metadata(cfg.model_metadata_path)
if metadata is None:
    render_empty_state(
        "Model Not Trained Yet",
        "No model evaluation metadata was found at models/model_metadata.json. "
        "Supply valid measured sample-level permeability labels and train an ensemble model "
        "on the Permeability Prediction page to populate this dashboard.",
    )
    st.stop()

if metadata.get("is_synthetic_data"):
    st.error(
        "SYNTHETIC PIPELINE-TEST RUN: The metrics below come from synthetic test data and "
        "must NOT be reported as real coalfield permeability prediction performance."
    )

best = metadata.get("best_metrics", {})
log10_flag = bool(metadata.get("log10_transformed", False))
unit_space = "log10(m²)" if log10_flag else "m²"

# ---------------------------------------------------------------------------
# Summary KPI Cards
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("Best Model", str(metadata.get("model_name", "Unknown")), str(metadata.get("validation_strategy", "")))
with k2:
    r2_val = best.get("r2_model_space") if log10_flag else best.get("r2_physical")
    r2_str = f"{r2_val:.4f}" if r2_val is not None else "N/A"
    render_metric_card(f"R² ({unit_space})", r2_str, "Higher is better (max 1.0)")
with k3:
    rmse_val = best.get("rmse_model_space") if log10_flag else best.get("rmse_physical")
    rmse_str = f"{rmse_val:.4g}" if rmse_val is not None else "N/A"
    render_metric_card(f"RMSE ({unit_space})", rmse_str, f"Physical RMSE: {best.get('rmse_physical', 0):.3e} m²")
with k4:
    mae_val = best.get("mae_model_space") if log10_flag else best.get("mae_physical")
    mae_str = f"{mae_val:.4g}" if mae_val is not None else "N/A"
    render_metric_card(f"MAE ({unit_space})", mae_str, f"Physical MAE: {best.get('mae_physical', 0):.3e} m²")

st.markdown("### Training & Validation Configuration")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Train Rows / Samples", f"{metadata.get('train_rows', 0)} / {metadata.get('train_unique_samples', 0)}")
c2.metric("Test Rows / Samples", f"{metadata.get('test_rows', 0)} / {metadata.get('test_unique_samples', 0)}")
c3.metric("log10 Target Transform", "Enabled" if log10_flag else "Disabled")
c4.metric("Trained At (UTC)", str(metadata.get("trained_at_utc", ""))[:19].replace("T", " "))

# ---------------------------------------------------------------------------
# Model Comparison Table & Chart
# ---------------------------------------------------------------------------
comp_records = metadata.get("model_comparison", [])
if comp_records:
    st.markdown("### Ensemble Model Comparison")
    comp_df = pd.DataFrame(comp_records)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    metric_pick = st.selectbox(
        "Comparison metric",
        options=["rmse_model_space", "mae_model_space", "r2_model_space", "rmse_physical", "mae_physical"],
        index=0,
    )
    st.plotly_chart(plot_model_comparison(comp_df, metric_col=metric_pick), use_container_width=True)

# ---------------------------------------------------------------------------
# Actual vs Predicted & Residuals
# ---------------------------------------------------------------------------
preds = metadata.get("test_predictions", {})
if preds and preds.get("y_true_raw") and preds.get("y_pred_raw"):
    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(
            plot_actual_vs_predicted(
                preds["y_true_raw"],
                preds["y_pred_raw"],
                title=f"Actual vs Predicted — {metadata.get('model_name')}",
                unit_label="m²",
                log_scale=log10_flag,
            ),
            use_container_width=True,
        )
    with p2:
        res_vals = preds.get("residuals_model_space" if log10_flag else "residuals_raw", [])
        st.plotly_chart(
            plot_residuals(res_vals, unit_label=unit_space),
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------
fi_map = metadata.get("feature_importances", {})
if fi_map:
    st.plotly_chart(plot_feature_importance(fi_map), use_container_width=True)

# ---------------------------------------------------------------------------
# Export Report
# ---------------------------------------------------------------------------
st.download_button(
    "Download Evaluation Report (JSON)",
    data=json.dumps(metadata, indent=2).encode("utf-8"),
    file_name="model_evaluation_report.json",
    mime="application/json",
)

