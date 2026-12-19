"""Dark-themed Plotly and Matplotlib visualizations for CoalPerm AI."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import PALETTE


def _base_layout(title: str = "", height: int = 360) -> Dict[str, object]:
    """Consistent dark navy scientific chart styling."""
    return dict(
        title=dict(text=title, font=dict(color=PALETTE["text"], size=15), x=0.02),
        paper_bgcolor=PALETTE["card"],
        plot_bgcolor=PALETTE["bg_secondary"],
        font=dict(color=PALETTE["text"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=48, b=46),
        xaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.28)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.28)"),
    )


def plot_intensity_histogram(gray: np.ndarray, title: str = "Grayscale Intensity Histogram") -> go.Figure:
    """Create a Plotly histogram of 8-bit grayscale pixel intensities."""
    hist, _ = np.histogram(gray.ravel(), bins=64, range=(0, 256))
    bin_centers = np.linspace(2, 254, 64)
    fig = go.Figure(
        data=[
            go.Bar(
                x=bin_centers,
                y=hist,
                marker=dict(color=PALETTE["accent"], opacity=0.88),
                hovertemplate="Intensity %{x:.0f}<br>Pixels: %{y:,}<extra></extra>",
                name="Pixels",
            )
        ]
    )
    layout = _base_layout(title=title, height=320)
    layout["xaxis"] = {**layout["xaxis"], "title": "Intensity (0–255)", "range": [0, 256]}  # type: ignore[arg-type]
    layout["yaxis"] = {**layout["yaxis"], "title": "Pixel Count"}  # type: ignore[arg-type]
    fig.update_layout(**layout, bargap=0.08)
    return fig


def plot_glcm_bars(glcm_features: Dict[str, float], title: str = "GLCM Texture Descriptors") -> go.Figure:
    """Bar chart comparing GLCM descriptors (note: contrast can exceed [0, 1])."""
    labels = [k.replace("glcm_", "").capitalize() for k in glcm_features.keys()]
    values = [float(v) for v in glcm_features.values()]
    colors = [
        PALETTE["accent"],
        PALETTE["accent_secondary"],
        "#60A5FA",
        "#06B6D4",
        "#818CF8",
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors[: len(labels)], line=dict(color=PALETTE["border"], width=1)),
                text=[f"{v:.3f}" for v in values],
                textposition="outside",
                textfont=dict(color=PALETTE["text"]),
                hovertemplate="%{x}: %{y:.5f}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(title=title, height=340)
    layout["yaxis"] = {**layout["yaxis"], "title": "Descriptor Value"}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def plot_orientation_polar(
    bin_centers_deg: Sequence[float],
    weights: Sequence[float],
    title: str = "Candidate Edge Orientation Distribution (0°–180°)",
) -> go.Figure:
    """Symmetrical rose/polar plot showing edge-tangent orientation distribution."""
    angles = list(bin_centers_deg)
    vals = list(weights)
    # Mirror to 180°–360° because undirected linear features are 180°-periodic
    angles_full = angles + [a + 180.0 for a in angles]
    vals_full = vals + vals

    fig = go.Figure(
        data=[
            go.Barpolar(
                r=vals_full,
                theta=angles_full,
                width=[180.0 / max(1, len(angles))] * len(angles_full),
                marker_color=PALETTE["accent_secondary"],
                marker_line_color=PALETTE["bg"],
                marker_line_width=1,
                opacity=0.82,
                hovertemplate="Angle: %{theta:.1f}°<br>Weight: %{r:.3f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color=PALETTE["text"], size=14), x=0.02),
        paper_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"], size=11),
        height=340,
        margin=dict(l=32, r=32, t=52, b=32),
        polar=dict(
            bgcolor=PALETTE["bg_secondary"],
            angularaxis=dict(
                gridcolor="rgba(148,163,184,0.2)",
                linecolor=PALETTE["border"],
                rotation=0,
                direction="counterclockwise",
            ),
            radialaxis=dict(
                gridcolor="rgba(148,163,184,0.2)",
                linecolor=PALETTE["border"],
                tickfont=dict(size=9, color=PALETTE["muted"]),
            ),
        ),
    )
    return fig


def plot_extension_distribution(ext_counts: Dict[str, int]) -> go.Figure:
    """Donut chart of image file extensions in the indexed manifest."""
    labels = [k.upper().lstrip(".") for k in ext_counts.keys()]
    values = list(ext_counts.values())
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(
                    colors=[
                        PALETTE["accent"],
                        PALETTE["accent_secondary"],
                        "#60A5FA",
                        "#818CF8",
                        "#22C55E",
                        "#F59E0B",
                    ]
                ),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,} files<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="File Extension Distribution", font=dict(color=PALETTE["text"], size=15), x=0.02),
        paper_bgcolor=PALETTE["card"],
        font=dict(color=PALETTE["text"]),
        height=320,
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", y=-0.1),
    )
    return fig


def plot_actual_vs_predicted(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    title: str = "Actual vs Predicted Permeability",
    unit_label: str = "m²",
    log_scale: bool = False,
) -> go.Figure:
    """Scatter plot of actual vs predicted values with 1:1 reference line."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    low = float(min(yt.min(), yp.min()))
    high = float(max(yt.max(), yp.max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yt,
            y=yp,
            mode="markers",
            name="Test Samples",
            marker=dict(color=PALETTE["accent"], size=9, opacity=0.85, line=dict(color=PALETTE["bg"], width=1)),
            hovertemplate=f"Actual: %{{x:.4g}} {unit_label}<br>Predicted: %{{y:.4g}} {unit_label}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="1:1 Ideal Line",
            line=dict(color=PALETTE["accent_secondary"], dash="dash", width=2),
        )
    )
    layout = _base_layout(title=title, height=380)
    axis_type = "log" if (log_scale and low > 0) else "linear"
    layout["xaxis"] = {**layout["xaxis"], "title": f"Actual ({unit_label})", "type": axis_type}  # type: ignore[arg-type]
    layout["yaxis"] = {**layout["yaxis"], "title": f"Predicted ({unit_label})", "type": axis_type}  # type: ignore[arg-type]
    fig.update_layout(**layout, legend=dict(orientation="h", y=1.08, x=0.02))
    return fig


def plot_residuals(
    residuals: Sequence[float],
    *,
    title: str = "Residual Distribution (Actual − Predicted)",
    unit_label: str = "m²",
) -> go.Figure:
    """Histogram of regression residuals."""
    res = np.asarray(residuals, dtype=np.float64)
    fig = go.Figure(
        data=[
            go.Histogram(
                x=res,
                nbinsx=min(25, max(6, len(res) // 2)),
                marker=dict(color=PALETTE["accent_secondary"], opacity=0.85, line=dict(color=PALETTE["bg"], width=1)),
                hovertemplate="Residual: %{x:.4g}<br>Count: %{y}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=PALETTE["warning"], line_width=2)
    layout = _base_layout(title=title, height=360)
    layout["xaxis"] = {**layout["xaxis"], "title": f"Residual ({unit_label})"}  # type: ignore[arg-type]
    layout["yaxis"] = {**layout["yaxis"], "title": "Frequency"}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def plot_feature_importance(
    importance_map: Dict[str, float],
    title: str = "Model Feature Importance",
) -> go.Figure:
    """Horizontal bar chart of ranked model feature importances."""
    items = sorted(importance_map.items(), key=lambda kv: kv[1], reverse=False)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=PALETTE["accent"], opacity=0.9),
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(title=title, height=max(320, 28 * len(labels) + 90))
    layout["xaxis"] = {**layout["xaxis"], "title": "Importance Score"}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def plot_model_comparison(comparison_df: pd.DataFrame, metric_col: str = "rmse_model_space") -> go.Figure:
    """Bar chart comparing ensemble regressors on a selected error metric."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=comparison_df["model_name"],
                y=comparison_df[metric_col],
                marker=dict(color=[PALETTE["accent_secondary"], PALETTE["accent"], "#60A5FA", "#818CF8"][: len(comparison_df)]),
                text=[f"{v:.4g}" for v in comparison_df[metric_col]],
                textposition="outside",
                textfont=dict(color=PALETTE["text"]),
            )
        ]
    )
    label_map = {
        "rmse_model_space": "RMSE (model space)",
        "mae_model_space": "MAE (model space)",
        "r2_model_space": "R² (model space)",
        "rmse_physical": "RMSE (m²)",
        "mae_physical": "MAE (m²)",
    }
    layout = _base_layout(title=f"Ensemble Model Comparison — {label_map.get(metric_col, metric_col)}", height=350)
    layout["yaxis"] = {**layout["yaxis"], "title": label_map.get(metric_col, metric_col)}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def plot_shap_bar(importance_df: pd.DataFrame, title: str = "Global SHAP Feature Importance (mean |SHAP|)") -> go.Figure:
    """Horizontal bar chart of mean absolute SHAP values."""
    df = importance_df.sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["mean_abs_shap"],
                y=df["label"],
                orientation="h",
                marker=dict(color=PALETTE["accent_secondary"], opacity=0.9),
                hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4g}<extra></extra>",
            )
        ]
    )
    layout = _base_layout(title=title, height=max(320, 30 * len(df) + 90))
    layout["xaxis"] = {**layout["xaxis"], "title": "Mean |SHAP Value|"}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def plot_shap_local_contributions(
    labels: Sequence[str],
    shap_values: Sequence[float],
    *,
    title: str = "Individual Prediction — Feature Contributions",
    unit_label: str = "model output space",
) -> go.Figure:
    """Diverging bar chart showing positive vs negative local SHAP contributions."""
    pairs = sorted(zip(labels, shap_values), key=lambda kv: abs(kv[1]), reverse=False)
    names = [p[0] for p in pairs]
    vals = [float(p[1]) for p in pairs]
    colors = [PALETTE["success"] if v >= 0 else PALETTE["error"] for v in vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker=dict(color=colors, opacity=0.88),
                text=[f"{v:+.3g}" for v in vals],
                textposition="outside",
                textfont=dict(color=PALETTE["text"]),
                hovertemplate="%{y}: %{x:+.4g}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_color=PALETTE["muted"], line_width=1.5)
    layout = _base_layout(title=title, height=max(340, 30 * len(names) + 90))
    layout["xaxis"] = {**layout["xaxis"], "title": f"SHAP Contribution ({unit_label})"}  # type: ignore[arg-type]
    fig.update_layout(**layout)
    return fig


def make_shap_beeswarm_figure(
    shap_values: np.ndarray,
    X_df: pd.DataFrame,
    max_display: int = 12,
) -> plt.Figure:
    """Render a dark-themed SHAP beeswarm summary plot using Matplotlib."""
    import shap

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(8.2, max(4.2, min(len(X_df.columns), max_display) * 0.45 + 1.2)))
    fig.patch.set_facecolor(PALETTE["card"])
    shap.summary_plot(
        shap_values,
        X_df,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    ax = plt.gca()
    ax.set_facecolor(PALETTE["bg_secondary"])
    ax.tick_params(colors=PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    plt.title("SHAP Summary Plot (Feature Impact Distribution)", color=PALETTE["text"], fontsize=12, pad=12)
    plt.tight_layout()
    return fig

