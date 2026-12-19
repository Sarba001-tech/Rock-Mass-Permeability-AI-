"""SHAP-based Explainable AI (XAI) utilities for trained tree ensemble models.

Only runs when a real trained model bundle is loaded. Never fabricates SHAP
values or feature attributions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import shap

    SHAP_AVAILABLE = True
except Exception:
    shap = None  # type: ignore[assignment]
    SHAP_AVAILABLE = False


FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "mean_intensity": "Mean grayscale intensity",
    "std_intensity": "Intensity standard deviation",
    "min_intensity": "Minimum grayscale intensity",
    "max_intensity": "Maximum grayscale intensity",
    "dark_pixel_fraction": "Dark pixel fraction",
    "edge_density": "Edge density",
    "glcm_contrast": "GLCM contrast",
    "glcm_dissimilarity": "GLCM dissimilarity",
    "glcm_homogeneity": "GLCM homogeneity",
    "glcm_energy": "GLCM energy",
    "glcm_correlation": "GLCM correlation",
}


def compute_shap_explanation(
    bundle: Dict[str, Any],
    X_explain: pd.DataFrame,
    *,
    background_X: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute real SHAP attributions using TreeExplainer when compatible.

    Falls back to a clear error message if ``shap`` is unavailable or if the
    model estimator is incompatible with TreeExplainer.
    """
    if not SHAP_AVAILABLE or shap is None:
        raise RuntimeError("The 'shap' library is not installed in this environment.")

    model = bundle["model"]
    feature_columns: List[str] = list(bundle["feature_columns"])
    missing = [c for c in feature_columns if c not in X_explain.columns]
    if missing:
        raise ValueError(f"Missing required feature columns for SHAP: {', '.join(missing)}")

    X_df = X_explain[feature_columns].apply(pd.to_numeric, errors="coerce")
    if X_df.isna().any().any():
        raise ValueError("Input features for SHAP contain missing or non-numeric values.")

    X_mat = X_df.to_numpy(dtype=np.float64)
    bg = background_X if background_X is not None else bundle.get("background_X")

    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_mat)
        expected_val = explainer.expected_value
    except Exception:
        if bg is not None and len(bg) > 0:
            bg_sample = np.asarray(bg[:50], dtype=np.float64)
            explainer = shap.Explainer(model.predict, bg_sample)
            exp = explainer(X_mat)
            shap_vals = exp.values
            expected_val = exp.base_values
        else:
            raise

    shap_arr = np.asarray(shap_vals, dtype=np.float64)
    if shap_arr.ndim == 1:
        shap_arr = shap_arr.reshape(1, -1)

    if isinstance(expected_val, (list, np.ndarray)):
        base_value = float(np.asarray(expected_val).ravel()[0])
    else:
        base_value = float(expected_val)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "label": [FEATURE_HUMAN_LABELS.get(c, c) for c in feature_columns],
                "mean_abs_shap": mean_abs,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "shap_values": shap_arr,
        "base_value": base_value,
        "feature_columns": feature_columns,
        "X_df": X_df.reset_index(drop=True),
        "importance_df": importance_df,
        "log10_transformed": bool(bundle.get("log10_transformed", False)),
    }


def generate_local_narrative(
    feature_columns: List[str],
    row_shap_values: np.ndarray,
    log10_transformed: bool = False,
    top_k: int = 5,
) -> List[str]:
    """Translate local SHAP values into clear, scientifically careful explanations."""
    pairs = list(zip(feature_columns, np.asarray(row_shap_values, dtype=np.float64).ravel()))
    pairs.sort(key=lambda item: abs(item[1]), reverse=True)

    unit_note = "log10(permeability_m2)" if log10_transformed else "permeability_m2"
    statements: List[str] = []
    for feat, val in pairs[:top_k]:
        human = FEATURE_HUMAN_LABELS.get(feat, feat)
        direction = "positively" if val >= 0 else "negatively"
        if abs(val) < 1e-12:
            statements.append(f"**{human}** had a negligible contribution to this model output.")
        else:
            statements.append(
                f"**{human}** contributed **{direction}** ({val:+.4g} in {unit_note} space) to this model output."
            )
    return statements

