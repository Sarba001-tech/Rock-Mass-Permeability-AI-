"""Safe model loading, feature-schema validation, and permeability inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from src.config import DEFAULT_METADATA_FILENAME, DEFAULT_MODEL_FILENAME


def load_model_bundle(model_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Load a serialized CoalPerm AI model bundle if present and valid."""
    p = Path(model_path)
    if not p.is_file():
        return None
    try:
        obj = joblib.load(p)
        if isinstance(obj, dict) and "model" in obj and "feature_columns" in obj:
            return obj
        return None
    except Exception:
        return None


def load_model_metadata(metadata_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Load saved evaluation metadata JSON if available."""
    p = Path(metadata_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def predict_from_features(
    bundle: Dict[str, Any],
    features: Union[Dict[str, Any], pd.DataFrame],
) -> Dict[str, Any]:
    """Run permeability prediction for one feature dict or a DataFrame of samples.

    Correctly inverts ``log10`` transformation when the trained bundle used
    log-space regression.
    """
    model = bundle["model"]
    feature_columns: List[str] = list(bundle["feature_columns"])
    log10_transformed = bool(bundle.get("log10_transformed", False))

    if isinstance(features, dict):
        df = pd.DataFrame([features])
    else:
        df = features.copy()

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input features missing required column(s): {', '.join(missing)}")

    X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        bad_cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing values in feature column(s): {', '.join(bad_cols)}")

    raw_pred = np.asarray(model.predict(X.to_numpy(dtype=np.float64)), dtype=np.float64)
    if log10_transformed:
        perm_m2 = np.power(10.0, raw_pred)
        log10_vals = raw_pred
    else:
        perm_m2 = raw_pred
        log10_vals = np.where(raw_pred > 0, np.log10(np.maximum(raw_pred, 1e-30)), np.nan)

    # Convert m² to millidarcy (1 m² ≈ 1.01325e15 mD) as an optional geoscience unit
    perm_md = perm_m2 * 1.01325e15

    return {
        "model_name": str(bundle.get("model_name", "Trained Ensemble Model")),
        "log10_transformed": log10_transformed,
        "is_synthetic_data": bool(bundle.get("is_synthetic_data", False)),
        "permeability_m2": perm_m2.tolist(),
        "permeability_md": perm_md.tolist(),
        "log10_permeability_m2": [None if np.isnan(v) else float(v) for v in log10_vals],
        "feature_columns": feature_columns,
    }


def check_deployed_artifacts(models_dir: Union[str, Path]) -> Tuple[bool, bool]:
    """Return ``(model_exists, metadata_exists)`` for a models directory."""
    mdir = Path(models_dir)
    return (
        (mdir / DEFAULT_MODEL_FILENAME).is_file(),
        (mdir / DEFAULT_METADATA_FILENAME).is_file(),
    )

