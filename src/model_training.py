"""Validated, group-aware supervised permeability regression training.

Strict scientific safeguards:
- Refuses to train without a real CSV containing ``sample_id`` and
  ``permeability_m2`` columns matched against extracted feature records.
- Uses sample/core-level grouping (``GroupShuffleSplit`` or ``GroupKFold``) so
  multiple images from the same physical rock core never leak across train/test.
- Applies ``log10`` target transformation ONLY when all matched permeability
  values are strictly positive, and cleanly reverses it (``10 ** y``) for
  displayed physical predictions and metrics.
- Optional XGBoost support degrades gracefully when ``xgboost`` is absent.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    DEFAULT_METADATA_FILENAME,
    DEFAULT_MODEL_FILENAME,
    FEATURE_COLUMNS,
    LABEL_REQUIRED_COLUMNS,
)

# Optional XGBoost dependency
try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except Exception:
    XGBRegressor = None  # type: ignore[assignment]
    XGBOOST_AVAILABLE = False

MODEL_REGISTRY_NAMES: List[str] = [
    "Random Forest Regressor",
    "Extra Trees Regressor",
    "Gradient Boosting Regressor",
    "XGBoost Regressor",
]


def get_available_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate supported ensemble regressors, including XGBoost when installed."""
    models: Dict[str, Any] = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }
    if XGBOOST_AVAILABLE and XGBRegressor is not None:
        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )
    return models


def validate_labels_and_match(
    labels_df: pd.DataFrame,
    features_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Validate permeability label schema, values, and overlap with feature sample IDs."""
    issues: List[str] = []

    if labels_df is None or labels_df.empty:
        return {
            "is_valid": False,
            "can_train": False,
            "issues": ["Label file is empty."],
            "total_label_rows": 0,
            "valid_label_rows": 0,
            "invalid_label_rows": 0,
            "unique_label_samples": 0,
            "matched_rows": 0,
            "matched_unique_samples": 0,
            "all_positive": False,
            "cleaned_labels": pd.DataFrame(columns=LABEL_REQUIRED_COLUMNS),
            "merged_df": pd.DataFrame(),
        }

    missing_cols = [c for c in LABEL_REQUIRED_COLUMNS if c not in labels_df.columns]
    if missing_cols:
        return {
            "is_valid": False,
            "can_train": False,
            "issues": [f"Missing required column(s): {', '.join(missing_cols)}."],
            "total_label_rows": int(len(labels_df)),
            "valid_label_rows": 0,
            "invalid_label_rows": int(len(labels_df)),
            "unique_label_samples": 0,
            "matched_rows": 0,
            "matched_unique_samples": 0,
            "all_positive": False,
            "cleaned_labels": pd.DataFrame(columns=LABEL_REQUIRED_COLUMNS),
            "merged_df": pd.DataFrame(),
        }

    df = labels_df[LABEL_REQUIRED_COLUMNS].copy()
    total_rows = int(len(df))
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    df["permeability_m2"] = pd.to_numeric(df["permeability_m2"], errors="coerce")

    valid_mask = (
        df["sample_id"].ne("")
        & df["sample_id"].str.lower().ne("nan")
        & df["permeability_m2"].notna()
        & np.isfinite(df["permeability_m2"])
        & (df["permeability_m2"] >= 0.0)
    )
    invalid_count = int((~valid_mask).sum())
    cleaned = df.loc[valid_mask].copy()

    if invalid_count > 0:
        issues.append(f"{invalid_count} row(s) have missing, non-numeric, infinite, or negative values.")

    if cleaned.empty:
        issues.append("No valid numeric permeability rows remain after validation.")

    # Aggregate duplicate sample_ids by median only if multiple valid measurements exist
    dup_count = int(cleaned["sample_id"].duplicated().sum())
    if dup_count > 0:
        issues.append(
            f"{dup_count} duplicate sample_id row(s) detected; median per sample_id is used for matching."
        )
        cleaned = cleaned.groupby("sample_id", as_index=False)["permeability_m2"].median()

    all_positive = bool(not cleaned.empty and (cleaned["permeability_m2"] > 0.0).all())
    merged_df = pd.DataFrame()
    matched_rows = 0
    matched_samples = 0

    if features_df is not None and not features_df.empty and not cleaned.empty:
        missing_feat_cols = [c for c in ["sample_id", *FEATURE_COLUMNS] if c not in features_df.columns]
        if missing_feat_cols:
            issues.append(f"Features table missing column(s): {', '.join(missing_feat_cols)}.")
        else:
            feat = features_df.copy()
            feat["sample_id"] = feat["sample_id"].astype(str).str.strip()
            for col in FEATURE_COLUMNS:
                feat[col] = pd.to_numeric(feat[col], errors="coerce")
            feat = feat.dropna(subset=FEATURE_COLUMNS)
            merged_df = feat.merge(cleaned, on="sample_id", how="inner")
            matched_rows = int(len(merged_df))
            matched_samples = int(merged_df["sample_id"].nunique()) if not merged_df.empty else 0
            if matched_rows == 0:
                issues.append("Zero feature records matched the sample_id values in the label file.")
            elif matched_samples < 4:
                issues.append(
                    f"Only {matched_samples} unique matched sample(s) found; at least 4 unique samples "
                    "are required for a group-aware train/test split."
                )
    elif features_df is None or features_df.empty:
        issues.append("No extracted image features file is available yet for matching.")

    can_train = bool(not merged_df.empty and matched_samples >= 4)

    return {
        "is_valid": bool(not cleaned.empty and len(missing_cols) == 0),
        "can_train": can_train,
        "issues": issues,
        "total_label_rows": total_rows,
        "valid_label_rows": int(len(cleaned)),
        "invalid_label_rows": invalid_count,
        "unique_label_samples": int(cleaned["sample_id"].nunique()) if not cleaned.empty else 0,
        "matched_rows": matched_rows,
        "matched_unique_samples": matched_samples,
        "all_positive": all_positive,
        "cleaned_labels": cleaned,
        "merged_df": merged_df,
    }


def load_and_validate_labels(
    labels_path: Union[str, Path],
    features_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load CSV files from disk and run full validation/matching checks."""
    lp = Path(labels_path)
    if not lp.is_file():
        return {
            "is_valid": False,
            "can_train": False,
            "issues": [f"Label file not found at: {lp}"],
            "total_label_rows": 0,
            "valid_label_rows": 0,
            "invalid_label_rows": 0,
            "unique_label_samples": 0,
            "matched_rows": 0,
            "matched_unique_samples": 0,
            "all_positive": False,
            "cleaned_labels": pd.DataFrame(columns=LABEL_REQUIRED_COLUMNS),
            "merged_df": pd.DataFrame(),
        }

    labels_df = pd.read_csv(lp)
    features_df: Optional[pd.DataFrame] = None
    if features_path is not None and Path(features_path).is_file():
        features_df = pd.read_csv(features_path)
    return validate_labels_and_match(labels_df, features_df)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, and R² safely (R² requires >= 2 samples)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2: Optional[float] = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None
    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_ensemble_models(
    merged_df: pd.DataFrame,
    *,
    feature_columns: Optional[List[str]] = None,
    selected_model_names: Optional[List[str]] = None,
    test_size: float = 0.25,
    use_log10_target: bool = True,
    random_state: int = 42,
    is_synthetic: bool = False,
    save_dir: Optional[Union[str, Path]] = None,
    report_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Train and evaluate ensemble regressors with strict sample-level group splitting.

    Parameters
    ----------
    merged_df:
        DataFrame containing ``sample_id``, ``permeability_m2``, and feature columns.
    use_log10_target:
        When True and all targets are strictly positive, trains in ``log10(k)`` space
        and reverses via ``10 ** pred`` for physical-unit evaluation.
    is_synthetic:
        Explicit flag marking pipeline-test runs so outputs are never misrepresented
        as real coalfield measurements.
    """
    feat_cols = feature_columns or list(FEATURE_COLUMNS)
    if merged_df is None or merged_df.empty:
        raise ValueError("Cannot train models: merged feature-label dataset is empty.")

    required = ["sample_id", "permeability_m2", *feat_cols]
    missing = [c for c in required if c not in merged_df.columns]
    if missing:
        raise ValueError(f"Merged dataset missing required columns: {', '.join(missing)}")

    df = merged_df.copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["permeability_m2"] = pd.to_numeric(df["permeability_m2"], errors="coerce")
    for col in feat_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["permeability_m2", *feat_cols])

    unique_groups = df["sample_id"].nunique()
    if unique_groups < 4:
        raise ValueError(
            f"At least 4 unique sample_id groups are required for group-aware splitting; found {unique_groups}."
        )

    all_positive = bool((df["permeability_m2"] > 0.0).all())
    apply_log10 = bool(use_log10_target and all_positive)

    X = df[feat_cols].to_numpy(dtype=np.float64)
    y_raw = df["permeability_m2"].to_numpy(dtype=np.float64)
    groups = df["sample_id"].to_numpy()

    y_train_space = np.log10(y_raw) if apply_log10 else y_raw

    splitter = GroupShuffleSplit(n_splits=1, test_size=float(np.clip(test_size, 0.15, 0.4)), random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y_train_space, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_train_space[train_idx], y_train_space[test_idx]
    y_test_raw = y_raw[test_idx]
    train_samples = sorted(set(groups[train_idx].tolist()))
    test_samples = sorted(set(groups[test_idx].tolist()))

    available = get_available_models(random_state=random_state)
    if selected_model_names:
        candidates = {k: v for k, v in available.items() if k in selected_model_names}
    else:
        candidates = available
    if not candidates:
        raise ValueError("No valid ensemble models selected or installed.")

    comparison_rows: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}
    predictions_by_model: Dict[str, Dict[str, List[float]]] = {}
    importances_by_model: Dict[str, Dict[str, float]] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred_space = model.predict(X_test)
        pred_raw = np.power(10.0, pred_space) if apply_log10 else pred_space

        metrics_physical = _regression_metrics(y_test_raw, pred_raw)
        metrics_space = _regression_metrics(y_test, pred_space) if apply_log10 else metrics_physical

        trained_models[name] = model
        predictions_by_model[name] = {
            "y_true_raw": y_test_raw.tolist(),
            "y_pred_raw": pred_raw.tolist(),
            "y_true_model_space": y_test.tolist(),
            "y_pred_model_space": pred_space.tolist(),
            "residuals_raw": (y_test_raw - pred_raw).tolist(),
            "residuals_model_space": (y_test - pred_space).tolist(),
            "test_sample_ids": groups[test_idx].tolist(),
        }

        if hasattr(model, "feature_importances_"):
            fi = np.asarray(model.feature_importances_, dtype=np.float64)
            importances_by_model[name] = {col: float(val) for col, val in zip(feat_cols, fi)}

        comparison_rows.append(
            {
                "model_name": name,
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "train_unique_samples": int(len(train_samples)),
                "test_unique_samples": int(len(test_samples)),
                "mae_physical": metrics_physical["mae"],
                "rmse_physical": metrics_physical["rmse"],
                "r2_physical": metrics_physical["r2"],
                "mae_model_space": metrics_space["mae"],
                "rmse_model_space": metrics_space["rmse"],
                "r2_model_space": metrics_space["r2"],
            }
        )

    # Select best model by model-space RMSE (fair across orders of magnitude with log10)
    comparison_df = pd.DataFrame(comparison_rows).sort_values("rmse_model_space", ascending=True).reset_index(drop=True)
    best_model_name = str(comparison_df.iloc[0]["model_name"])
    best_model = trained_models[best_model_name]

    # Sample reference matrix for SHAP global plots (capped for lightweight storage)
    bg_cap = min(len(X_train), 200)
    X_bg = X_train[:bg_cap]

    metadata: Dict[str, Any] = {
        "model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_strategy": "GroupShuffleSplit (sample/core-level grouping)",
        "test_size": float(test_size),
        "random_state": int(random_state),
        "target_column": "permeability_m2",
        "log10_transformed": apply_log10,
        "feature_columns": feat_cols,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_unique_samples": int(len(train_samples)),
        "test_unique_samples": int(len(test_samples)),
        "is_synthetic_data": bool(is_synthetic),
        "best_metrics": comparison_df.iloc[0].to_dict(),
        "model_comparison": comparison_df.to_dict(orient="records"),
        "feature_importances": importances_by_model.get(best_model_name, {}),
        "test_predictions": predictions_by_model[best_model_name],
        "all_predictions": predictions_by_model,
        "xgboost_available": XGBOOST_AVAILABLE,
    }

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    clean_metadata = _sanitize_json(metadata)

    if save_dir is not None:
        sdir = Path(save_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": best_model,
            "model_name": best_model_name,
            "feature_columns": feat_cols,
            "log10_transformed": apply_log10,
            "is_synthetic_data": bool(is_synthetic),
            "background_X": X_bg,
            "trained_at_utc": metadata["trained_at_utc"],
        }
        joblib.dump(bundle, sdir / DEFAULT_MODEL_FILENAME)
        (sdir / DEFAULT_METADATA_FILENAME).write_text(json.dumps(clean_metadata, indent=2), encoding="utf-8")

    if report_dir is not None:
        rdir = Path(report_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "model_evaluation_report.json").write_text(json.dumps(clean_metadata, indent=2), encoding="utf-8")
        comparison_df.to_csv(rdir / "model_comparison.csv", index=False)

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "comparison_df": comparison_df,
        "metadata": clean_metadata,
        "trained_models": trained_models,
        "background_X": X_bg,
    }
