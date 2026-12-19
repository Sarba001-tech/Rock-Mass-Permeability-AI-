"""Configuration management for CoalPerm AI.

Supports two operating modes via ``COALPERM_ENV``:
- ``local``: Windows/desktop workstation mode with access to ``D:\\CoalPermAI_Data``
  for dataset indexing, batch feature extraction, supervised training, and reporting.
- ``cloud``: Lightweight Streamlit Community Cloud mode. Never attempts to access
  the local Windows SSD and focuses on single-image analysis and optional inference
  from a small deployed model inside ``models/``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Repository paths (relative to repo root — safe in both local and cloud modes)
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = REPO_ROOT / "models"
REPORTS_DIR: Path = REPO_ROOT / "reports"
ASSETS_DIR: Path = REPO_ROOT / "assets"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"

# Default deployed artifact filenames inside MODELS_DIR
DEFAULT_MODEL_FILENAME: str = "best_model.joblib"
DEFAULT_METADATA_FILENAME: str = "model_metadata.json"

# ---------------------------------------------------------------------------
# Dataset & scientific constants
# ---------------------------------------------------------------------------
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
STREAMLIT_UPLOAD_TYPES: List[str] = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]

DEEPROCK_SR_URL: str = "https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-215"
DEEPROCK_SR_DOI: str = "https://doi.org/10.17612/s3m9-e024"
DEEPROCK_SR_NAME: str = "DeepRock-SR"

MANIFEST_COLUMNS: List[str] = [
    "image_path",
    "filename",
    "extension",
    "width",
    "height",
    "file_size_bytes",
    "sample_id",
    "processing_status",
]

FEATURE_COLUMNS: List[str] = [
    "mean_intensity",
    "std_intensity",
    "min_intensity",
    "max_intensity",
    "dark_pixel_fraction",
    "edge_density",
    "glcm_contrast",
    "glcm_dissimilarity",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]

FEATURE_CSV_COLUMNS: List[str] = ["sample_id", "image_name", *FEATURE_COLUMNS]

LABEL_REQUIRED_COLUMNS: List[str] = ["sample_id", "permeability_m2"]

# Color palette (mirrors .streamlit/config.toml and custom CSS)
PALETTE: Dict[str, str] = {
    "bg": "#0B1120",
    "bg_secondary": "#111C2E",
    "card": "#172338",
    "border": "#24344D",
    "accent": "#38BDF8",
    "accent_secondary": "#22D3EE",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "error": "#EF4444",
}

DEFAULT_LOCAL_DATA_DIR: str = r"D:\CoalPermAI_Data"
DEFAULT_MAX_PREVIEW_DIM: int = 1280


def _load_dotenv_file(env_path: Path) -> None:
    """Parse a simple KEY=VALUE ``.env`` file without external dependencies.

    Existing environment variables take precedence so shell/cloud settings
    always override local defaults.
    """
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        # Never crash startup because of an unreadable optional .env file.
        pass


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read an optional Streamlit secret when running inside Streamlit."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            return str(val) if val is not None else None
    except Exception:
        return None
    return None


def _get_setting(key: str, default: str) -> str:
    """Resolve configuration value from env -> .env -> st.secrets -> default."""
    if key in os.environ and os.environ[key].strip() != "":
        return os.environ[key].strip()
    secret_val = _read_streamlit_secret(key)
    if secret_val is not None and secret_val.strip() != "":
        return secret_val.strip()
    return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for CoalPerm AI."""

    env: str
    data_dir: Optional[Path]
    raw_dir: Optional[Path]
    processed_dir: Optional[Path]
    thumbnails_dir: Optional[Path]
    labels_dir: Optional[Path]
    local_reports_dir: Optional[Path]
    manifest_path: Optional[Path]
    features_path: Optional[Path]
    labels_path: Optional[Path]
    models_dir: Path
    repo_reports_dir: Path
    max_preview_dim: int

    @property
    def is_local(self) -> bool:
        """True when running in local workstation mode."""
        return self.env == "local"

    @property
    def is_cloud(self) -> bool:
        """True when running in Streamlit Community Cloud / lightweight mode."""
        return self.env == "cloud"

    @property
    def mode_label(self) -> str:
        """Human-readable label for the current operating mode."""
        return "Local Mode" if self.is_local else "Cloud Mode"

    @property
    def model_path(self) -> Path:
        """Path to the serialized best model inside the repository."""
        return self.models_dir / DEFAULT_MODEL_FILENAME

    @property
    def model_metadata_path(self) -> Path:
        """Path to the model evaluation metadata JSON."""
        return self.models_dir / DEFAULT_METADATA_FILENAME


def get_config(force_reload: bool = False) -> AppConfig:
    """Return the resolved ``AppConfig`` for the current process.

    Reading ``.env`` is performed safely only when loading configuration.
    Invalid ``COALPERM_ENV`` values safely fall back to ``cloud`` to avoid
    accidental local filesystem access on public deployments.
    """
    _ = force_reload  # Kept for explicit caller clarity; config resolves cheaply.
    _load_dotenv_file(REPO_ROOT / ".env")

    raw_env = _get_setting("COALPERM_ENV", "local").lower()
    env = raw_env if raw_env in ("local", "cloud") else "cloud"

    try:
        max_preview = int(_get_setting("COALPERM_MAX_PREVIEW_DIM", str(DEFAULT_MAX_PREVIEW_DIM)))
        max_preview = max(256, min(max_preview, 4096))
    except ValueError:
        max_preview = DEFAULT_MAX_PREVIEW_DIM

    if env == "local":
        data_root = Path(_get_setting("COALPERM_DATA_DIR", DEFAULT_LOCAL_DATA_DIR))
        raw_override = _get_setting("COALPERM_RAW_DIR", "")
        raw_dir = Path(raw_override) if raw_override else (data_root / DEEPROCK_SR_NAME)
        processed_dir = data_root / "processed"
        thumbnails_dir = processed_dir / "thumbnails"
        labels_dir = data_root / "labels"
        local_reports_dir = data_root / "reports"
        return AppConfig(
            env=env,
            data_dir=data_root,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            thumbnails_dir=thumbnails_dir,
            labels_dir=labels_dir,
            local_reports_dir=local_reports_dir,
            manifest_path=processed_dir / "manifest.csv",
            features_path=processed_dir / "features.csv",
            labels_path=labels_dir / "permeability_labels.csv",
            models_dir=MODELS_DIR,
            repo_reports_dir=REPORTS_DIR,
            max_preview_dim=max_preview,
        )

    # Cloud mode: strictly disable local SSD paths
    return AppConfig(
        env=env,
        data_dir=None,
        raw_dir=None,
        processed_dir=None,
        thumbnails_dir=None,
        labels_dir=None,
        local_reports_dir=None,
        manifest_path=None,
        features_path=None,
        labels_path=None,
        models_dir=MODELS_DIR,
        repo_reports_dir=REPORTS_DIR,
        max_preview_dim=max_preview,
    )


def ensure_local_directories(cfg: Optional[AppConfig] = None) -> List[Path]:
    """Create expected local data directories only in local mode.

    Returns the list of created/verified directories. Raises ``RuntimeError``
    if called in cloud mode.
    """
    cfg = cfg or get_config()
    if not cfg.is_local:
        raise RuntimeError("Local data directories cannot be created in cloud mode.")
    targets = [
        cfg.data_dir,
        cfg.raw_dir,
        cfg.processed_dir,
        cfg.thumbnails_dir,
        cfg.labels_dir,
        cfg.local_reports_dir,
    ]
    created: List[Path] = []
    for path in targets:
        if path is not None:
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


def get_system_status(cfg: Optional[AppConfig] = None) -> Dict[str, object]:
    """Collect real, non-fabricated system status metrics for dashboards."""
    import json

    import pandas as pd

    cfg = cfg or get_config()

    indexed_count = 0
    manifest_exists = False
    if cfg.is_local and cfg.manifest_path and cfg.manifest_path.is_file():
        manifest_exists = True
        try:
            # Lightweight line count avoids loading huge manifests unnecessarily
            with cfg.manifest_path.open("r", encoding="utf-8", errors="replace") as f:
                indexed_count = max(0, sum(1 for _ in f) - 1)
        except OSError:
            indexed_count = 0

    processed_count = 0
    features_exists = False
    feature_col_count = 0
    if cfg.is_local and cfg.features_path and cfg.features_path.is_file():
        features_exists = True
        try:
            df_head = pd.read_csv(cfg.features_path, nrows=5)
            feature_col_count = len([c for c in FEATURE_COLUMNS if c in df_head.columns])
            with cfg.features_path.open("r", encoding="utf-8", errors="replace") as f:
                processed_count = max(0, sum(1 for _ in f) - 1)
        except Exception:
            processed_count = 0
            feature_col_count = 0

    labels_exists = bool(cfg.is_local and cfg.labels_path and cfg.labels_path.is_file())
    raw_dir_exists = bool(cfg.is_local and cfg.raw_dir and cfg.raw_dir.is_dir())

    model_exists = cfg.model_path.is_file()
    metadata_exists = cfg.model_metadata_path.is_file()
    active_model_name: Optional[str] = None
    if metadata_exists:
        try:
            meta = json.loads(cfg.model_metadata_path.read_text(encoding="utf-8"))
            active_model_name = meta.get("model_name")
        except Exception:
            active_model_name = None

    return {
        "mode": cfg.env,
        "mode_label": cfg.mode_label,
        "is_local": cfg.is_local,
        "raw_dir_exists": raw_dir_exists,
        "manifest_exists": manifest_exists,
        "indexed_images": indexed_count,
        "features_exists": features_exists,
        "processed_images": processed_count,
        "extracted_feature_count": feature_col_count,
        "canonical_feature_count": len(FEATURE_COLUMNS),
        "labels_exists": labels_exists,
        "model_exists": model_exists,
        "metadata_exists": metadata_exists,
        "active_model_name": active_model_name,
    }

