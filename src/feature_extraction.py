"""Automated single-image and streaming batch feature extraction.

Produces the canonical 13-column feature schema required by CoalPerm AI:
    sample_id, image_name, mean_intensity, std_intensity, min_intensity,
    max_intensity, dark_pixel_fraction, edge_density, glcm_contrast,
    glcm_dissimilarity, glcm_homogeneity, glcm_energy, glcm_correlation

Batch processing reads images strictly one at a time so the ~19 GB DeepRock-SR
dataset never needs to be held in RAM.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.config import FEATURE_CSV_COLUMNS
from src.image_processing import (
    ImageLoadError,
    compute_basic_stats,
    detect_edges,
    load_image_from_bytes,
    load_image_from_path,
    resize_max_dim,
    to_grayscale,
)
from src.texture_analysis import compute_glcm_features


def infer_sample_id(image_path: Union[str, Path]) -> str:
    """Infer a sample/core identifier from a file path or filename.

    Priority:
    1. Explicit ``CORE_xxx`` or ``SAMPLE_xxx`` pattern in path/name.
    2. Parent directory name (if not a generic folder like ``images``/``raw``).
    3. Filename stem.
    """
    p = Path(image_path)
    joined = f"{p.parent.name}/{p.stem}"
    match = re.search(r"(?i)\b((?:core|sample|specimen)[-_]?\w+)\b", joined)
    if match:
        return match.group(1)

    generic_names = {"", ".", "images", "image", "raw", "data", "processed", "deeprock-sr", "coal"}
    parent = p.parent.name.strip()
    if parent and parent.lower() not in generic_names:
        return parent
    return p.stem


def extract_features_from_array(
    image: np.ndarray,
    *,
    image_name: str,
    sample_id: Optional[str] = None,
    canny_low: int = 50,
    canny_high: int = 150,
    dark_threshold: int = 64,
    glcm_levels: int = 32,
    max_dim: int = 1024,
) -> Dict[str, object]:
    """Extract canonical statistical, edge, and GLCM texture features from an image array."""
    gray = to_grayscale(image)
    if max_dim and max(gray.shape[:2]) > max_dim:
        gray = resize_max_dim(gray, max_dim=max_dim)

    edges = detect_edges(gray, method="canny", canny_low=canny_low, canny_high=canny_high)
    basic = compute_basic_stats(gray, edge_image=edges, dark_threshold=dark_threshold)
    glcm = compute_glcm_features(gray, levels=glcm_levels, max_dim=min(max_dim, 512))

    record: Dict[str, object] = {
        "sample_id": sample_id if sample_id else infer_sample_id(image_name),
        "image_name": image_name,
        "mean_intensity": round(basic["mean_intensity"], 6),
        "std_intensity": round(basic["std_intensity"], 6),
        "min_intensity": round(basic["min_intensity"], 6),
        "max_intensity": round(basic["max_intensity"], 6),
        "dark_pixel_fraction": round(basic["dark_pixel_fraction"], 6),
        "edge_density": round(basic["edge_density"], 6),
        "glcm_contrast": round(glcm["glcm_contrast"], 6),
        "glcm_dissimilarity": round(glcm["glcm_dissimilarity"], 6),
        "glcm_homogeneity": round(glcm["glcm_homogeneity"], 6),
        "glcm_energy": round(glcm["glcm_energy"], 6),
        "glcm_correlation": round(glcm["glcm_correlation"], 6),
    }
    return record


def extract_features_from_bytes(
    data: bytes,
    filename: str,
    sample_id: Optional[str] = None,
    **kwargs: object,
) -> Dict[str, object]:
    """Decode raw bytes and extract the canonical feature dictionary."""
    rgb, _ = load_image_from_bytes(data, filename=filename)
    return extract_features_from_array(rgb, image_name=filename, sample_id=sample_id, **kwargs)


def extract_features_from_path(
    image_path: Union[str, Path],
    sample_id: Optional[str] = None,
    **kwargs: object,
) -> Dict[str, object]:
    """Load one image from disk and extract the canonical feature dictionary."""
    p = Path(image_path)
    rgb, _ = load_image_from_path(p)
    sid = sample_id if sample_id else infer_sample_id(p)
    return extract_features_from_array(rgb, image_name=p.name, sample_id=sid, **kwargs)


def extract_batch_from_paths(
    image_paths: Sequence[Union[str, Path]],
    *,
    sample_ids: Optional[Sequence[Optional[str]]] = None,
    output_csv: Optional[Union[str, Path]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    canny_low: int = 50,
    canny_high: int = 150,
    dark_threshold: int = 64,
    glcm_levels: int = 32,
    max_dim: int = 1024,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Sequentially extract features from disk paths without holding images in RAM.

    Returns ``(features_dataframe, error_list)``. When ``output_csv`` is provided,
    results are written safely after completion.
    """
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    total = len(image_paths)

    for idx, raw_path in enumerate(image_paths, start=1):
        p = Path(raw_path)
        sid = sample_ids[idx - 1] if sample_ids and idx - 1 < len(sample_ids) else None
        if progress_callback:
            progress_callback(idx, total, p.name)
        try:
            rec = extract_features_from_path(
                p,
                sample_id=sid,
                canny_low=canny_low,
                canny_high=canny_high,
                dark_threshold=dark_threshold,
                glcm_levels=glcm_levels,
                max_dim=max_dim,
            )
            rows.append(rec)
        except (ImageLoadError, OSError, ValueError) as exc:
            errors.append({"image_path": str(p), "error": str(exc)})
        except Exception as exc:
            errors.append({"image_path": str(p), "error": f"Unexpected error: {exc}"})

    df = pd.DataFrame(rows, columns=FEATURE_CSV_COLUMNS) if rows else pd.DataFrame(columns=FEATURE_CSV_COLUMNS)

    if output_csv is not None and not df.empty:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df, errors


def extract_batch_from_uploads(
    uploads: Iterable[Tuple[str, bytes]],
    *,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    **kwargs: object,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Extract features from in-memory uploaded ``(filename, bytes)`` pairs."""
    items = list(uploads)
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    total = len(items)

    for idx, (filename, data) in enumerate(items, start=1):
        if progress_callback:
            progress_callback(idx, total, filename)
        try:
            rec = extract_features_from_bytes(data, filename=filename, **kwargs)
            rows.append(rec)
        except (ImageLoadError, ValueError) as exc:
            errors.append({"image_path": filename, "error": str(exc)})
        except Exception as exc:
            errors.append({"image_path": filename, "error": f"Unexpected error: {exc}"})

    df = pd.DataFrame(rows, columns=FEATURE_CSV_COLUMNS) if rows else pd.DataFrame(columns=FEATURE_CSV_COLUMNS)
    return df, errors

