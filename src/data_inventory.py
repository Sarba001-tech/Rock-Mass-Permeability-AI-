"""Lazy dataset inventory & manifest generation for DeepRock-SR.

Designed to scan large local datasets (~19 GB on SSD) without ever loading full
image collections into RAM. Image dimensions are read lazily via Pillow header
inspection whenever possible, and lightweight JPEG/PNG thumbnails are cached on
disk for fast browsing inside Streamlit.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.config import MANIFEST_COLUMNS, SUPPORTED_IMAGE_EXTENSIONS
from src.feature_extraction import infer_sample_id


def discover_image_files(
    root_dir: Union[str, Path],
    extensions: Tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS,
) -> List[Path]:
    """Recursively list supported image paths under *root_dir* without loading pixels."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    ext_set = {e.lower() for e in extensions}
    found: List[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            if Path(fname).suffix.lower() in ext_set:
                found.append(Path(dirpath) / fname)
    found.sort()
    return found


def inspect_image_header(image_path: Path) -> Tuple[Optional[int], Optional[int], str]:
    """Read image ``(width, height)`` lazily using Pillow header parsing.

    Returns ``(width, height, status)`` where status is ``'indexed'`` or an
    explicit error tag such as ``'unreadable: ...'``.
    """
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            return int(w), int(h), "indexed"
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return None, None, f"unreadable: {type(exc).__name__}"
    except Exception as exc:
        return None, None, f"error: {type(exc).__name__}"


def build_manifest(
    root_dir: Union[str, Path],
    *,
    output_csv: Optional[Union[str, Path]] = None,
    max_files: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> pd.DataFrame:
    """Scan *root_dir* recursively and generate a lazy-loaded manifest DataFrame.

    Columns follow ``MANIFEST_COLUMNS``:
        image_path, filename, extension, width, height, file_size_bytes,
        sample_id, processing_status
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    paths = discover_image_files(root)
    if max_files is not None and max_files > 0:
        paths = paths[:max_files]

    total = len(paths)
    rows: List[Dict[str, object]] = []

    for idx, p in enumerate(paths, start=1):
        if progress_callback:
            progress_callback(idx, total, p.name)
        try:
            file_size = int(p.stat().st_size)
        except OSError:
            file_size = 0

        width, height, status = inspect_image_header(p)
        rows.append(
            {
                "image_path": str(p),
                "filename": p.name,
                "extension": p.suffix.lower(),
                "width": width,
                "height": height,
                "file_size_bytes": file_size,
                "sample_id": infer_sample_id(p),
                "processing_status": status,
            }
        )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS) if rows else pd.DataFrame(columns=MANIFEST_COLUMNS)

    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def load_manifest(manifest_path: Union[str, Path]) -> pd.DataFrame:
    """Load an existing manifest CSV safely, ensuring canonical columns exist."""
    p = Path(manifest_path)
    if not p.is_file():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(p)
    for col in MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[MANIFEST_COLUMNS]


def summarize_manifest(df: pd.DataFrame) -> Dict[str, object]:
    """Compute summary statistics from a dataset manifest without touching raw images."""
    if df.empty:
        return {
            "total_images": 0,
            "readable_images": 0,
            "unreadable_images": 0,
            "unique_samples": 0,
            "total_size_bytes": 0,
            "avg_width": None,
            "avg_height": None,
            "min_width": None,
            "max_width": None,
            "min_height": None,
            "max_height": None,
            "extension_counts": {},
        }

    readable_mask = df["processing_status"].astype(str) == "indexed"
    widths = pd.to_numeric(df["width"], errors="coerce").dropna()
    heights = pd.to_numeric(df["height"], errors="coerce").dropna()
    sizes = pd.to_numeric(df["file_size_bytes"], errors="coerce").fillna(0)
    ext_counts = df["extension"].astype(str).str.lower().value_counts().to_dict()

    return {
        "total_images": int(len(df)),
        "readable_images": int(readable_mask.sum()),
        "unreadable_images": int((~readable_mask).sum()),
        "unique_samples": int(df["sample_id"].dropna().nunique()),
        "total_size_bytes": int(sizes.sum()),
        "avg_width": float(widths.mean()) if not widths.empty else None,
        "avg_height": float(heights.mean()) if not heights.empty else None,
        "min_width": int(widths.min()) if not widths.empty else None,
        "max_width": int(widths.max()) if not widths.empty else None,
        "min_height": int(heights.min()) if not heights.empty else None,
        "max_height": int(heights.max()) if not heights.empty else None,
        "extension_counts": ext_counts,
    }


def get_or_create_thumbnail(
    image_path: Union[str, Path],
    thumbnails_dir: Optional[Union[str, Path]] = None,
    size: Tuple[int, int] = (320, 320),
) -> Optional[Image.Image]:
    """Return a small RGB Pillow thumbnail for *image_path*, caching on disk when enabled."""
    p = Path(image_path)
    if not p.is_file():
        return None

    cache_file: Optional[Path] = None
    if thumbnails_dir is not None:
        tdir = Path(thumbnails_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(f"{p.resolve()}|{size[0]}x{size[1]}".encode("utf-8")).hexdigest()[:20]
        cache_file = tdir / f"{key}.jpg"
        if cache_file.is_file():
            try:
                with Image.open(cache_file) as cached:
                    return cached.convert("RGB").copy()
            except Exception:
                pass

    try:
        with Image.open(p) as img:
            rgb = img.convert("RGB") if img.mode not in ("RGB", "L") else img.copy()
            if rgb.mode == "L":
                rgb = rgb.convert("RGB")
            rgb.thumbnail(size, Image.Resampling.LANCZOS)
            if cache_file is not None:
                try:
                    rgb.save(cache_file, format="JPEG", quality=85)
                except OSError:
                    pass
            return rgb
    except Exception:
        return None

