"""Digital image processing utilities for rock and coal imagery.

Provides safe loading, validation, preprocessing, enhancement, edge detection,
thresholding, and descriptive grayscale statistics.

Scientific note:
    All computed values are *image-analysis descriptors* derived from pixel
    intensities. They are NOT direct measurements of physical porosity,
    fracture aperture, or rock mass permeability.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import SUPPORTED_IMAGE_EXTENSIONS


class ImageLoadError(ValueError):
    """Raised when an uploaded or disk image cannot be validated or decoded."""


def validate_image_extension(filename: str) -> bool:
    """Return True if *filename* uses a supported image extension."""
    return Path(filename).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a readable human string (B, KB, MB, GB)."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.2f} TB"


def _normalize_to_uint8_rgb(pil_img: Image.Image) -> np.ndarray:
    """Convert any Pillow image (8-bit, 16-bit, RGBA, LA, grayscale, CMYK) to uint8 RGB."""
    # Respect EXIF orientation tags when present
    pil_img = ImageOps.exif_transpose(pil_img)

    mode = pil_img.mode
    if mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(pil_img, dtype=np.float64)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax > vmin:
            arr = (arr - vmin) / (vmax - vmin) * 255.0
        else:
            arr = np.zeros_like(arr)
        gray = np.clip(arr, 0, 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    if mode == "RGBA":
        background = Image.new("RGB", pil_img.size, (0, 0, 0))
        background.paste(pil_img, mask=pil_img.split()[3])
        return np.array(background, dtype=np.uint8)

    if mode in ("L", "1", "P", "LA", "CMYK"):
        return np.array(pil_img.convert("RGB"), dtype=np.uint8)

    return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def load_image_from_bytes(
    data: bytes,
    filename: str = "uploaded_image.png",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Safely decode raw bytes into an RGB uint8 NumPy array and metadata dict."""
    if not data:
        raise ImageLoadError(f"Empty image file: {filename}")
    if filename and not validate_image_extension(filename):
        raise ImageLoadError(
            f"Unsupported image format '{Path(filename).suffix}'. "
            f"Supported: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}"
        )
    try:
        with Image.open(io.BytesIO(data)) as img:
            original_mode = img.mode
            original_format = img.format or Path(filename).suffix.lstrip(".").upper()
            width, height = img.size
            rgb = _normalize_to_uint8_rgb(img)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageLoadError(f"Could not decode image '{filename}': {exc}") from exc

    metadata: Dict[str, object] = {
        "filename": filename,
        "width": int(width),
        "height": int(height),
        "color_mode": original_mode,
        "format": original_format,
        "file_size_bytes": len(data),
        "file_size_human": format_bytes(len(data)),
    }
    return rgb, metadata


def load_image_from_path(path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, object]]:
    """Safely read an image file from disk into an RGB uint8 array and metadata."""
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"Image file not found: {p}")
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise ImageLoadError(f"Failed to read '{p}': {exc}") from exc
    return load_image_from_bytes(raw, filename=p.name)


def load_uploaded_file(uploaded_file: BinaryIO) -> Tuple[np.ndarray, Dict[str, object]]:
    """Load a Streamlit UploadedFile object without mutating its stream permanently."""
    filename = getattr(uploaded_file, "name", "uploaded_image.png")
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    data = uploaded_file.read()
    return load_image_from_bytes(data, filename=filename)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB or grayscale image to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].astype(np.uint8)
    if image.ndim == 3 and image.shape[2] >= 3:
        return cv2.cvtColor(image[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def resize_max_dim(image: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """Resize *image* proportionally so its longest side does not exceed *max_dim*."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or max_dim <= 0:
        return image
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize *image* to exact ``(width, height)`` dimensions."""
    width = max(1, int(width))
    height = max(1, int(height))
    interp = cv2.INTER_AREA if width < image.shape[1] or height < image.shape[0] else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interp)


def _ensure_odd_kernel(ksize: int, minimum: int = 1) -> int:
    k = max(minimum, int(ksize))
    return k if k % 2 == 1 else k + 1


def apply_gaussian_blur(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian smoothing with an odd kernel size."""
    k = _ensure_odd_kernel(kernel_size, minimum=1)
    if k == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), 0)


def apply_median_filter(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply median filtering for salt-and-pepper noise reduction."""
    k = _ensure_odd_kernel(kernel_size, minimum=1)
    if k == 1:
        return gray.copy()
    return cv2.medianBlur(gray, k)


def apply_denoise(gray: np.ndarray, strength: float = 7.0) -> np.ndarray:
    """Apply Non-Local Means denoising suitable for grayscale rock micrographs."""
    h = float(max(0.0, strength))
    if h == 0.0:
        return gray.copy()
    return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)


def apply_contrast_brightness(
    gray: np.ndarray,
    contrast: float = 1.0,
    brightness: int = 0,
) -> np.ndarray:
    """Linearly adjust contrast (alpha) and brightness (beta): ``alpha * I + beta``."""
    return cv2.convertScaleAbs(gray, alpha=float(contrast), beta=float(brightness))


def apply_histogram_equalization(gray: np.ndarray, method: str = "clahe") -> np.ndarray:
    """Enhance local or global intensity contrast using CLAHE or standard equalization."""
    method_key = method.lower()
    if method_key == "global":
        return cv2.equalizeHist(gray)
    if method_key == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    return gray.copy()


def preprocess_image(
    image: np.ndarray,
    *,
    max_dim: Optional[int] = None,
    blur_method: str = "gaussian",
    kernel_size: int = 5,
    contrast: float = 1.0,
    brightness: int = 0,
    hist_eq: str = "none",
    denoise_strength: float = 0.0,
) -> np.ndarray:
    """Run a configurable grayscale preprocessing pipeline on an image."""
    gray = to_grayscale(image)
    if max_dim is not None:
        gray = resize_max_dim(gray, max_dim=max_dim)

    if denoise_strength > 0:
        gray = apply_denoise(gray, strength=denoise_strength)

    if blur_method == "gaussian" and kernel_size > 1:
        gray = apply_gaussian_blur(gray, kernel_size=kernel_size)
    elif blur_method == "median" and kernel_size > 1:
        gray = apply_median_filter(gray, kernel_size=kernel_size)

    if contrast != 1.0 or brightness != 0:
        gray = apply_contrast_brightness(gray, contrast=contrast, brightness=brightness)

    if hist_eq in ("clahe", "global"):
        gray = apply_histogram_equalization(gray, method=hist_eq)

    return gray


def detect_edges(
    gray: np.ndarray,
    method: str = "canny",
    canny_low: int = 50,
    canny_high: int = 150,
    sobel_ksize: int = 3,
    laplacian_ksize: int = 3,
) -> np.ndarray:
    """Detect intensity edges using Canny, Sobel, or Laplacian operators.

    Returns a uint8 single-channel image in ``[0, 255]``.
    """
    m = method.lower()
    if m == "canny":
        low = max(0, min(int(canny_low), 254))
        high = max(low + 1, min(int(canny_high), 255))
        return cv2.Canny(gray, low, high)

    if m == "sobel":
        k = _ensure_odd_kernel(sobel_ksize, minimum=1)
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        mag = np.hypot(gx, gy)
        max_val = float(mag.max())
        if max_val > 0:
            mag = (mag / max_val) * 255.0
        return np.clip(mag, 0, 255).astype(np.uint8)

    if m == "laplacian":
        k = _ensure_odd_kernel(laplacian_ksize, minimum=1)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F, ksize=k))
        max_val = float(lap.max())
        if max_val > 0:
            lap = (lap / max_val) * 255.0
        return np.clip(lap, 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported edge detection method: '{method}'")


def apply_threshold(
    gray: np.ndarray,
    method: str = "otsu",
    threshold_value: int = 127,
    adaptive_block_size: int = 11,
    adaptive_c: int = 2,
    invert: bool = False,
) -> Tuple[np.ndarray, float]:
    """Segment grayscale intensities via binary, adaptive, or Otsu thresholding.

    Returns ``(binary_uint8_image, effective_threshold_value)``.
    """
    m = method.lower()
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if m == "binary":
        t = int(np.clip(threshold_value, 0, 255))
        used_t, out = cv2.threshold(gray, t, 255, flag)
        return out, float(used_t)

    if m == "otsu":
        used_t, out = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        return out, float(used_t)

    if m == "adaptive":
        block = _ensure_odd_kernel(adaptive_block_size, minimum=3)
        out = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            flag,
            block,
            int(adaptive_c),
        )
        return out, float("nan")

    raise ValueError(f"Unsupported threshold method: '{method}'")


def compute_edge_density(edge_image: np.ndarray, threshold: int = 0) -> float:
    """Fraction of pixels classified as edge pixels in ``[0.0, 1.0]``."""
    if edge_image.size == 0:
        return 0.0
    return float(np.count_nonzero(edge_image > threshold) / edge_image.size)


def compute_basic_stats(
    gray: np.ndarray,
    edge_image: Optional[np.ndarray] = None,
    dark_threshold: int = 64,
) -> Dict[str, float]:
    """Compute descriptive intensity statistics for a grayscale image.

    Note: ``dark_pixel_fraction`` measures the proportion of pixels below
    ``dark_threshold`` (0-255). It is NOT a validated physical porosity measure.
    """
    if gray.size == 0:
        raise ValueError("Cannot compute statistics on an empty image.")

    if edge_image is None:
        edge_image = detect_edges(gray, method="canny", canny_low=50, canny_high=150)

    return {
        "mean_intensity": float(np.mean(gray)),
        "std_intensity": float(np.std(gray)),
        "min_intensity": float(np.min(gray)),
        "max_intensity": float(np.max(gray)),
        "dark_pixel_fraction": float(np.mean(gray < dark_threshold)),
        "edge_density": compute_edge_density(edge_image),
    }


def image_to_png_bytes(image: np.ndarray) -> bytes:
    """Encode a uint8 RGB or grayscale NumPy array as downloadable PNG bytes."""
    arr = np.clip(image, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()

