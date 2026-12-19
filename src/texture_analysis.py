"""Texture, candidate fracture/edge, contour, and orientation analysis.

Uses Gray-Level Co-occurrence Matrix (GLCM) texture descriptors from
``scikit-image`` together with OpenCV contour, connected-component, and
gradient-orientation analysis.

Scientific disclaimer:
    Detected edges, contours, dark regions, and connected components represent
    *candidate image features* only. They should not be interpreted as verified
    geological fractures or physical pores without domain-validated imaging
    calibration and segmentation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from src.image_processing import apply_gaussian_blur, detect_edges, resize_max_dim, to_grayscale

GLCM_PROPERTIES: Tuple[str, ...] = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)


def compute_glcm_features(
    gray: np.ndarray,
    *,
    distances: Tuple[int, ...] = (1, 2),
    angles: Tuple[float, ...] = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0),
    levels: int = 32,
    max_dim: int = 512,
) -> Dict[str, float]:
    """Compute averaged GLCM texture descriptors across distances and angles.

    Quantizing 8-bit grayscale to ``levels`` (default 32) dramatically speeds up
    GLCM computation and reduces noise sensitivity while preserving macroscopic
    rock-texture contrast.
    """
    g = to_grayscale(gray)
    if max_dim and max(g.shape[:2]) > max_dim:
        g = resize_max_dim(g, max_dim=max_dim)

    levels = max(2, min(int(levels), 256))
    # Safe quantization into integer bins [0, levels - 1]
    quantized = np.floor((g.astype(np.float32) / 256.0) * levels).astype(np.uint8)
    quantized = np.clip(quantized, 0, levels - 1)

    glcm = graycomatrix(
        quantized,
        distances=list(distances),
        angles=list(angles),
        levels=levels,
        symmetric=True,
        normed=True,
    )

    results: Dict[str, float] = {}
    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)
        mean_val = float(np.mean(values))
        if np.isnan(mean_val) or np.isinf(mean_val):
            mean_val = 0.0
        results[f"glcm_{prop}"] = mean_val

    return results


def compute_contour_and_component_analysis(
    edge_map: np.ndarray,
    *,
    min_area: int = 15,
    base_gray: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Detect candidate contours and connected components from a binary edge map.

    Returns counts, area statistics, bounding overlays, and filtered component metrics.
    """
    binary = (edge_map > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    areas: List[float] = []
    lengths: List[float] = []
    kept_contours: List[np.ndarray] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        arc = float(cv2.arcLength(cnt, closed=False))
        # Keep contours meeting either area or perimeter threshold (thin linear edges have small area)
        if area >= min_area or arc >= (min_area * 2.0):
            areas.append(area)
            lengths.append(arc)
            kept_contours.append(cnt)

    # Connected-component analysis on binary edge map
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    # Exclude background label 0
    comp_pixel_counts = [
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, num_labels)
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area
    ]

    # Build RGB visualization overlay
    if base_gray is not None:
        base_rgb = cv2.cvtColor(to_grayscale(base_gray), cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    overlay = base_rgb.copy()
    cv2.drawContours(overlay, kept_contours, -1, (34, 211, 238), 1)  # Cyan #22D3EE

    # Highlight bounding boxes of top 10 largest candidate components
    sorted_cnts = sorted(kept_contours, key=lambda c: cv2.arcLength(c, False), reverse=True)[:10]
    for cnt in sorted_cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (56, 189, 248), 1)  # Sky #38BDF8

    return {
        "total_contours": int(len(contours)),
        "filtered_contours": int(len(kept_contours)),
        "connected_components": int(len(comp_pixel_counts)),
        "mean_component_pixels": float(np.mean(comp_pixel_counts)) if comp_pixel_counts else 0.0,
        "max_component_pixels": int(np.max(comp_pixel_counts)) if comp_pixel_counts else 0,
        "mean_contour_length_px": float(np.mean(lengths)) if lengths else 0.0,
        "max_contour_length_px": float(np.max(lengths)) if lengths else 0.0,
        "overlay_rgb": overlay,
    }


def compute_orientation_distribution(
    gray: np.ndarray,
    *,
    num_bins: int = 18,
    magnitude_percentile: float = 80.0,
) -> Dict[str, object]:
    """Estimate dominant edge-normal/tangent orientations using Sobel gradients.

    Angles are mapped to ``[0, 180)`` degrees so opposite gradient directions along
    the same linear candidate feature fall into the same orientation bin.
    """
    g = apply_gaussian_blur(to_grayscale(gray), kernel_size=3)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = np.hypot(gx, gy)
    if float(magnitude.max()) == 0.0:
        edges = np.linspace(0.0, 180.0, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return {
            "bin_centers_deg": centers.tolist(),
            "weights": [0.0] * num_bins,
            "dominant_angle_deg": 0.0,
            "orientation_entropy": 0.0,
            "anisotropy_index": 0.0,
        }

    # Edge tangent angle is orthogonal (+90°) to the gradient vector
    grad_angle_deg = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0

    cutoff = float(np.percentile(magnitude, np.clip(magnitude_percentile, 0.0, 99.0)))
    mask = magnitude >= max(cutoff, 1e-6)
    sel_angles = grad_angle_deg[mask]
    sel_weights = magnitude[mask]

    hist, bin_edges = np.histogram(sel_angles, bins=num_bins, range=(0.0, 180.0), weights=sel_weights)
    total = float(hist.sum())
    probs = (hist / total) if total > 0 else np.zeros_like(hist, dtype=np.float64)

    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    dominant_angle = float(centers[int(np.argmax(hist))]) if total > 0 else 0.0

    # Normalized Shannon entropy: 0 = single dominant direction, 1 = isotropic
    nonzero = probs[probs > 0]
    if nonzero.size > 0 and num_bins > 1:
        entropy = float(-np.sum(nonzero * np.log(nonzero)) / np.log(num_bins))
    else:
        entropy = 0.0

    return {
        "bin_centers_deg": centers.tolist(),
        "weights": probs.tolist(),
        "dominant_angle_deg": dominant_angle,
        "orientation_entropy": entropy,
        "anisotropy_index": float(max(0.0, min(1.0, 1.0 - entropy))),
    }


def run_full_texture_analysis(
    image: np.ndarray,
    *,
    canny_low: int = 50,
    canny_high: int = 150,
    min_component_area: int = 15,
    dark_threshold: int = 64,
    glcm_levels: int = 32,
    max_dim: int = 1024,
) -> Dict[str, object]:
    """Run candidate fracture/edge, GLCM texture, intensity, and orientation analysis."""
    gray = resize_max_dim(to_grayscale(image), max_dim=max_dim)
    smooth = apply_gaussian_blur(gray, kernel_size=3)
    edge_map = detect_edges(smooth, method="canny", canny_low=canny_low, canny_high=canny_high)

    glcm_feats = compute_glcm_features(gray, levels=glcm_levels)
    contour_info = compute_contour_and_component_analysis(
        edge_map,
        min_area=min_component_area,
        base_gray=gray,
    )
    orientation = compute_orientation_distribution(gray)

    descriptors = {
        "dark_pixel_fraction": float(np.mean(gray < dark_threshold)),
        "edge_density": float(np.mean(edge_map > 0)),
        "grayscale_variance": float(np.var(gray)),
        "mean_intensity": float(np.mean(gray)),
        "std_intensity": float(np.std(gray)),
    }

    return {
        "gray": gray,
        "edge_map": edge_map,
        "glcm": glcm_feats,
        "contours": contour_info,
        "orientation": orientation,
        "descriptors": descriptors,
    }

