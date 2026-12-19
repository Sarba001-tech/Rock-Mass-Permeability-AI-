"""Unit tests for src.image_processing using synthetic in-memory test arrays."""

from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image

from src.image_processing import (
    ImageLoadError,
    apply_threshold,
    compute_basic_stats,
    detect_edges,
    format_bytes,
    load_image_from_bytes,
    preprocess_image,
    resize_max_dim,
    to_grayscale,
    validate_image_extension,
)


def _make_png_bytes(width: int = 128, height: int = 96) -> bytes:
    """Create a deterministic synthetic RGB test image purely for software testing."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, width // 2 :, :] = 200
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestImageProcessing(unittest.TestCase):
    """Validate image I/O, preprocessing, edge detection, thresholding, and stats."""

    def test_validate_extension(self) -> None:
        self.assertTrue(validate_image_extension("sample.png"))
        self.assertTrue(validate_image_extension("CORE_01.TIFF"))
        self.assertFalse(validate_image_extension("notes.txt"))

    def test_format_bytes(self) -> None:
        self.assertEqual(format_bytes(512), "512 B")
        self.assertEqual(format_bytes(2048), "2.00 KB")

    def test_load_image_from_bytes_and_errors(self) -> None:
        raw = _make_png_bytes(64, 48)
        rgb, meta = load_image_from_bytes(raw, filename="test.png")
        self.assertEqual(rgb.shape, (48, 64, 3))
        self.assertEqual(meta["width"], 64)
        self.assertEqual(meta["height"], 48)

        with self.assertRaises(ImageLoadError):
            load_image_from_bytes(b"", filename="empty.png")
        with self.assertRaises(ImageLoadError):
            load_image_from_bytes(b"not-an-image", filename="corrupt.png")
        with self.assertRaises(ImageLoadError):
            load_image_from_bytes(raw, filename="bad.exe")

    def test_grayscale_and_resize(self) -> None:
        rgb, _ = load_image_from_bytes(_make_png_bytes(200, 100), filename="a.png")
        gray = to_grayscale(rgb)
        self.assertEqual(gray.shape, (100, 200))
        small = resize_max_dim(gray, max_dim=100)
        self.assertEqual(small.shape, (50, 100))

    def test_preprocessing_edges_and_thresholds(self) -> None:
        rgb, _ = load_image_from_bytes(_make_png_bytes(128, 128), filename="b.png")
        enhanced = preprocess_image(rgb, blur_method="gaussian", kernel_size=5, hist_eq="clahe")
        self.assertEqual(enhanced.shape, (128, 128))
        self.assertEqual(enhanced.dtype, np.uint8)

        for method in ("canny", "sobel", "laplacian"):
            edges = detect_edges(enhanced, method=method)
            self.assertEqual(edges.shape, (128, 128))
            self.assertGreater(int(edges.max()), 0)

        for tmethod in ("binary", "otsu", "adaptive"):
            out, _ = apply_threshold(enhanced, method=tmethod)
            self.assertEqual(out.shape, (128, 128))

        stats = compute_basic_stats(enhanced)
        for key in ("mean_intensity", "std_intensity", "min_intensity", "max_intensity", "dark_pixel_fraction", "edge_density"):
            self.assertIn(key, stats)


if __name__ == "__main__":
    unittest.main()

