"""Unit tests for src.feature_extraction and label validation logic."""

from __future__ import annotations

import io
import unittest

import numpy as np
import pandas as pd
from PIL import Image

from src.config import FEATURE_CSV_COLUMNS
from src.feature_extraction import (
    extract_batch_from_uploads,
    extract_features_from_array,
    infer_sample_id,
)
from src.model_training import validate_labels_and_match


def _synthetic_textured_array(size: int = 128) -> np.ndarray:
    """Create a deterministic patterned image strictly for unit testing code paths."""
    rng = np.random.default_rng(42)
    base = rng.integers(30, 220, size=(size, size), dtype=np.uint8)
    base[40:44, :] = 10
    return np.stack([base, base, base], axis=-1)


class TestFeatureExtraction(unittest.TestCase):
    """Verify canonical descriptor schema, batch error handling, and label checks."""

    def test_infer_sample_id(self) -> None:
        self.assertEqual(infer_sample_id(r"D:\data\CORE_007\slice_01.png"), "CORE_007")
        self.assertEqual(infer_sample_id("coal_piece_03.png"), "coal_piece_03")

    def test_extract_features_schema(self) -> None:
        arr = _synthetic_textured_array(128)
        rec = extract_features_from_array(arr, image_name="CORE_001_slice.png", sample_id="CORE_001")
        self.assertEqual(list(rec.keys()), FEATURE_CSV_COLUMNS)
        self.assertEqual(rec["sample_id"], "CORE_001")
        self.assertGreaterEqual(float(rec["edge_density"]), 0.0)
        self.assertLessEqual(float(rec["edge_density"]), 1.0)
        self.assertGreaterEqual(float(rec["dark_pixel_fraction"]), 0.0)
        self.assertLessEqual(float(rec["dark_pixel_fraction"]), 1.0)

    def test_batch_handles_corrupt_upload(self) -> None:
        buf = io.BytesIO()
        Image.fromarray(_synthetic_textured_array(64)).save(buf, format="PNG")
        valid_bytes = buf.getvalue()

        df, errors = extract_batch_from_uploads(
            [
                ("CORE_001.png", valid_bytes),
                ("broken.png", b"corrupt-data"),
            ]
        )
        self.assertEqual(len(df), 1)
        self.assertEqual(len(errors), 1)
        self.assertEqual(list(df.columns), FEATURE_CSV_COLUMNS)

    def test_label_validation_refuses_missing_columns_and_unmatched(self) -> None:
        bad_df = pd.DataFrame({"id": ["CORE_001"], "k": [1e-15]})
        res = validate_labels_and_match(bad_df, features_df=None)
        self.assertFalse(res["is_valid"])
        self.assertFalse(res["can_train"])

        good_schema = pd.DataFrame({"sample_id": ["CORE_001"], "permeability_m2": [1.0e-15]})
        res2 = validate_labels_and_match(good_schema, features_df=pd.DataFrame(columns=FEATURE_CSV_COLUMNS))
        self.assertTrue(res2["is_valid"])
        self.assertFalse(res2["can_train"])


if __name__ == "__main__":
    unittest.main()

