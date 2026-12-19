"""Unit tests for dual-mode configuration in src.config."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import FEATURE_CSV_COLUMNS, LABEL_REQUIRED_COLUMNS, MANIFEST_COLUMNS, get_config


class TestConfig(unittest.TestCase):
    """Verify local/cloud mode resolution and canonical schema definitions."""

    def test_local_mode_exposes_data_paths(self) -> None:
        with patch.dict(os.environ, {"COALPERM_ENV": "local", "COALPERM_DATA_DIR": r"D:\TestCoalPermData"}, clear=False):
            cfg = get_config(force_reload=True)
            self.assertTrue(cfg.is_local)
            self.assertFalse(cfg.is_cloud)
            self.assertEqual(cfg.data_dir, Path(r"D:\TestCoalPermData"))
            self.assertEqual(cfg.manifest_path, Path(r"D:\TestCoalPermData\processed\manifest.csv"))
            self.assertEqual(cfg.features_path, Path(r"D:\TestCoalPermData\processed\features.csv"))
            self.assertEqual(cfg.labels_path, Path(r"D:\TestCoalPermData\labels\permeability_labels.csv"))

    def test_cloud_mode_disables_local_paths(self) -> None:
        with patch.dict(os.environ, {"COALPERM_ENV": "cloud"}, clear=False):
            cfg = get_config(force_reload=True)
            self.assertTrue(cfg.is_cloud)
            self.assertFalse(cfg.is_local)
            self.assertIsNone(cfg.data_dir)
            self.assertIsNone(cfg.manifest_path)
            self.assertIsNone(cfg.features_path)
            self.assertIsNone(cfg.labels_path)

    def test_invalid_env_falls_back_to_cloud(self) -> None:
        with patch.dict(os.environ, {"COALPERM_ENV": "unknown_env"}, clear=False):
            cfg = get_config(force_reload=True)
            self.assertTrue(cfg.is_cloud)

    def test_canonical_schemas(self) -> None:
        self.assertEqual(
            MANIFEST_COLUMNS,
            [
                "image_path",
                "filename",
                "extension",
                "width",
                "height",
                "file_size_bytes",
                "sample_id",
                "processing_status",
            ],
        )
        self.assertEqual(
            FEATURE_CSV_COLUMNS,
            [
                "sample_id",
                "image_name",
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
            ],
        )
        self.assertEqual(LABEL_REQUIRED_COLUMNS, ["sample_id", "permeability_m2"])


if __name__ == "__main__":
    unittest.main()

