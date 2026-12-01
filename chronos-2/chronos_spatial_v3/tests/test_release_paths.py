"""Regression checks for resource lookup and protocol reporting after packaging."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CORE))
from base_modeling import default_official_model_dir
from data import create_dataloaders


class ReleasePathsTests(unittest.TestCase):
    def test_default_model_is_inside_release(self):
        with patch.dict("os.environ", {}, clear=True):
            expected = CORE.parent / "models/amazon-chronos-2"
            self.assertEqual(Path(default_official_model_dir()), expected)
        with patch.dict("os.environ", {"STOTHASH_CHRONOS2_MODEL_DIR": "custom/chronos"}):
            self.assertEqual(Path(default_official_model_dir()), Path("custom/chronos"))

    def test_protocol_flags_nonstandard_stride_fraction_and_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npy"
            np.save(path, np.arange(3000, dtype=np.float32).reshape(1000, 3))
            *_, meta = create_dataloaders(
                family="pems", data_path=str(path), lookback_len=24, pred_len=12,
                batch_size=2, train_ratio=.6, val_ratio=.2, test_ratio=.2,
                train_stride=1, eval_stride=1, val_stride=10, num_workers=0,
                train_fraction=.05, scale=False,
            )
            notes = " ".join(meta["protocol_deviations"])
            self.assertIn("val_stride=10", notes)
            self.assertIn("train_fraction=0.05", notes)
            self.assertIn("raw space", notes)


if __name__ == "__main__":
    unittest.main()
