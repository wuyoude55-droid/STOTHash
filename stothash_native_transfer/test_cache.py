"""Check release cache portability, train-only scaling and integrity on CPU."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cached_data import loaders
from prepare_cache import prepare
from run import TASKS


class CacheTests(unittest.TestCase):
    def test_cache_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "datasets/Weathe/Solar.csv"
            source.parent.mkdir(parents=True)
            values = np.arange(6000, dtype=np.float32).reshape(2000, 3)
            values[1400:] += 10000
            table = np.column_stack((np.arange(2000), values))
            np.savetxt(source, table, delimiter=",", header="date,a,b,c", comments="")
            path = prepare(root / "datasets", root / "cache", ["Solar"])
            manifest = json.loads(path.read_text(encoding="utf-8"))
            info = manifest["datasets"]["Solar"]
            standardized = np.load(info["cache_path"])
            np.testing.assert_allclose(standardized[:1400].mean(0), 0, atol=1e-6)
            np.testing.assert_allclose(standardized[:1400].std(0), 1, atol=1e-6)
            self.assertGreater(float(standardized[1400:].mean()), 5)
            train, val, test, meta = loaders(path, "Solar", TASKS["Solar"])
            self.assertEqual((meta["train_stride"], meta["val_stride"], meta["test_stride"]), (1, 10, 1))
            context, target = train.dataset[0]
            self.assertEqual(tuple(context.shape), (3, 256))
            self.assertEqual(tuple(target.shape), (3, 96))
            self.assertEqual(len(test.dataset), 305)
            self.assertEqual(len(val.dataset), 11)
            with self.assertRaises(FileExistsError):
                prepare(root / "datasets", root / "cache", ["Solar"])
            with source.open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(RuntimeError, "Audited input changed"):
                loaders(path, "Solar", TASKS["Solar"])


if __name__ == "__main__":
    unittest.main()
