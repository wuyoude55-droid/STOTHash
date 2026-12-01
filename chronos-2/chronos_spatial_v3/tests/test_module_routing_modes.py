import sys
import unittest
from pathlib import Path

import torch


V3_DIR = Path(__file__).resolve().parents[1]
if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

from modeling import Chronos2SpatialConfig, HashRoutedPatchSpatialLayer


class ModuleRoutingModeTest(unittest.TestCase):
    def _layer(self, routing_mode: str) -> HashRoutedPatchSpatialLayer:
        config = Chronos2SpatialConfig(
            cross_mode="selective",
            routing_mode=routing_mode,
            hash_top_k=2,
            hash_code_dim=4,
            hash_hidden_dim=8,
            hash_position_limit=8,
            ot_pairs_per_sample=2,
            spatial_neighbor_chunk_size=2,
            direct_ot_query_chunk_size=2,
            direct_ot_candidate_chunk_size=2,
            dropout=0.0,
        )
        return HashRoutedPatchSpatialLayer(8, 16, 0.0, 0.1, config).train()

    def test_hash_mode_keeps_hash_encoder_and_auxiliary_loss(self):
        layer = self._layer("hash")
        output, _ = layer(torch.randn(2, 4, 4, 8))
        self.assertIsNotNone(layer.hash_encoder)
        self.assertEqual(tuple(output.shape), (2, 4, 4, 8))
        self.assertIsNotNone(layer.auxiliary_loss)
        self.assertTrue(torch.isfinite(layer.auxiliary_loss))
        (output.square().mean() + layer.auxiliary_loss).backward()
        self.assertIsNotNone(layer.hash_encoder.hash_projection.weight.grad)

    def test_dense_mode_bypasses_hash_encoder_and_uses_all_neighbors(self):
        layer = self._layer("dense")
        output, stats = layer(torch.randn(2, 4, 4, 8))
        self.assertIsNone(layer.hash_encoder)
        self.assertEqual(tuple(output.shape), (2, 4, 4, 8))
        self.assertTrue(torch.equal(stats["selected_count"], torch.full((2, 4), 3.0)))
        self.assertEqual(float(layer.auxiliary_loss.detach()), 0.0)
        (output.square().mean() + layer.auxiliary_loss).backward()
        self.assertIsNotNone(layer.q_proj.weight.grad)

    def test_direct_ot_mode_bypasses_hash_encoder_and_uses_top_k(self):
        layer = self._layer("direct_ot")
        output, stats = layer(torch.randn(2, 4, 4, 8))
        self.assertIsNone(layer.hash_encoder)
        self.assertEqual(tuple(output.shape), (2, 4, 4, 8))
        self.assertTrue(torch.equal(stats["selected_count"], torch.full((2, 4), 2.0)))
        self.assertEqual(float(layer.auxiliary_loss.detach()), 0.0)
        (output.square().mean() + layer.auxiliary_loss).backward()
        self.assertIsNotNone(layer.q_proj.weight.grad)

    def test_shared_otsa_initialization_is_mode_invariant(self):
        layers = []
        for mode in ("dense", "hash", "direct_ot"):
            torch.manual_seed(20260726)
            layers.append(self._layer(mode))
        reference = layers[0].state_dict()
        shared_keys = [
            key for key in reference
            if not key.startswith("hash_encoder.") and key != "routing_train_step"
        ]
        for layer in layers[1:]:
            state = layer.state_dict()
            for key in shared_keys:
                self.assertTrue(torch.equal(reference[key], state[key]), key)


if __name__ == "__main__":
    unittest.main()
