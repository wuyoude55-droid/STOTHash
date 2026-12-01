import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


V3_DIR = Path(__file__).resolve().parents[1]
if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

from data import MultivarWindowDataset, get_dataset_config, load_matrix
import modeling
from modeling import Chronos2SpatialConfig, HashRoutedPatchSpatialLayer
from train_runner import detach_stats_to_cpu, summarize_stats


class RuntimeOptimizationTest(unittest.TestCase):
    def test_weather2k_has_distinct_numpy_dataset_registry_entry(self):
        config = get_dataset_config("weather", "Weather2K")
        self.assertEqual(config["dataset"], "Weather2K")
        self.assertEqual(Path(config["data_path"]).name, "weather2k_t_float32.npy")
        self.assertFalse(config["skip_first_col"])

    def test_numpy_data_formats_preserve_values_and_select_feature_zero(self):
        expected = np.arange(24, dtype=np.float32).reshape(6, 4)
        multi_feature = np.stack([expected, expected + 100.0], axis=-1)
        with tempfile.TemporaryDirectory() as directory:
            npy_path = Path(directory) / "weather2k.npy"
            npz_path = Path(directory) / "pems.npz"
            np.save(npy_path, expected)
            np.savez(npz_path, data=multi_feature.astype(np.float64))

            self.assertTrue(np.array_equal(load_matrix("weather", str(npy_path)), expected))
            self.assertTrue(np.array_equal(load_matrix("pems", str(npz_path)), expected))

    def test_zero_copy_windows_preserve_values_and_collated_batches(self):
        data = np.arange(48, dtype=np.float32).reshape(12, 4)
        dataset = MultivarWindowDataset(data, lookback_len=3, pred_len=2, starts=[0, 2])

        x, y = dataset[0]
        expected_x = torch.tensor(data[0:3].T, dtype=torch.float32)
        expected_y = torch.tensor(data[3:5].T, dtype=torch.float32)
        self.assertTrue(torch.equal(x, expected_x))
        self.assertTrue(torch.equal(y, expected_y))
        self.assertTrue(np.shares_memory(x.numpy(), data))
        self.assertTrue(np.shares_memory(y.numpy(), data))

        batch_x, batch_y = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        expected_batch_x = torch.stack(
            [torch.tensor(data[start : start + 3].T) for start in [0, 2]]
        )
        expected_batch_y = torch.stack(
            [torch.tensor(data[start + 3 : start + 5].T) for start in [0, 2]]
        )
        self.assertTrue(torch.equal(batch_x, expected_batch_x))
        self.assertTrue(torch.equal(batch_y, expected_batch_y))

    def test_detached_diagnostics_keep_summary_values_on_cpu(self):
        original = [
            {"metric": torch.tensor([[1.0, 2.0]])},
            {"metric": torch.tensor([[3.0], [4.0]])},
        ]
        expected = summarize_stats(original)
        moved = [detach_stats_to_cpu(item) for item in original]

        self.assertTrue(all(item["metric"].device.type == "cpu" for item in moved))
        self.assertEqual(summarize_stats(moved), expected)

    def test_ot_teacher_view_matches_previous_contiguous_input(self):
        config = Chronos2SpatialConfig(
            cross_mode="selective",
            hash_top_k=2,
            hash_code_dim=4,
            hash_hidden_dim=8,
            hash_position_limit=8,
            ot_pairs_per_sample=3,
            dropout=0.0,
        )
        layer = HashRoutedPatchSpatialLayer(
            hidden_size=8,
            intermediate_size=16,
            dropout=0.0,
            cross_residual_scale=0.1,
            config=config,
        )
        x = torch.randn(2, 5, 4, 8)
        teacher_view = x.detach().permute(0, 2, 1, 3)
        code = torch.randn(2, 4, 4, requires_grad=True)

        torch.manual_seed(1234)
        expected = layer._sampled_ot_hash_losses(teacher_view.contiguous(), code)
        torch.manual_seed(1234)
        actual = layer._sampled_ot_hash_losses(teacher_view, code)
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_in_place_self_mask_preserves_selected_values_and_gradients(self):
        config = Chronos2SpatialConfig(
            cross_mode="selective",
            hash_top_k=3,
            hash_code_dim=5,
            hash_hidden_dim=8,
            hash_position_limit=8,
            ot_pairs_per_sample=2,
            dropout=0.0,
        )
        layer = HashRoutedPatchSpatialLayer(8, 16, 0.0, 0.1, config).train()
        code_reference = torch.randn(2, 7, 5, requires_grad=True)
        code_actual = code_reference.detach().clone().requires_grad_(True)
        hard_reference = torch.where(code_reference >= 0, 1.0, -1.0)
        hard_actual = hard_reference.detach().clone()

        similarity = layer._pairwise_similarity(code_reference)
        eye = torch.eye(7, dtype=torch.bool).view(1, 7, 7)
        external = similarity.masked_fill(eye, -torch.inf)
        expected_indices = torch.topk(
            external,
            k=3,
            dim=-1,
            sorted=False,
        ).indices.detach()
        expected_similarity = torch.gather(similarity, -1, expected_indices)

        actual_indices, actual_similarity, *_ = layer._select_hash_neighbors(
            code_actual,
            hard_actual,
        )
        self.assertTrue(torch.equal(actual_indices, expected_indices))
        self.assertTrue(torch.equal(actual_similarity, expected_similarity))

        expected_similarity.square().sum().backward()
        actual_similarity.square().sum().backward()
        self.assertTrue(torch.equal(code_actual.grad, code_reference.grad))

    def test_loss_only_decode_skips_inverse_without_changing_gradients(self):
        class FakeChronos(nn.Module):
            def __init__(self):
                super().__init__()
                self.output_patch_embedding = nn.Linear(6, 12)
                self.instance_norm = SimpleNamespace(inverse=lambda values, _: values + 7.0)

            @staticmethod
            def _compute_loss(**kwargs):
                prediction = kwargs["quantile_preds"]
                target = kwargs["future_target"]
                return prediction.square().mean() + target.square().mean()

        fake_chronos = FakeChronos()
        dummy = SimpleNamespace(
            num_output_patches=2,
            num_quantiles=3,
            output_patch_size=4,
            chronos2=fake_chronos,
            _timer_start=lambda: None,
            _timer_stop=lambda *_: None,
        )
        embeds_reference = torch.randn(5, 2, 6, requires_grad=True)
        embeds_actual = embeds_reference.detach().clone().requires_grad_(True)
        target = torch.randn(5, 8)
        mask = torch.ones(5, 2, dtype=torch.bool)
        loc_scale = (torch.zeros(5, 1), torch.ones(5, 1))
        decode = modeling._BASE.Chronos2SpatialModel._decode_quantiles

        predictions, expected_loss = decode(
            dummy,
            embeds_reference,
            loc_scale,
            mask,
            target,
            return_predictions=True,
        )
        no_predictions, actual_loss = decode(
            dummy,
            embeds_actual,
            loc_scale,
            mask,
            target,
            return_predictions=False,
        )
        self.assertIsNotNone(predictions)
        self.assertIsNone(no_predictions)
        self.assertTrue(torch.equal(actual_loss, expected_loss))

        expected_loss.backward()
        actual_loss.backward()
        self.assertTrue(torch.equal(embeds_actual.grad, embeds_reference.grad))


if __name__ == "__main__":
    unittest.main()
