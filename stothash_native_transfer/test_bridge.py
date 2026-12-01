"""Small behavioral checks; real pretrained GPU checks live in run.py preflight."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from bridge import FrozenNative, NativeSTOTHash, adapter_config, reference_module


def small_bridge():
    model = NativeSTOTHash.__new__(NativeSTOTHash)
    nn.Module.__init__(model)
    model.config = adapter_config(96)
    core = reference_module("native_transfer_stothash", "modeling.py")
    model.spatial_encoder = core.HashRoutedPatchSpatialEncoder(
        hidden_size=8, intermediate_size=16, dropout=0., num_layers=2,
        cross_residual_scale=.1, config=model.config)
    model.adapter_enabled = True
    model._batch_shape = (2, 6)
    model.last_patch_shape = None
    model.quantile_levels = (.1, .5, .9)
    model.backbone = nn.Identity()
    model.backbone.input_patch_size = 32
    model.backbone.future_len = 320
    model.eval()
    return model


class BridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2024)
        torch.set_num_threads(2)

    def test_locked_adapter_configuration(self):
        cfg = adapter_config(96)
        self.assertEqual((cfg.hash_top_k, cfg.hash_code_dim, cfg.num_cross_layers), (4, 128, 2))
        self.assertEqual((cfg.ot_loss_weight, cfg.ot_rank_loss_weight), (.4, .1))
        self.assertEqual((cfg.hash_balance_loss_weight, cfg.hash_quantization_loss_weight,
                          cfg.hash_decorrelation_loss_weight), (.1, .1, .01))
        self.assertEqual(cfg.residual_mode, "zero_init")

    def test_frozen_stack_grad_scope_restores_readout_gradients(self):
        class CheckGrad(nn.Module):
            def forward(self, value):
                self.seen = torch.is_grad_enabled()
                return value * 2
        native = CheckGrad()
        wrapped = FrozenNative(native)
        readout = nn.Linear(2, 1)
        value = torch.ones(1, 2, requires_grad=True)
        encoded = wrapped(value)
        self.assertFalse(native.seen)
        self.assertFalse(encoded.requires_grad)
        readout(encoded).sum().backward()
        self.assertIsNotNone(readout.weight.grad)

    def test_zero_initialization_is_identity(self):
        model = small_bridge()
        patches = torch.randn(2, 5, 6, 8)
        self.assertTrue(torch.equal(model._adapt(patches), patches))

    def test_toto_restores_native_layout(self):
        model = small_bridge()
        hidden = torch.randn(2, 5, 6, 8).permute(0, 2, 1, 3)
        output = model._toto_hook(None, None, hidden)
        self.assertTrue(torch.equal(hidden, output))
        self.assertEqual(hidden.stride(), output.stride())

    def test_tirex_does_not_adapt_left_padding(self):
        model = small_bridge()
        with torch.no_grad():
            for layer in model.spatial_encoder.layers:
                layer.residual_gate.fill_(.1)
        hidden = torch.randn(12, 74, 8)
        output = model._tirex_hook(None, (hidden,))[0]
        self.assertTrue(torch.equal(output[:, :-18], hidden[:, :-18]))
        self.assertFalse(torch.equal(output[:, -18:], hidden[:, -18:]))
        self.assertEqual(model.last_patch_shape, [2, 18, 6, 8])

    def test_windows_do_not_share_adapter_messages(self):
        model = small_bridge()
        with torch.no_grad():
            for layer in model.spatial_encoder.layers:
                layer.residual_gate.fill_(.1)
            patches = torch.randn(2, 5, 6, 8)
            baseline = model._adapt(patches)[0].clone()
            patches[1] = patches[1] * 3 + 10
            altered = model._adapt(patches)[0]
        self.assertTrue(torch.equal(baseline, altered))

    def test_forecast_gradient_reaches_hash_bias(self):
        model = small_bridge()
        # Evaluation intentionally uses hard codes. The forecasting-gradient
        # path under test is the continuous-code training path.
        model.train()
        with torch.no_grad():
            for layer in model.spatial_encoder.layers:
                layer.residual_gate.fill_(.1)
        output = model._adapt(torch.randn(2, 5, 6, 8))
        (output * torch.randn_like(output)).sum().backward()
        norm = sum(float(p.grad.abs().sum()) for name, p in model.spatial_encoder.named_parameters()
                   if "hash_encoder" in name and p.grad is not None)
        self.assertGreater(norm, 0)

    def test_forecast_loss_uses_native_quantiles_and_chronos_reduction(self):
        model = small_bridge()
        context = torch.tensor([[[1., 2., 4., 5.]]])
        target = torch.tensor([[[3., 6.]]])
        prediction = torch.tensor([[[[2., 4.], [3., 5.], [4., 7.]]]])
        actual = model.forecasting_loss(context, target, prediction)
        loc = context.mean(-1, keepdim=True)
        scale = context.std(-1, keepdim=True, unbiased=False)
        y = torch.asinh((target - loc) / scale).unsqueeze(2)
        q = torch.asinh((prediction - loc.unsqueeze(2)) / scale.unsqueeze(2))
        tau = torch.tensor([.1, .5, .9]).view(1, 1, 3, 1)
        expected = (2 * torch.maximum(tau * (y - q), (tau - 1) * (y - q))).mean(-1).sum(-1).mean()
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
