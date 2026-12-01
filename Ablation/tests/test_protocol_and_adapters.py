import sys
from pathlib import Path

import torch


ABLATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ABLATION_ROOT / "src"))

from ablation.protocol import TrainOnlyStandardizer, is_better_validation_checkpoint, standardized_mse_mae


def test_train_statistics_are_not_refitted_on_validation():
    train = torch.tensor([[1.0, 10.0], [3.0, 14.0]])
    validation = torch.tensor([[5.0, 18.0]])
    scaler = TrainOnlyStandardizer().fit(train)
    assert torch.allclose(scaler.transform(train).mean(0), torch.zeros(2))
    assert torch.allclose(scaler.transform(validation), torch.tensor([[3.0, 3.0]]))


def test_standardized_metrics_and_checkpoint_rule():
    metrics = standardized_mse_mae(torch.tensor([1.0, 3.0]), torch.tensor([0.0, 1.0]))
    assert metrics["mse"].item() == 2.5
    assert metrics["mae"].item() == 1.5
    assert is_better_validation_checkpoint(0.1, 0.2)
    assert not is_better_validation_checkpoint(0.2, 0.1)
