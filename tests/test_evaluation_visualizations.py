import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def test_curves_read_legacy_and_current_epoch_summaries(tmp_path):
    from evaluation.plot_training_curves import read_epoch_metrics

    log = tmp_path / "training.log"
    log.write_text(
        "[Epoch 1] Training accuracy: 0.6250. Loss: 1.500. LR 0.012500\n"
        "[Epoch 1] Validation accuracy:0.7500. bacc:0.7000. Loss:1.000\n"
        "[Epoch 2] Training accuracy 0.8125, loss 0.8750, LR 0.012500. "
        "Validation accuracy 0.7500, balanced accuracy 0.6500, loss 0.7000. Best epoch 1.\n"
        "[Epoch 3] Training accuracy: 0.8750. Loss: 6.250e-1. LR 0.012500\n"
        "[Test, epoch 1] 8 samples. Accuracy 0.5000, balanced accuracy 0.4000, loss 2.0000.\n",
        encoding="utf-16",
    )

    assert read_epoch_metrics(log) == {
        "Training": {1: (0.625, 1.5), 2: (0.8125, 0.875), 3: (0.875, 0.625)},
        "Validation": {1: (0.75, 1.0), 2: (0.75, 0.7)},
    }


def test_curves_reject_conflicting_records_in_one_log(tmp_path):
    from evaluation.plot_training_curves import read_epoch_metrics

    log = tmp_path / "training.log"
    log.write_text(
        "[Epoch 1] Training accuracy: 0.5000. Loss: 2.000.\n"
        "[Epoch 1] Training accuracy: 0.6250. Loss: 1.500.\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="epoch 1"):
        read_epoch_metrics(log)


def test_confusion_matrix_keeps_all_classes_and_uses_true_rows():
    from evaluation.plot_confusion_matrix import evaluate_confusion_matrix

    class TupleOutput(nn.Module):
        def forward(self, inputs):
            assert inputs.is_cuda
            return inputs, None, None

    predictions = torch.nn.functional.one_hot(torch.tensor([2, 2, 0]), num_classes=7).float()
    targets = torch.tensor([0, 0, 2])
    loader = DataLoader(TensorDataset(predictions, targets), batch_size=2)

    matrix = evaluate_confusion_matrix(TupleOutput(), loader, torch.device("cuda:0"))
    expected = np.zeros((7, 7), dtype=int)
    expected[0, 2] = 2
    expected[2, 0] = 1
    np.testing.assert_array_equal(matrix, expected)


def test_grad_cam_uses_requested_logit_and_handles_zero_positive_activation():
    from evaluation.run_grad_cam import compute_grad_cam

    class ExampleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Identity()

        def forward(self, batch):
            pooled = self.features(batch).mean(dim=(-1, -2))
            return torch.cat((pooled, -pooled), dim=1)

    model = ExampleModel().to("cuda:0").eval()
    batch = torch.tensor([[[[0.0, 1.0], [2.0, 4.0]]]], device="cuda:0")
    heatmap, target, probabilities = compute_grad_cam(model, batch, model.features, None, (2, 2))
    assert target == probabilities.argmax().item() == 0
    np.testing.assert_allclose(heatmap, [[0, 0.25], [0.5, 1]])

    heatmap, target, _ = compute_grad_cam(model, batch, model.features, 1, (2, 2))
    assert target == 1
    np.testing.assert_array_equal(heatmap, np.zeros((2, 2)))
    assert not model.features._forward_hooks
