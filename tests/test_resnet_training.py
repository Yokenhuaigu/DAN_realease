import argparse
import importlib
import sys
import warnings

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn

warning_dispatcher = warnings.warn
try:
    import training.train_resnet18 as training
finally:
    warnings.warn = warning_dispatcher


@pytest.fixture
def raf_data(tmp_path):
    aligned = tmp_path / "Image" / "aligned"
    aligned.mkdir(parents=True)
    label_dir = tmp_path / "EmoLabel"
    label_dir.mkdir()
    rows = []
    for label in range(1, 8):
        for phase, count in (("train", 3), ("test", 1)):
            for index in range(count):
                name = f"{phase}_{label}.{index}"
                rows.append(f"{name}.jpg {label}\n")
                Image.new("RGB", (8, 8), (label * 24, index * 36, 128)).save(
                    aligned / f"{name}_aligned.jpg"
                )
    (label_dir / "list_patition_label.txt").write_text("".join(rows), encoding="utf-8")
    return tmp_path


def test_import_preserves_warning_dispatch():
    dispatcher = warnings.warn
    try:
        importlib.reload(training)
        assert warnings.warn is dispatcher
    finally:
        warnings.warn = dispatcher


def test_dataset_loads_multidot_names(raf_data):
    image, label = training.RafDataSet(raf_data, "test")[0]
    assert image.mode == "RGB"
    assert label == 0


def test_training_uses_full_official_train_and_validates_on_official_test(raf_data):
    train, val = training.training_datasets(raf_data)
    assert len(train) == 21
    assert len(val) == 7
    assert all(path.name.startswith("train_") for path in train.file_paths)
    assert all(path.name.startswith("test_") for path in val.file_paths)
    train_normalize = next(item for item in train.transform.transforms
                           if isinstance(item, training.transforms.Normalize))
    assert tuple(train_normalize.mean) == training.RGB_MEAN
    assert tuple(train_normalize.std) == training.RGB_STD
    val_image, _ = val[0]
    unnormalized, _ = training.RafDataSet(raf_data, "test")[0]
    rgb = torch.tensor(np.array(unnormalized)[0, 0], dtype=torch.float32) / 255
    assert torch.allclose(
        val_image[:, 112, 112],
        (rgb - torch.tensor(training.RGB_MEAN)) / torch.tensor(training.RGB_STD),
    )


def test_evaluation_weights_short_last_batch_by_sample_count():
    scores = torch.tensor([[5.0, 0.0], [0.0, 5.0], [0.0, 12.0]])
    labels = torch.tensor([0, 1, 0])
    batches = [(scores[:2], labels[:2]), (scores[2:], labels[2:])]
    criterion = nn.CrossEntropyLoss()
    result = training.run_epoch(nn.Identity(), batches, criterion, "cuda:0")
    assert result["loss"] == pytest.approx(criterion(scores, labels).item())
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["balanced_accuracy"] == balanced_accuracy_score(labels, scores.argmax(1))


def test_sgd_uses_one_learning_rate_and_decays_after_every_ten_epochs():
    parameters = nn.Linear(3, 7).parameters()
    optimizer, scheduler = training.make_optimizer_and_scheduler(parameters, training.DEFAULT_LR)
    assert len(optimizer.param_groups) == 1
    learning_rates = []
    for _ in range(40):
        learning_rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    expected = [0.0125] * 10 + [0.00125] * 10 + [0.000125] * 10 + [0.0000125] * 10
    assert learning_rates == pytest.approx(expected)


class TinyModel(nn.Sequential):
    def __init__(self, num_class, pretrained):
        super().__init__(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_class))

    def forward(self, batch):
        assert batch.is_cuda and next(self.parameters()).is_cuda
        return super().forward(batch)


def test_validation_runs_each_epoch_and_resuming_preserves_training(raf_data, monkeypatch):
    args = argparse.Namespace(
        raf_path=raf_data, batch_size=4, lr=0.0125, workers=0, epochs=2,
        seed=5, checkpoint_dir=raf_data / "runs", resume=None, skip_test=False,
    )
    phases = []
    run_epoch = training.run_epoch

    def observed_epoch(model, loader, *args, **kwargs):
        phases.append(loader.dataset.phase)
        return run_epoch(model, loader, *args, **kwargs)

    monkeypatch.setattr(training, "ResNet18", TinyModel)
    monkeypatch.setattr(training, "run_epoch", observed_epoch)
    full = training.run_training(args)
    assert phases == ["train", "test", "train", "test"]
    full_state = torch.load(full / "last.pth", map_location="cpu", weights_only=True)
    assert full_state["iter"] == 2
    assert full_state["validation_split"] == "test"
    assert full_state["scheduler_state_dict"]["last_epoch"] == 2
    assert full_state["labels"] == training.LABELS
    assert full_state["normalization"] == {"mean": training.RGB_MEAN, "std": training.RGB_STD}
    assert (full / "best.pth").is_file()

    phases.clear()
    args.epochs, args.skip_test = 1, True
    partial = training.run_training(args)
    assert phases == ["train", "test"]
    args.epochs = 2
    args.resume = partial / "last.pth"
    resumed = training.run_training(args)
    resumed_state = torch.load(resumed / "last.pth", map_location="cpu", weights_only=True)
    assert resumed_state["best_epoch"] == full_state["best_epoch"]
    assert resumed_state["validation"] == full_state["validation"]
    assert resumed_state["scheduler_state_dict"] == full_state["scheduler_state_dict"]
    for name, tensor in full_state["model_state_dict"].items():
        assert torch.equal(tensor, resumed_state["model_state_dict"][name]), name


def test_resuming_revalidates_legacy_best_checkpoint(raf_data, monkeypatch):
    args = argparse.Namespace(
        raf_path=raf_data, batch_size=4, lr=0.0125, workers=0, epochs=1,
        seed=5, checkpoint_dir=raf_data / "runs", resume=None, skip_test=True,
    )
    monkeypatch.setattr(training, "ResNet18", TinyModel)
    original = training.run_training(args)
    args.resume = original / "last.pth"
    legacy = torch.load(args.resume, map_location="cpu", weights_only=True)
    official_test_metrics = legacy["best_validation"]
    legacy.pop("validation_split")
    legacy["best_validation"] = {"accuracy": 1.0, "balanced_accuracy": 1.0, "loss": 0.0}
    torch.save(legacy, args.resume)

    resumed = training.run_training(args)
    best = torch.load(resumed / "best.pth", map_location="cpu", weights_only=True)
    assert best["validation_split"] == "test"
    assert best["validation"] == best["best_validation"] == official_test_metrics


def test_dan_matched_mode_uses_shared_baseline_protocol(monkeypatch):
    from training import train_dan as dan_pro

    monkeypatch.setattr(sys, "argv", ["train_dan.py", "--matched-baseline", "--num_head", "1", "--skip-test"])
    observed = {}

    def shared_protocol(args, *, model_factory, model_name):
        observed.update(args=vars(args), model_factory=model_factory, model_name=model_name)

    monkeypatch.setattr(training, "run_training", shared_protocol)
    dan_pro.run_training()
    assert observed["model_name"] == "DAN"
    assert observed["args"]["lr"] == 0.0125
    assert "val_fraction" not in observed["args"]
    assert observed["args"]["seed"] == 42
    assert observed["args"]["skip_test"] is True
    model = observed["model_factory"](num_class=7, pretrained=False).to("cuda:0").train()
    logits = model(torch.zeros(1, 3, 64, 64, device="cuda:0"))
    assert tuple(logits.shape) == (1, 7)
    assert all(module.training for module in model.modules() if isinstance(module, nn.BatchNorm1d))

    monkeypatch.setattr(sys, "argv", ["train_dan.py"])
    assert dan_pro.parse_args().lr == training.DEFAULT_LR
