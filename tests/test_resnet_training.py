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
    import Resnet18 as training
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


def test_dataset_validates_phase_and_loads_multidot_names(raf_data):
    with pytest.raises(ValueError, match="phase"):
        training.RafDataSet(raf_data, "val")
    image, label = training.RafDataSet(raf_data, "test")[0]
    assert image.mode == "RGB"
    assert label == 0


def test_stratified_validation_excludes_official_test_and_uses_shared_normalization(raf_data):
    train, val = training.training_datasets(raf_data, val_fraction=0.34, seed=5)
    repeat_train, repeat_val = training.training_datasets(raf_data, val_fraction=0.34, seed=5)
    official_test = training.RafDataSet(raf_data, "test", training.evaluation_transform())
    assert train.indices == repeat_train.indices
    assert val.indices == repeat_val.indices
    assert set(train.indices).isdisjoint(val.indices)
    assert sorted(train.indices + val.indices) == list(range(21))
    for subset in (train, val):
        assert set(subset.dataset.label[subset.indices]) == set(range(7))
        assert all(path.name.startswith("train_") for path in subset.dataset.file_paths)
    assert all(path.name.startswith("test_") for path in official_test.file_paths)
    train_normalize = next(item for item in train.dataset.transform.transforms
                           if isinstance(item, training.transforms.Normalize))
    assert tuple(train_normalize.mean) == training.RGB_MEAN
    assert tuple(train_normalize.std) == training.RGB_STD
    val_image, _ = val[0]
    unnormalized, _ = training.RafDataSet(raf_data, "train")[val.indices[0]]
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


def test_final_test_follows_selection_and_resuming_preserves_training(raf_data, monkeypatch):
    class TinyModel(nn.Sequential):
        def __init__(self, num_class, pretrained):
            super().__init__(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_class))

        def forward(self, batch):
            assert batch.is_cuda and next(self.parameters()).is_cuda
            return super().forward(batch)

    args = argparse.Namespace(
        raf_path=raf_data, batch_size=4, lr=0.0125, workers=0, epochs=2,
        val_fraction=0.34, seed=5, checkpoint_dir=raf_data / "runs",
        resume=None, skip_test=False,
    )
    phases = []
    original_dataset = training.RafDataSet

    class ObservedDataset(original_dataset):
        def __init__(self, raf_path, phase, transform=None):
            phases.append(phase)
            if phase == "test":
                assert len(list(args.checkpoint_dir.glob("*/best.pth"))) > 0
            super().__init__(raf_path, phase, transform)

    monkeypatch.setattr(training, "ResNet18", TinyModel)
    monkeypatch.setattr(training, "RafDataSet", ObservedDataset)
    full = training.run_training(args)
    assert phases == ["train", "test"]
    full_state = torch.load(full / "last.pth", map_location="cpu", weights_only=True)
    assert full_state["iter"] == 2
    assert full_state["scheduler_state_dict"]["last_epoch"] == 2
    assert full_state["labels"] == training.LABELS
    assert full_state["normalization"] == {"mean": training.RGB_MEAN, "std": training.RGB_STD}
    assert (full / "best.pth").is_file()

    phases.clear()
    args.epochs, args.skip_test = 1, True
    partial = training.run_training(args)
    assert phases == ["train"]
    args.epochs = 2
    args.resume = partial / "last.pth"
    resumed = training.run_training(args)
    resumed_state = torch.load(resumed / "last.pth", map_location="cpu", weights_only=True)
    assert resumed_state["best_epoch"] == full_state["best_epoch"]
    assert resumed_state["validation"] == full_state["validation"]
    assert resumed_state["scheduler_state_dict"] == full_state["scheduler_state_dict"]
    for name, tensor in full_state["model_state_dict"].items():
        assert torch.equal(tensor, resumed_state["model_state_dict"][name]), name


def test_dan_matched_mode_uses_shared_baseline_protocol(monkeypatch):
    import dan_pro

    monkeypatch.setattr(sys, "argv", ["dan_pro.py", "--matched-baseline", "--num_head", "1", "--skip-test"])
    observed = {}

    def shared_protocol(args, *, model_factory, model_name):
        observed.update(args=vars(args), model_factory=model_factory, model_name=model_name)

    monkeypatch.setattr(training, "run_training", shared_protocol)
    dan_pro.run_training()
    assert observed["model_name"] == "DAN"
    assert observed["args"]["lr"] == 0.0125
    assert observed["args"]["val_fraction"] == 0.2
    assert observed["args"]["seed"] == 42
    assert observed["args"]["skip_test"] is True
    model = observed["model_factory"](num_class=7, pretrained=False).to("cuda:0").train()
    logits = model(torch.zeros(1, 3, 64, 64, device="cuda:0"))
    assert tuple(logits.shape) == (1, 7)
    assert all(module.training for module in model.modules() if isinstance(module, nn.BatchNorm1d))

    monkeypatch.setattr(sys, "argv", ["dan_pro.py"])
    assert dan_pro.parse_args().lr == 0.01
