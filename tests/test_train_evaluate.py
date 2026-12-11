"""The training loop, the optimizer settings, scoring and both command-line
entry points. Data is synthetic, so the CIFAR-10 download is not needed."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import evaluate as evaluate_cli
from src import train as train_cli
from src.data import make_loader
from src.evaluate import evaluate
from src.models import MODELS, build_model, load_model, loss_function
from src.train import LEARNING_RATE, make_optimizer, train_one_epoch

from .helpers import WEIGHTS_DIR, synthetic_task


@pytest.mark.parametrize("name", ["feedforward", "cnn"])
def test_adam_updates_every_layer_of_the_feedforward_and_cnn(name: str) -> None:
    model = build_model(name)
    optimizer = make_optimizer(model)
    assert isinstance(optimizer, torch.optim.Adam)
    assert LEARNING_RATE == optimizer.defaults["lr"] == 0.001
    params = optimizer.param_groups[0]["params"]
    assert len(params) == len(list(model.parameters()))
    assert all(a is b for a, b in zip(params, model.parameters()))


def test_adam_updates_only_the_resnet18_head() -> None:
    model = build_model("resnet18", pretrained=False)
    params = make_optimizer(model).param_groups[0]["params"]
    assert len(params) == 2
    assert params[0] is model.fc.weight and params[1] is model.fc.bias


@pytest.mark.parametrize("name", list(MODELS))
def test_training_lowers_the_loss(name: str) -> None:
    torch.manual_seed(0)
    model = build_model(name, pretrained=False)
    loader = make_loader(synthetic_task(), batch_size=64, shuffle=True, seed=0)
    optimizer, loss_fn = make_optimizer(model), loss_function(name)
    losses = [train_one_epoch(model, loader, loss_fn, optimizer) for _ in range(3)]
    assert losses[-1] < losses[0]


def test_resnet18_backbone_stays_frozen_during_training() -> None:
    torch.manual_seed(0)
    model = build_model("resnet18", pretrained=False)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    loader = make_loader(synthetic_task(64), batch_size=32)
    train_one_epoch(model, loader, loss_function("resnet18"), make_optimizer(model))
    for name, p in model.named_parameters():
        changed = not torch.equal(before[name], p)
        assert changed == name.startswith("fc."), name


class EchoModel(nn.Module):
    """Test double: predicts the class number stored in each image's first pixel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.one_hot(x[:, 0, 0, 0].long(), 10).float()


def test_evaluate_averages_over_images_not_batches() -> None:
    predicted = torch.arange(10)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 0])  # the last two are wrong
    images = torch.zeros(10, 3, 32, 32)
    images[:, 0, 0, 0] = predicted.float()
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)  # batches of 4, 4, 2

    result = evaluate(EchoModel(), loader, nn.CrossEntropyLoss())

    assert (result.correct, result.total, result.accuracy) == (8, 10, 0.8)
    expected_loss = F.cross_entropy(F.one_hot(predicted, 10).float(), labels).item()
    assert result.loss == pytest.approx(expected_loss)
    assert result.per_class_accuracy["airplane"] == pytest.approx(1 / 3)
    assert result.per_class_accuracy["automobile"] == 1.0
    assert "ship" not in result.per_class_accuracy  # no ship images in this set


def test_train_command_saves_weights_and_history(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        train_cli, "load_train_val",
        lambda data_dir, download=False: (synthetic_task(256), synthetic_task(64, seed=1)),
    )
    out = tmp_path / "cnn.pth"
    history = train_cli.main(["--model", "cnn", "--epochs", "2", "--out", str(out), "--device", "cpu"])

    assert [row["epoch"] for row in history] == [1, 2]
    assert history[1]["train_loss"] < history[0]["train_loss"]
    assert json.loads(out.with_suffix(".history.json").read_text()) == history
    load_model("cnn", out)  # the saved state dict loads back strictly


def test_evaluate_command_scores_the_shipped_weights(tmp_path, monkeypatch, reference) -> None:
    # Label each stored input with the class the original model predicted,
    # so the shipped weights should score 100%.
    labels = reference["outputs"]["cnn"].argmax(dim=1)
    monkeypatch.setattr(
        evaluate_cli, "load_test",
        lambda data_dir, download=False, transform=None: TensorDataset(reference["inputs"], labels),
    )
    report = tmp_path / "result.json"
    result = evaluate_cli.main([
        "--model", "cnn", "--weights", str(WEIGHTS_DIR / "cifar10_custom_cnn.pth"),
        "--device", "cpu", "--json", str(report),
    ])
    assert (result.correct, result.total) == (8, 8)
    assert json.loads(report.read_text())["accuracy"] == 1.0
