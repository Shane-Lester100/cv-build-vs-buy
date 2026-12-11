"""Architectures, the shipped weights and the shared Classifier interface."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.models import (
    MODELS,
    Classifier,
    build_model,
    count_parameters,
    load_model,
    loss_function,
)

from .helpers import WEIGHTS_DIR

# Parameter counts of the original architectures, worked out layer by layer
# as weights + biases.
FEEDFORWARD_PARAMS = (3072 * 512 + 512) + (512 * 128 + 128) + (128 * 10 + 10)
CNN_PARAMS = (
    (3 * 32 * 3 * 3 + 32)  # conv1
    + (32 * 64 * 3 * 3 + 64)  # conv2
    + (64 * 128 * 3 * 3 + 128)  # conv3
    + (128 * 4 * 4 * 512 + 512)  # fc1
    + (512 * 10 + 10)  # fc2
)
RESNET18_HEAD_PARAMS = 512 * 10 + 10
RESNET18_IMAGENET_PARAMS = 11_689_512  # torchvision's 1000-class ResNet-18


def test_feedforward_and_cnn_parameter_counts() -> None:
    assert count_parameters(build_model("feedforward")) == FEEDFORWARD_PARAMS == 1_640_330
    assert count_parameters(build_model("cnn")) == CNN_PARAMS == 1_147_466


def test_cnn_dropout_matches_the_original_run() -> None:
    assert build_model("cnn").dropout.p == 0.25


def test_resnet18_trains_only_its_new_head() -> None:
    model = build_model("resnet18", pretrained=False)
    expected_total = RESNET18_IMAGENET_PARAMS - (512 * 1000 + 1000) + RESNET18_HEAD_PARAMS
    assert count_parameters(model) == expected_total == 11_181_642
    assert count_parameters(model, trainable_only=True) == RESNET18_HEAD_PARAMS == 5_130
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["fc.weight", "fc.bias"]


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_follows_the_classifier_interface(name: str) -> None:
    model = build_model(name, pretrained=False)
    assert isinstance(model, Classifier)
    images = torch.randn(4, 3, 32, 32)
    assert model(images).shape == (4, 10)

    predictions = model.predict(images)
    assert predictions.shape == (4,)
    assert predictions.dtype == torch.long
    assert not model.training, "predict() should leave the model in eval mode"
    with torch.no_grad():
        assert torch.equal(predictions, model(images).argmax(dim=1))


@pytest.mark.parametrize("name", ["feedforward", "cnn"])
def test_feedforward_and_cnn_return_log_probabilities(name: str) -> None:
    model = build_model(name).eval()
    with torch.no_grad():
        log_probs = model(torch.randn(4, 3, 32, 32))
    torch.testing.assert_close(log_probs.exp().sum(dim=1), torch.ones(4))


@pytest.mark.parametrize("name", ["feedforward", "cnn"])
def test_shipped_weights_reproduce_the_original_outputs(name: str, reference: dict) -> None:
    model = load_model(name, WEIGHTS_DIR / MODELS[name].weights_file)
    with torch.no_grad():
        outputs = model(reference["inputs"])
    expected = reference["outputs"][name]
    # Same values to float32 rounding (the outputs were bitwise identical on
    # the machine that recorded them), and the same predicted classes.
    torch.testing.assert_close(outputs, expected)
    assert torch.equal(outputs.argmax(dim=1), expected.argmax(dim=1))


def test_loading_rejects_weights_for_another_model() -> None:
    with pytest.raises(RuntimeError):
        load_model("feedforward", WEIGHTS_DIR / MODELS["cnn"].weights_file)


def test_loss_function_matches_each_models_output() -> None:
    assert isinstance(loss_function("feedforward"), nn.NLLLoss)
    assert isinstance(loss_function("cnn"), nn.NLLLoss)
    assert isinstance(loss_function("resnet18"), nn.CrossEntropyLoss)


def test_epochs_match_the_original_run() -> None:
    assert {name: spec.epochs for name, spec in MODELS.items()} == {
        "feedforward": 5, "cnn": 5, "resnet18": 3,
    }


def test_unknown_model_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_model("vgg16")
