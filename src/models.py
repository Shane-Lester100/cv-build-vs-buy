"""The three CIFAR-10 classifiers compared in the build-vs-buy study.

Every model follows the same small interface (`Classifier`): `forward` returns
one score per class and `predict` returns the winning class index. Layer names
match the state dicts saved by the original run, so those weight files load
into these classes with strict=True.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models
from torchvision.models.resnet import BasicBlock

NUM_CLASSES = 10


@runtime_checkable
class Classifier(Protocol):
    """The interface every model in the comparison provides."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class scores for a batch of images, shape (batch, 10)."""
        ...

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Index of the highest-scoring class for each image, shape (batch,)."""
        ...


class PredictMixin:
    """Adds `predict` to an nn.Module whose forward returns class scores."""

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Switch to eval mode (dropout off, stored batch-norm statistics)
        and return the index of the highest-scoring class for each image."""
        self.eval()
        return self(x).argmax(dim=1)


class FeedForwardBaseline(PredictMixin, nn.Module):
    """Fully connected baseline: 3072 -> 512 -> 128 -> 10.

    Each 3x32x32 image is flattened into 3,072 numbers, so the network gets no
    information about which pixels are next to each other. Returns
    log-probabilities.
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3 * 32 * 32, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.log_softmax(self.fc3(x), dim=1)


class CustomCNN(PredictMixin, nn.Module):
    """Three conv/pool blocks (32, 64 and 128 filters), then two fully
    connected layers.

    Each block is a 3x3 convolution with padding 1, a ReLU and 2x2 max pooling,
    so the feature maps shrink from 32x32 to 16x16, 8x8 and 4x4. Dropout
    (p=0.25) is applied before each fully connected layer. Returns
    log-probabilities.
    """

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, NUM_CLASSES)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in (self.conv1, self.conv2, self.conv3):
            x = self.pool(F.relu(conv(x)))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(self.dropout(x)))
        return F.log_softmax(self.fc2(self.dropout(x)), dim=1)


class FrozenResNet18(PredictMixin, models.ResNet):
    """ResNet-18 with a frozen backbone and a new, trainable 10-class head.

    pretrained=True starts the backbone from torchvision's ImageNet weights,
    which torchvision downloads (about 45 MB) on first use. Use
    pretrained=False before loading a saved state dict, since that replaces
    every weight anyway.

    Frozen means the backbone's weights get no gradient updates. Its
    batch-norm layers still update their running mean and variance whenever
    the model is in train mode, as they did in the original run. Returns raw
    class scores (logits), not log-probabilities.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__(BasicBlock, [2, 2, 2, 2])
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            self.load_state_dict(weights.get_state_dict(progress=True, check_hash=True))
        for param in self.parameters():
            param.requires_grad = False
        self.fc = nn.Linear(self.fc.in_features, NUM_CLASSES)


@dataclass(frozen=True)
class ModelSpec:
    """What the training and evaluation scripts need to know about a model."""

    label: str
    epochs: int  # epochs used in the original run
    weights_file: str  # file name used by the original run
    outputs_log_probs: bool  # True if the model ends in log_softmax


MODELS: dict[str, ModelSpec] = {
    "feedforward": ModelSpec("Feedforward baseline", 5, "cifar10_baseline_ff.pth", True),
    "cnn": ModelSpec("Custom CNN", 5, "cifar10_custom_cnn.pth", True),
    "resnet18": ModelSpec("Frozen ResNet-18", 3, "cifar10_resnet18.pth", False),
}


def build_model(name: str, pretrained: bool = False) -> nn.Module:
    """Create a model by name. `pretrained` only applies to resnet18."""
    if name == "feedforward":
        return FeedForwardBaseline()
    if name == "cnn":
        return CustomCNN()
    if name == "resnet18":
        return FrozenResNet18(pretrained=pretrained)
    raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")


def load_model(
    name: str, weights_path: str | Path, device: str | torch.device = "cpu"
) -> nn.Module:
    """Build a model and load a saved state dict into it, in eval mode.

    Loading is strict: every key and shape in the file must match the model.
    """
    model = build_model(name, pretrained=False)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def loss_function(name: str) -> nn.Module:
    """NLLLoss for the models that output log-probabilities, cross-entropy
    for ResNet-18, which outputs raw scores. Same choice as the original run."""
    return nn.NLLLoss() if MODELS[name].outputs_log_probs else nn.CrossEntropyLoss()


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters, optionally only those that receive gradients."""
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )
