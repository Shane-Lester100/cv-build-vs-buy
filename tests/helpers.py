"""Paths and synthetic data shared by the tests. Nothing here needs the
CIFAR-10 download."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"
FIXTURE = Path(__file__).parent / "fixtures" / "reference_outputs.pt"


def synthetic_task(n: int = 320, seed: int = 0) -> TensorDataset:
    """A small, learnable stand-in for CIFAR-10: each of the 10 classes is a
    fixed random 3x32x32 pattern, and every image is its class pattern plus
    noise. Training on it for a few epochs should lower the loss."""
    generator = torch.Generator().manual_seed(seed)
    patterns = torch.randn(10, 3, 32, 32, generator=generator)
    labels = torch.arange(n) % 10
    images = patterns[labels] + 0.5 * torch.randn(n, 3, 32, 32, generator=generator)
    return TensorDataset(images, labels)
