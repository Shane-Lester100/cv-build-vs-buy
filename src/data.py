"""CIFAR-10 loading: transforms, the seeded 40k/10k/10k split, and data loaders.

Training images get random crops and flips. Validation and test images get a
fixed transform with no randomness. The original run applied the training
transform to every split, including the test set; see the README.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Scale each channel from [0, 1] to [-1, 1].
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

# 40,000 of the 50,000 training images are used for training and the other
# 10,000 for validation. The official 10,000-image test set is kept separate.
TRAIN_SIZE = 40_000
SPLIT_SEED = 7
BATCH_SIZE = 64


def train_transform() -> transforms.Compose:
    """Augmentation for training: pad by 4 pixels, take a random 32x32 crop,
    and flip half of the images left to right."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform() -> transforms.Compose:
    """Fixed transform for validation and test images: no augmentation."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def split_indices(
    n_total: int, n_train: int = TRAIN_SIZE, seed: int = SPLIT_SEED
) -> tuple[list[int], list[int]]:
    """Shuffle range(n_total) with a seeded generator and cut it into
    training and validation indices.

    This is the same permutation torch.utils.data.random_split draws for the
    same seed, so the split matches the original run image for image.
    """
    if not 0 < n_train < n_total:
        raise ValueError(f"n_train must be between 1 and {n_total - 1}, got {n_train}")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_total, generator=generator).tolist()
    return order[:n_train], order[n_train:]


class TransformedSubset(Dataset):
    """Selected items of a dataset, each image passed through `transform`.

    The training and validation splits share one copy of the training files
    but need different transforms, which a plain Subset cannot do.
    """

    def __init__(
        self, base: Dataset, indices: Sequence[int], transform: Optional[Callable] = None
    ) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        image, label = self.base[self.indices[i]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_train_val(
    data_dir: str | Path, download: bool = False, seed: int = SPLIT_SEED
) -> tuple[Dataset, Dataset]:
    """The 40,000-image training split (augmented) and the 10,000-image
    validation split (not augmented)."""
    full = datasets.CIFAR10(str(data_dir), train=True, download=download)
    train_idx, val_idx = split_indices(len(full), TRAIN_SIZE, seed)
    return (
        TransformedSubset(full, train_idx, train_transform()),
        TransformedSubset(full, val_idx, eval_transform()),
    )


def load_test(
    data_dir: str | Path, download: bool = False, transform: Optional[Callable] = None
) -> Dataset:
    """The official 10,000-image CIFAR-10 test set. Uses eval_transform()
    unless another transform is given."""
    return datasets.CIFAR10(
        str(data_dir), train=False, download=download,
        transform=transform if transform is not None else eval_transform(),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    seed: Optional[int] = None,
    num_workers: int = 0,
) -> DataLoader:
    """DataLoader with an optional seeded shuffle, so a run can be repeated."""
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        generator=generator, num_workers=num_workers,
    )
