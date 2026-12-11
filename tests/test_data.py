"""Transforms, the seeded train/validation split and the data loaders.

These use small synthetic images, so the CIFAR-10 download is not needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import TensorDataset, random_split
from torchvision import transforms

from src.data import (
    BATCH_SIZE,
    SPLIT_SEED,
    TRAIN_SIZE,
    TransformedSubset,
    eval_transform,
    make_loader,
    split_indices,
    train_transform,
)


def fake_image(seed: int) -> Image.Image:
    """A random 32x32 RGB image, the same size and type CIFAR-10 returns."""
    pixels = np.random.default_rng(seed).integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_split_is_40k_train_10k_validation_with_no_overlap() -> None:
    train_idx, val_idx = split_indices(50_000)
    assert (len(train_idx), len(val_idx)) == (TRAIN_SIZE, 10_000) == (40_000, 10_000)
    assert set(train_idx).isdisjoint(val_idx)
    assert set(train_idx) | set(val_idx) == set(range(50_000))


def test_original_run_settings() -> None:
    assert SPLIT_SEED == 7
    assert BATCH_SIZE == 64


def test_split_matches_random_split_with_the_original_seed() -> None:
    # The original run split the 50,000 training images with random_split
    # and a generator seeded with 7.
    train_part, val_part = random_split(
        range(50_000), [40_000, 10_000], generator=torch.Generator().manual_seed(7)
    )
    train_idx, val_idx = split_indices(50_000)
    assert train_idx == list(train_part.indices)
    assert val_idx == list(val_part.indices)


def test_split_rejects_impossible_sizes() -> None:
    with pytest.raises(ValueError):
        split_indices(100, n_train=100)


def test_train_transform_settings() -> None:
    crop, flip, to_tensor, normalize = train_transform().transforms
    assert isinstance(crop, transforms.RandomCrop)
    assert crop.size == (32, 32) and crop.padding == 4
    assert isinstance(flip, transforms.RandomHorizontalFlip) and flip.p == 0.5
    assert isinstance(to_tensor, transforms.ToTensor)
    assert isinstance(normalize, transforms.Normalize)
    assert tuple(normalize.mean) == tuple(normalize.std) == (0.5, 0.5, 0.5)


def test_eval_transform_only_scales_pixels_to_minus_one_one() -> None:
    image = fake_image(0)
    first, second = eval_transform()(image), eval_transform()(image)
    assert torch.equal(first, second)
    expected = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255 * 2 - 1
    torch.testing.assert_close(first, expected)


def test_train_transform_is_random_but_repeatable_with_a_seed() -> None:
    image = fake_image(1)

    def draws(seed: int) -> list[torch.Tensor]:
        torch.manual_seed(seed)
        return [train_transform()(image) for _ in range(6)]

    first = draws(3)
    assert first[0].shape == (3, 32, 32)
    assert any(not torch.equal(first[0], other) for other in first[1:])
    assert all(torch.equal(a, b) for a, b in zip(first, draws(3)))


def test_each_split_uses_its_own_transform() -> None:
    base = [(fake_image(i), i % 10) for i in range(6)]
    train_split = TransformedSubset(base, [0, 2, 4], train_transform())
    val_split = TransformedSubset(base, [1, 3, 5], eval_transform())
    assert (len(train_split), len(val_split)) == (3, 3)

    image, label = val_split[1]
    assert label == 3
    assert torch.equal(image, eval_transform()(base[3][0]))
    assert train_split[0][0].shape == (3, 32, 32)


def test_seeded_shuffle_gives_the_same_order_every_time() -> None:
    dataset = TensorDataset(torch.zeros(20, 1), torch.arange(20))

    def order(seed: int) -> list[int]:
        loader = make_loader(dataset, batch_size=8, shuffle=True, seed=seed)
        return [int(label) for _, labels in loader for label in labels]

    assert order(5) == order(5)
    assert sorted(order(5)) == list(range(20))
    assert order(5) != list(range(20))
