"""Score saved weights on the CIFAR-10 test set (10,000 images).

    python -m src.evaluate --model cnn

By default the test images are only converted and normalized. Pass
--transform train to apply the training augmentation (random crop and flip)
to the test images instead. That is how the original run measured its
reported accuracies, so use it to reproduce them. The result then depends
on --seed, which sets the random crops and flips.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import BATCH_SIZE, CLASSES, eval_transform, load_test, make_loader, train_transform
from .models import MODELS, load_model, loss_function


@dataclass
class EvalResult:
    loss: float  # mean loss per image
    accuracy: float  # correct / total
    correct: int
    total: int
    per_class_accuracy: dict[str, float] = field(default_factory=dict)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str = "cpu"
) -> EvalResult:
    """Loss and accuracy over every image in `loader`.

    Both are averaged per image, so a short final batch counts only as much
    as the images in it.
    """
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    hits = torch.zeros(len(CLASSES), dtype=torch.long)
    counts = torch.zeros(len(CLASSES), dtype=torch.long)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss_sum += loss_fn(outputs, labels).item() * labels.size(0)
        is_correct = (outputs.argmax(dim=1) == labels).cpu()
        labels = labels.cpu()
        correct += int(is_correct.sum())
        total += labels.size(0)
        counts += torch.bincount(labels, minlength=len(CLASSES))
        hits += torch.bincount(labels[is_correct], minlength=len(CLASSES))
    per_class = {
        name: hits[i].item() / counts[i].item()
        for i, name in enumerate(CLASSES)
        if counts[i] > 0
    }
    return EvalResult(loss_sum / total, correct / total, correct, total, per_class)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score saved weights on the CIFAR-10 test set.")
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument(
        "--weights", type=Path,
        help="state dict to load (default: weights/<the original run's file name>)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--download", action="store_true",
        help="download CIFAR-10 (about 170 MB) into --data-dir if it is not there",
    )
    parser.add_argument(
        "--transform", choices=("eval", "train"), default="eval",
        help="eval (default): no augmentation. train: random crop and flip, "
             "as the original run applied at test time",
    )
    parser.add_argument("--seed", type=int, default=7, help="random seed for --transform train")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json", type=Path, help="also write the results to this JSON file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> EvalResult:
    args = parse_args(argv)
    spec = MODELS[args.model]
    weights = args.weights or Path("weights") / spec.weights_file
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights} (see the README to create them)")

    model = load_model(args.model, weights, device=args.device)
    transform = train_transform() if args.transform == "train" else eval_transform()
    test_set = load_test(args.data_dir, download=args.download, transform=transform)
    loader = make_loader(test_set, args.batch_size)
    # Seed right before scoring, so a given --seed always draws the same
    # crops and flips. It has no effect with the default eval transform.
    torch.manual_seed(args.seed)
    result = evaluate(model, loader, loss_function(args.model), args.device)

    print(f"{spec.label}: {weights}")
    print(f"Test images: {result.total:,}  (transform: {args.transform})")
    print(f"Accuracy:    {result.accuracy:.2%}  ({result.correct:,} correct)")
    print(f"Loss:        {result.loss:.4f}")
    print("Accuracy by class:")
    for name, acc in result.per_class_accuracy.items():
        print(f"  {name:<11} {acc:7.2%}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "model": args.model,
            "weights": str(weights),
            "transform": args.transform,
            "seed": args.seed,
            **asdict(result),
        }
        args.json.write_text(json.dumps(record, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
