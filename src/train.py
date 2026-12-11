"""Train one of the three models with the original run's settings.

    python -m src.train --model cnn --download

Defaults follow the original run: Adam with learning rate 0.001, batch size
64, 5 epochs for the feedforward and CNN models and 3 for ResNet-18, and the
seeded 40,000 / 10,000 train/validation split. Unlike the original, it also
reports validation loss and accuracy after every epoch.

Weights are saved to runs/ by default, so a new run never overwrites the
original weights in weights/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset

from .data import BATCH_SIZE, SPLIT_SEED, load_train_val, make_loader
from .evaluate import evaluate
from .models import MODELS, build_model, count_parameters, loss_function

LEARNING_RATE = 1e-3


def make_optimizer(model: nn.Module, lr: float = LEARNING_RATE) -> optim.Optimizer:
    """Adam over the parameters that receive gradients: every layer of the
    feedforward and CNN models, but only the new head of the frozen ResNet-18."""
    return optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    device: str = "cpu",
) -> float:
    """One pass over the training data. Returns the mean loss per batch."""
    # Train mode turns dropout on and lets batch-norm layers update their
    # running statistics, including those in ResNet-18's frozen backbone.
    model.train()
    running_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(loader)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 classifier.")
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--epochs", type=int, help="default: the original run's count (5, 5 or 3)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--download", action="store_true",
        help="download CIFAR-10 (about 170 MB) into --data-dir if it is not there",
    )
    parser.add_argument(
        "--out", type=Path,
        help="where to save the state dict (default: runs/<the original run's file name>)",
    )
    parser.add_argument(
        "--seed", type=int, default=SPLIT_SEED,
        help="seed for weight initialization, shuffling and augmentation",
    )
    parser.add_argument(
        "--limit", type=int,
        help="train on only the first N images of the training split (for a quick check)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    args = parse_args(argv)
    spec = MODELS[args.model]
    epochs = args.epochs or spec.epochs
    out = args.out or Path("runs") / spec.weights_file

    torch.manual_seed(args.seed)
    train_set, val_set = load_train_val(args.data_dir, download=args.download)
    if args.limit:
        train_set = Subset(train_set, range(min(args.limit, len(train_set))))
    train_loader = make_loader(train_set, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = make_loader(val_set, args.batch_size)

    model = build_model(args.model, pretrained=True).to(args.device)
    loss_fn = loss_function(args.model)
    optimizer = make_optimizer(model, args.lr)
    print(
        f"{spec.label}: {count_parameters(model, trainable_only=True):,} trainable of "
        f"{count_parameters(model):,} parameters. {len(train_set):,} training and "
        f"{len(val_set):,} validation images, {epochs} epochs."
    )

    history = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, args.device)
        val = evaluate(model, val_loader, loss_fn, args.device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val.loss,
            "val_accuracy": val.accuracy,
        })
        print(
            f"epoch {epoch}/{epochs}  train loss {train_loss:.4f}  "
            f"val loss {val.loss:.4f}  val accuracy {val.accuracy:.2%}  "
            f"({time.time() - start:.0f}s)"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    out.with_suffix(".history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Saved {out}")
    return history


if __name__ == "__main__":
    main()
