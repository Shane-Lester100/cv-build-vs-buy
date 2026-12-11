"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
import torch

from .helpers import FIXTURE


@pytest.fixture(scope="session")
def reference() -> dict:
    """Inputs and outputs recorded from the original model classes with the
    weights in weights/ (see the fixture's "note" field)."""
    return torch.load(FIXTURE, weights_only=True)
