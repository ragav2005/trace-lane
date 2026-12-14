import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_dummy_train_step(seed: int = 42) -> float:
    set_deterministic_seed(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 3, kernel_size=1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 64, 64)
    y = torch.randint(0, 2, (2, 3, 64, 64)).float()

    for _ in range(3):
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimizer.step()
    return float(loss.item())


def test_seeded_dummy_run_reproducible():
    loss_1 = run_dummy_train_step(seed=42)
    loss_2 = run_dummy_train_step(seed=42)
    rel_diff = abs(loss_1 - loss_2) / max(abs(loss_1), 1e-8)
    assert rel_diff < 0.01, f"Seeded loss diverged: {loss_1} vs {loss_2}"


def test_lockbox_isolation():
    """Training code has no path to the test set: neither the lockbox nor the P5 test folder it came from."""
    root = Path(__file__).resolve().parent.parent
    for py_file in (root / "training").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8").lower()
        for word in ("lockbox", "p5_test"):
            assert word not in content, f"test-set reference forbidden inside training code: {py_file} ({word})"
