"""The selectivity runs' tensor files (CSV and JSON go through analysis.files and
evaluation.cli_common.write_json). Every write creates its folder and prints the path."""

from pathlib import Path

import torch


def save_scores(payload: dict, path: Path) -> None:
    """torch.save of a run's scores.pt dict (tensors on CPU)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"wrote {path}")


def load_scores(path: Path) -> dict:
    """The dict written by save_scores."""
    return torch.load(path, map_location="cpu")
