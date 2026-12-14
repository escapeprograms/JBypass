"""The analysis package's file reads and writes: word lists and JSON in, CSV (UTF-8), text, figures and
tensors out. Every write creates its folder and prints the path."""

import csv
import json
from pathlib import Path

import torch

from analysis.lens_cosine import LensComparison

FIGURE_DPI = 200


def read_word_list(path: Path) -> list[str]:
    """One word per line (UTF-8); blank lines and surrounding whitespace dropped."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(path: Path, header, rows) -> None:
    """A UTF-8 CSV with one header row (newline="" so the csv module controls line ends)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path}")


def read_csv(path: Path) -> list[list[str]]:
    """Every row of a UTF-8 CSV, header included, as strings."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def read_json(path: Path):
    """A UTF-8 JSON file, parsed."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def save_figure(fig, path: Path) -> None:
    """A matplotlib Figure as PNG at FIGURE_DPI, with the figure's own background colour."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGURE_DPI, facecolor=fig.get_facecolor())
    print(f"wrote {path}")


def save_comparison(cmp: LensComparison, path: Path) -> None:
    """torch.save of {layers, token_ids, cosine, norm_ratio}, so the figures can be redrawn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layers": cmp.layers, "token_ids": cmp.token_ids, "cosine": cmp.cosine,
                "norm_ratio": cmp.norm_ratio}, path)
    print(f"wrote {path}")


def load_comparison(path: Path) -> LensComparison:
    """The LensComparison written by save_comparison."""
    data = torch.load(path)
    return LensComparison(data["layers"], data["token_ids"], data["cosine"], data["norm_ratio"])
