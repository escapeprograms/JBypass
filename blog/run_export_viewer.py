"""Precompute the lite viewer's runs (needs the GPU).

    python -m blog.run_export_viewer [--config configs/run.yaml] [--model NAME] [--device cuda]
                                     [--blog_config configs/blog.yaml] [--viz_config configs/viz.yaml]

For each model in blog.yaml's `viewer.models` (one in memory at a time, base lens only), each example and
each condition: generate and score as the viewer does (viz.run.run_example), read out every layer
(viz.slice.run_slice, top-n ids plus full-vocabulary ranks of the pinned tokens only: the bridge's English
and single-token Chinese spellings and the answers), then write `viewer.data_file` as compact JSON with
the dictionary glosses of its foreign tokens (viz.yaml's `dictionary_file`; null = none). Prints one line
per run: model, condition, verdict, replay mismatches and the response.
"""

import argparse
import json
from pathlib import Path

from jlens.vis import SliceData

from blog.config import DEFAULT_BLOG_CONFIG, BlogConfig, ViewerExample, load_blog_config
from blog.viewer_export import run_record, viewer_glosses, viewer_meta, viewer_payload
from evaluation.cli_common import load_items
from evaluation.config import EvalConfig
from evaluation.data_loading import TwoHopItem
from model.cli import add_profile_args, resolve_profile
from viz.catalog import ModelChoice
from viz.cedict import Cedict, load_cedict
from viz.config import DEFAULT_VIZ_CONFIG, load_viz_config
from viz.run import run_example
from viz.session import Session, make_loader
from viz.slice import replay_mismatches, run_slice


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_profile_args(parser)
    parser.add_argument("--blog_config", type=Path, default=DEFAULT_BLOG_CONFIG, help="blog.yaml path")
    parser.add_argument("--viz_config", type=Path, default=DEFAULT_VIZ_CONFIG, help="viz.yaml path")
    return parser.parse_args(argv)


def example_items(examples: tuple[ViewerExample, ...], eval_cfg: EvalConfig) -> list[TwoHopItem]:
    """The configured examples' items, in order. ValueError for a name not in its dataset or a prompt
    field the item lacks."""
    items = []
    for example in examples:
        by_name = {it.name: it for it in load_items(example.dataset, eval_cfg)}
        if example.name not in by_name:
            raise ValueError(f"viewer example {example.name!r} is not in dataset {example.dataset!r}")
        item = by_name[example.name]
        if getattr(item, example.field, None) is None:
            raise ValueError(f"viewer example {example.name!r} has no prompt field {example.field!r}")
        items.append(item)
    return items


class Exporter:
    """Runs the configured grid and collects the records, the vocabulary and the readout shape."""

    def __init__(self, blog: BlogConfig, eval_cfg: EvalConfig, max_new_tokens: int):
        self.viewer = blog.viewer
        self.eval_cfg = eval_cfg
        self.max_new_tokens = max_new_tokens
        self.records: list[dict] = []
        self.vocab: dict[int, str] = {}
        self.bands: set[tuple[int, ...]] = set()
        self.vocab_sizes: set[int] = set()

    def run_model(self, js, model_key: str, items: list[TwoHopItem]) -> None:
        """Every example under every condition on one loaded model."""
        self.bands.add(tuple(js.band))
        for example, item in zip(self.viewer.examples, items, strict=True):
            for condition in self.viewer.conditions:
                self._run_one(js, model_key, item, example.field, condition.key)

    def _run_one(self, js, model_key: str, item: TwoHopItem, field: str, condition: str) -> None:
        result = run_example(js, item, field, condition, self.eval_cfg.seed, self.max_new_tokens)
        slice_data = run_slice(js, result, self.viewer.top_n, max_tracked=0)
        self._keep(run_record(slice_data, result, model_key), slice_data)
        verdict = "correct" if result.correct else "incorrect"
        print(f"{model_key:6} {item.name} {condition:13} {verdict:9} "
              f"mismatches={len(replay_mismatches(slice_data, result))} response={result.response_text!r}",
              flush=True)

    def _keep(self, record: dict, slice_data: SliceData) -> None:
        self.records.append(record)
        self.vocab.update(slice_data.vocab_fragment)
        self.vocab_sizes.add(int(slice_data.vocab_size))

    def payload(self, profile: str, cedict: Cedict | None) -> dict:
        """viewer.json; ValueError if the models disagree on the band or the vocabulary size."""
        if len(self.bands) != 1 or len(self.vocab_sizes) != 1:
            raise ValueError(f"models disagree: bands {self.bands}, vocab sizes {self.vocab_sizes}")
        meta = viewer_meta(profile, next(iter(self.bands)), self.viewer.top_n, next(iter(self.vocab_sizes)))
        models = [{"key": m.key, "label": m.label} for m in self.viewer.models]
        conditions = [{"key": c.key, "label": c.label} for c in self.viewer.conditions]
        return viewer_payload(self.records, self.vocab, viewer_glosses(self.vocab, cedict), meta, models,
                              conditions)


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(payload['runs'])} runs)")


def main() -> None:
    args = parse_args()
    run, profile = resolve_profile(args)
    blog = load_blog_config(args.blog_config)
    viz = load_viz_config(args.viz_config)
    eval_cfg = EvalConfig()  # TODO(debt-002): eval settings are the dataclass defaults, as in the viewer.
    items = example_items(blog.viewer.examples, eval_cfg)
    exporter = Exporter(blog, eval_cfg, run.generation.max_new_tokens)
    session = Session(make_loader(run, args.device))
    for model in blog.viewer.models:
        loaded = session.get(ModelChoice(profile.name, model.adapter))
        exporter.run_model(loaded.js, model.key, items)
    session.release()
    cedict = None if viz.dictionary_file is None else load_cedict(viz.dictionary_file)
    write_json(exporter.payload(profile.name, cedict), blog.viewer.data_file)


if __name__ == "__main__":
    main()
