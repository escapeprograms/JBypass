"""Write an "asserted" provenance sidecar (<lens>.json) for a lens fitted before sidecars
existed, on your word that it was fitted with jspace.fit_lens on this model and adapter.
Loads no model; reads the lens file on CPU to check its prompt count.

python -m jspace.run_stamp_lens --lens lenses/mclamp.pt --adapter runs/mclamp --n_prompts 100
python -m jspace.run_stamp_lens --lens lenses/qwen3-1.7b.pt --n_prompts 100     # base model
"""

import argparse
from pathlib import Path

import jlens

from jspace.config import JSpaceConfig, jspace_config
from jspace.fit_lens import fit_recipe
from jspace.provenance import ASSERTED, LensProvenance, provenance_for, sidecar_path, write_provenance
from model.cli import add_profile_args, resolve_profile
from model.lora import adapter_weights_file, saved_profile


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_profile_args(p)
    p.add_argument("--lens", type=Path, required=True, help="lens .pt file without a sidecar")
    p.add_argument("--adapter", type=Path, default=None, help="adapter folder the lens was fitted on; none = base")
    p.add_argument("--n_prompts", type=int, required=True, help="prompt count of the fit (checked against the lens)")
    return p.parse_args()


def check_stampable(lens_file: Path, profile: str, adapter_dir: Path | None, n_prompts: int) -> None:
    """Raise unless the lens file exists without a sidecar, holds `n_prompts` prompts, and the
    adapter (if any) was saved from `profile` and not rewritten after the lens was saved."""
    if not lens_file.is_file():
        raise FileNotFoundError(f"no lens file at {lens_file}")
    if sidecar_path(lens_file).exists():
        raise FileExistsError(f"{lens_file} already has a provenance sidecar {sidecar_path(lens_file)}")
    stored = jlens.JacobianLens.load(str(lens_file)).n_prompts
    if stored != n_prompts:
        raise ValueError(f"{lens_file} was fitted on {stored} prompts, not --n_prompts {n_prompts}")
    if adapter_dir is not None:
        _check_adapter(lens_file, profile, adapter_dir)


def _check_adapter(lens_file: Path, profile: str, adapter_dir: Path) -> None:
    saved = saved_profile(adapter_dir)
    if saved != profile:
        raise ValueError(f"adapter {adapter_dir} was saved from {saved!r}, not {profile!r}")
    weights = adapter_weights_file(adapter_dir)
    if weights.stat().st_mtime > lens_file.stat().st_mtime:
        raise ValueError(f"{weights} is newer than {lens_file}: the adapter was retrained after the fit; "
                         f"refit the lens instead of stamping it")


def stamp_lens(lens_file: Path, profile: str, adapter_dir: Path | None, n_prompts: int,
               cfg: JSpaceConfig) -> LensProvenance:
    """Check the lens (check_stampable), then write and return its "asserted" provenance
    (recipe: jspace.fit_lens's corpus and cfg.fit_max_seq_len, with `n_prompts`)."""
    check_stampable(lens_file, profile, adapter_dir, n_prompts)
    prov = provenance_for(profile, adapter_dir, fit_recipe(cfg, n_prompts), ASSERTED)
    write_provenance(lens_file, prov)
    return prov


def main():
    args = parse_args()
    run, profile = resolve_profile(args)
    prov = stamp_lens(args.lens, profile.name, args.adapter, args.n_prompts, jspace_config(run))
    print(f"wrote {sidecar_path(args.lens)}: {prov}")


if __name__ == "__main__":
    main()
