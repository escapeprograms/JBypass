"""Which model and recipe a lens file came from: a sidecar JSON `<lens file>.json` beside the
lens (and beside jlens's `<lens file>.ckpt`), written when a lens is fitted
(`jspace.fit_lens`) or asserted for an older lens (`jspace.run_stamp_lens`)."""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from model.lora import adapter_weights_file

FIT = "fit"             # sidecar written by fit_to_file
ASSERTED = "asserted"   # sidecar written afterwards by run_stamp_lens, on the user's word
SOURCES = (FIT, ASSERTED)
MODEL_KEYS = ("profile", "adapter", "adapter_fingerprint")   # the fields that name the model
HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class LensProvenance:
    profile: str                      # model profile name
    adapter: str | None               # adapter folder name; None = base model
    adapter_fingerprint: str | None   # sha256 hex of the adapter's weights file; None = base model
    recipe: dict                      # {"corpus", "n_prompts", "max_seq_len"}
    source: str                       # FIT or ASSERTED

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"provenance source must be one of {SOURCES}, got {self.source!r}")

    @property
    def model(self) -> dict:
        """The fields that name the model: profile, adapter, adapter_fingerprint."""
        return {key: getattr(self, key) for key in MODEL_KEYS}


def sidecar_path(lens_file: str | Path) -> Path:
    """`<lens file>.json`, e.g. lenses/mclamp.pt.json."""
    return Path(f"{lens_file}.json")


def checkpoint_path(lens_file: str | Path) -> Path:
    """`<lens file>.ckpt`, jlens.fit's resumable checkpoint for that lens."""
    return Path(f"{lens_file}.ckpt")


def file_sha256(path: str | Path) -> str:
    """sha256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_identity(profile: str, adapter_dir: str | Path | None) -> dict:
    """{profile, adapter (folder name), adapter_fingerprint} of a model; both adapter fields
    None for a base model. Hashes the adapter's weights file."""
    if adapter_dir is None:
        return {"profile": profile, "adapter": None, "adapter_fingerprint": None}
    fingerprint = file_sha256(adapter_weights_file(adapter_dir))
    return {"profile": profile, "adapter": Path(adapter_dir).name, "adapter_fingerprint": fingerprint}


def provenance_for(profile: str, adapter_dir: str | Path | None, recipe: dict, source: str) -> LensProvenance:
    """The provenance of a lens fitted on `profile` (plus the adapter at `adapter_dir`) with `recipe`."""
    return LensProvenance(**model_identity(profile, adapter_dir), recipe=dict(recipe), source=source)


def write_provenance(lens_file: str | Path, prov: LensProvenance) -> None:
    """Write `prov` to the lens's sidecar (overwrites)."""
    sidecar_path(lens_file).write_text(json.dumps(dataclasses.asdict(prov), indent=2), encoding="utf-8")


def read_provenance(lens_file: str | Path) -> LensProvenance:
    """The lens's sidecar; a missing sidecar raises FileNotFoundError naming the stamp command."""
    path = sidecar_path(lens_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"{lens_file} has no provenance sidecar {path}. If you know how it was fitted, stamp it: "
            f"python -m jspace.run_stamp_lens --lens {lens_file} [--adapter <adapter folder>] "
            f"--n_prompts <N> [--model <profile>]")
    return LensProvenance(**json.loads(path.read_text(encoding="utf-8")))


def differences(found: dict, expected: dict) -> list[str]:
    """'key: lens has X, expected Y' for every key of either dict whose value differs (a missing key is None)."""
    keys = list(expected) + [key for key in found if key not in expected]
    return [f"{key}: lens has {found.get(key)!r}, expected {expected.get(key)!r}"
            for key in keys if found.get(key) != expected.get(key)]


def require_lens_of(lens_file: str | Path, profile: str, adapter_dir: str | Path | None) -> LensProvenance:
    """The lens's provenance; raises ValueError unless its sidecar names this model (profile,
    adapter folder name and adapter weights fingerprint)."""
    prov = read_provenance(lens_file)
    diff = differences(prov.model, model_identity(profile, adapter_dir))
    if diff:
        raise ValueError(f"lens {lens_file} was not fitted on this model ({'; '.join(diff)})")
    return prov


def check_resume(lens_file: str | Path, prov: LensProvenance) -> None:
    """Before fitting into `lens_file`: if its checkpoint exists, raise unless the sidecar names
    the same model and the same recipe apart from n_prompts (extending a fit is allowed)."""
    if not checkpoint_path(lens_file).exists():
        return
    if not sidecar_path(lens_file).is_file():
        raise FileNotFoundError(
            f"{checkpoint_path(lens_file)} has no provenance sidecar {sidecar_path(lens_file)}: delete the "
            f"checkpoint to fit from scratch, or stamp the lens (python -m jspace.run_stamp_lens) to resume it")
    old = read_provenance(lens_file)
    diff = differences(old.model, prov.model) + differences(_without_n_prompts(old.recipe),
                                                            _without_n_prompts(prov.recipe))
    if diff:
        raise ValueError(f"{checkpoint_path(lens_file)} belongs to another fit ({'; '.join(diff)}); "
                         f"use a different --out or delete the checkpoint")


def _without_n_prompts(recipe: dict) -> dict:
    return {key: value for key, value in recipe.items() if key != "n_prompts"}
